"""Reproducible simulations for one-resource reward-corrupted BwK.

The timing within every round is exactly
clean reward vector -> adversary corruption -> label choice -> primitive action.
The main algorithm is Algorithm 1 (Basis-BARBAR) in the accompanying manuscript.
The other learning rules are explicitly named heuristics, not implementations of
any previously published algorithm.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TOL = 1e-12


@dataclass(frozen=True)
class Vertex:
    name: str
    probabilities: np.ndarray  # null action first, then real arms
    value: float


def enumerate_vertices(costs: np.ndarray, means: np.ndarray, rho: float) -> list[Vertex]:
    """Enumerate all distinct vertices of {x>=0: c.x<=rho, 1.x<=1}."""
    k = len(costs)
    candidates: list[tuple[str, np.ndarray]] = []
    candidates.append(("null", np.array([1.0] + [0.0] * k)))

    for i, cost in enumerate(costs):
        mass = 1.0 if cost <= rho + TOL else rho / cost
        p = np.zeros(k + 1)
        p[0] = 1.0 - mass
        p[i + 1] = mass
        candidates.append((f"single_{i + 1}", p))

    for i in range(k):
        for j in range(i + 1, k):
            ci, cj = costs[i], costs[j]
            if (ci < rho - TOL and cj > rho + TOL) or (
                cj < rho - TOL and ci > rho + TOL
            ):
                p = np.zeros(k + 1)
                p[i + 1] = (cj - rho) / (cj - ci)
                p[j + 1] = (rho - ci) / (cj - ci)
                candidates.append((f"mix_{i + 1}_{j + 1}", p))

    vertices: list[Vertex] = []
    seen: list[np.ndarray] = []
    augmented_means = np.concatenate(([0.0], means))
    for name, p in candidates:
        if any(np.max(np.abs(p - q)) <= TOL for q in seen):
            continue
        seen.append(p)
        vertices.append(Vertex(name=name, probabilities=p, value=float(p @ augmented_means)))
    return vertices


class MechanicalWords:
    def __init__(self, vertices: list[Vertex], augmented_costs: np.ndarray):
        self.vertices = vertices
        self.costs = augmented_costs
        self.counts = np.zeros(len(vertices), dtype=np.int64)

    def peek_action(self, label: int) -> int:
        """Return the next primitive action without advancing the word."""
        n = int(self.counts[label]) + 1
        p = self.vertices[label].probabilities
        support = np.flatnonzero(p > TOL)
        if len(support) == 1:
            return int(support[0])
        if len(support) != 2:
            raise AssertionError(f"vertex support is not at most two: {p}")
        low, high = sorted(support, key=lambda a: (self.costs[a], a))
        high_mass = float(p[high])
        high_now = math.floor(high_mass * n + TOL) > math.floor(
            high_mass * (n - 1) + TOL
        )
        return int(high if high_now else low)

    def next_action(self, label: int) -> int:
        action = self.peek_action(label)
        self.counts[label] += 1
        return action


def clean_reward_matrix(
    means: np.ndarray, half_width: float, horizon: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(10_000 + seed)
    return rng.uniform(means - half_width, means + half_width, size=(horizon, len(means)))


def corrupt_vector(clean: np.ndarray, t: int, attack_length: int, eta: float) -> tuple[np.ndarray, float]:
    """Prefix attack: lower arm 2 and raise arm 3 by eta.

    The configured reward support stays eta away from the relevant boundary, so
    each attacked round has realized infinity-norm corruption exactly eta.
    """
    if t >= attack_length:
        return clean, 0.0
    corrupted = clean.copy()
    corrupted[1] -= eta
    corrupted[2] += eta
    if np.min(corrupted) < -TOL or np.max(corrupted) > 1.0 + TOL:
        raise AssertionError("corruption left [0,1]; change reward support or eta")
    return corrupted, float(np.max(np.abs(corrupted - clean)))


def draw_after_corruption(
    rng: np.random.Generator, probabilities: np.ndarray
) -> int:
    """Private label randomization, called only after corrupt_vector."""
    return int(rng.choice(len(probabilities), p=probabilities))


def run_one(
    algorithm: str,
    cfg: dict[str, Any],
    seed: int,
    requested_c: float,
    vertices: list[Vertex],
    trace: bool,
    trace_times: set[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    horizon = int(cfg["horizon"])
    rho = float(cfg["rho"])
    costs = np.asarray(cfg["costs"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    eta = float(cfg["corruption_per_round"])
    attack_length = int(round(requested_c / eta))
    if not math.isclose(attack_length * eta, requested_c, abs_tol=1e-9):
        raise ValueError("every configured corruption budget must be eta times an integer")
    if attack_length > horizon:
        raise ValueError("corruption prefix is longer than the horizon")

    clean_rewards = clean_reward_matrix(
        means, float(cfg["reward_half_width"]), horizon, seed
    )
    algorithm_ids = {"basis_barbar": 1, "vertex_ucb": 2, "explore_then_commit": 3, "oracle": 4}
    rng = np.random.default_rng(1_000_000 + 1_000 * algorithm_ids[algorithm] + seed)
    augmented_costs = np.concatenate(([0.0], costs))
    augmented_means = np.concatenate(([0.0], means))
    words = MechanicalWords(vertices, augmented_costs)
    m_vertices = len(vertices)
    label_counts = np.zeros(m_vertices, dtype=np.int64)
    label_reward_sums = np.zeros(m_vertices)
    action_counts = np.zeros(len(augmented_costs), dtype=np.int64)
    optimum = int(np.argmax([b.value for b in vertices]))
    v_star = vertices[optimum].value

    cum_cost = 0.0
    pseudo_regret = 0.0
    realized_c = 0.0
    max_prefix_violation = -math.inf
    trace_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []

    def execute(t: int, label: int, corrupted: np.ndarray, c_t: float, epoch: int | None) -> float:
        nonlocal cum_cost, pseudo_regret, realized_c, max_prefix_violation
        action = words.next_action(label)
        observed = 0.0 if action == 0 else float(corrupted[action - 1])
        label_counts[label] += 1
        label_reward_sums[label] += observed
        action_counts[action] += 1
        cum_cost += augmented_costs[action]
        pseudo_regret += v_star - augmented_means[action]
        realized_c += c_t
        violation = cum_cost - rho * (t + 1)
        max_prefix_violation = max(max_prefix_violation, violation)
        if violation > 1e-9:
            raise AssertionError(f"prefix budget violation at t={t + 1}: {violation}")
        if trace and (trace_times is None or t + 1 in trace_times):
            clean_chosen = 0.0 if action == 0 else float(clean_rewards[t, action - 1])
            trace_rows.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "requested_C": requested_c,
                    "t": t + 1,
                    "epoch": epoch,
                    "label": label,
                    "label_name": vertices[label].name,
                    "action": action,
                    "cost": augmented_costs[action],
                    "cumulative_cost": cum_cost,
                    "budget_prefix": rho * (t + 1),
                    "prefix_slack": rho * (t + 1) - cum_cost,
                    "cumulative_pseudo_regret": pseudo_regret,
                    "clean_chosen_reward": clean_chosen,
                    "corrupted_chosen_reward": observed,
                    "observed_reward": observed,
                    "corruption_t": c_t,
                    "cumulative_C": realized_c,
                }
            )
        return observed

    t = 0
    completed_epochs = 0
    started_epochs = 0
    lambda_value = math.nan
    if algorithm == "basis_barbar":
        delta = float(cfg["basis_barbar"]["delta"])
        coefficient = float(cfg["basis_barbar"]["lambda_coefficient"])
        lambda_value = coefficient * math.log(
            8 * m_vertices * (1 + math.log2(horizon)) / delta
        )
        gaps = np.ones(m_vertices)
        epoch = 1
        while t < horizon:
            started_epochs += 1
            nominal = np.ceil(lambda_value / np.square(gaps)).astype(np.int64)
            epoch_length = int(np.sum(nominal))
            probabilities = nominal / epoch_length
            before_counts = label_counts.copy()
            before_sums = label_reward_sums.copy()
            epoch_start_t = t
            epoch_c = 0.0
            while t < horizon and t - epoch_start_t < epoch_length:
                clean = clean_rewards[t]
                corrupted, c_t = corrupt_vector(clean, t, attack_length, eta)
                label = draw_after_corruption(rng, probabilities)
                execute(t, label, corrupted, c_t, epoch)
                epoch_c += c_t
                t += 1
            complete = t - epoch_start_t == epoch_length
            actual = label_counts - before_counts
            rewards = label_reward_sums - before_sums
            estimates = rewards / nominal
            for b, vertex in enumerate(vertices):
                epoch_rows.append(
                    {
                        "seed": seed,
                        "requested_C": requested_c,
                        "epoch": epoch,
                        "complete": complete,
                        "epoch_start": epoch_start_t + 1,
                        "epoch_end": t,
                        "epoch_C": epoch_c,
                        "label": b,
                        "label_name": vertex.name,
                        "is_optimal": b == optimum,
                        "gap": v_star - vertex.value,
                        "g_before": gaps[b],
                        "nominal_count": nominal[b],
                        "actual_count": actual[b],
                        "reward_sum": rewards[b],
                        "estimate": estimates[b],
                        "true_vertex_value": vertex.value,
                        "absolute_error": abs(estimates[b] - vertex.value),
                    }
                )
            if not complete:
                break
            completed_epochs += 1
            r_star = float(np.max(estimates - gaps / 16.0))
            gaps = np.minimum(1.0, np.maximum(2.0 ** (-epoch), r_star - estimates))
            epoch += 1

    elif algorithm == "vertex_ucb":
        alpha = float(cfg["vertex_ucb"]["exploration_scale"])
        while t < horizon:
            clean = clean_rewards[t]
            corrupted, c_t = corrupt_vector(clean, t, attack_length, eta)
            unseen = np.flatnonzero(label_counts == 0)
            if len(unseen):
                label = int(unseen[0])
            else:
                empirical = label_reward_sums / label_counts
                index = empirical + alpha * np.sqrt(2.0 * math.log(t + 1) / label_counts)
                label = int(np.argmax(index))
            execute(t, label, corrupted, c_t, None)
            t += 1

    elif algorithm == "explore_then_commit":
        pulls = int(cfg["explore_then_commit"]["pulls_per_vertex"])
        exploration = min(horizon, pulls * m_vertices)
        while t < exploration:
            clean = clean_rewards[t]
            corrupted, c_t = corrupt_vector(clean, t, attack_length, eta)
            label = t % m_vertices
            execute(t, label, corrupted, c_t, None)
            t += 1
        if t < horizon:
            empirical = label_reward_sums / np.maximum(label_counts, 1)
            commit_label = int(np.argmax(empirical))
            while t < horizon:
                clean = clean_rewards[t]
                corrupted, c_t = corrupt_vector(clean, t, attack_length, eta)
                execute(t, commit_label, corrupted, c_t, None)
                t += 1

    elif algorithm == "oracle":
        while t < horizon:
            clean = clean_rewards[t]
            corrupted, c_t = corrupt_vector(clean, t, attack_length, eta)
            execute(t, optimum, corrupted, c_t, None)
            t += 1
    else:
        raise ValueError(f"unknown algorithm {algorithm}")

    row: dict[str, Any] = {
        "experiment_id": cfg["experiment_id"],
        "algorithm": algorithm,
        "seed": seed,
        "T": horizon,
        "requested_C": requested_c,
        "realized_C": realized_c,
        "attack_length": attack_length,
        "pseudo_regret": pseudo_regret,
        "final_cost": cum_cost,
        "budget": rho * horizon,
        "max_prefix_violation": max_prefix_violation,
        "optimal_label": optimum,
        "optimal_label_name": vertices[optimum].name,
        "wrong_basis_count": int(horizon - label_counts[optimum]),
        "optimal_basis_count": int(label_counts[optimum]),
        "started_epochs": started_epochs,
        "completed_epochs": completed_epochs,
        "lambda": lambda_value,
    }
    for b, vertex in enumerate(vertices):
        row[f"count_b{b}_{vertex.name}"] = int(label_counts[b])
    for action in range(len(augmented_costs)):
        row[f"primitive_count_a{action}"] = int(action_counts[action])
    return row, epoch_rows, trace_rows


def summarize(raw: pd.DataFrame, vertices: list[Vertex]) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = raw.groupby(["algorithm", "requested_C"], sort=False)
    summary = grouped.agg(
        n=("seed", "count"),
        regret_mean=("pseudo_regret", "mean"),
        regret_std=("pseudo_regret", "std"),
        wrong_basis_mean=("wrong_basis_count", "mean"),
        wrong_basis_std=("wrong_basis_count", "std"),
        realized_C_mean=("realized_C", "mean"),
        max_prefix_violation=("max_prefix_violation", "max"),
        final_cost_mean=("final_cost", "mean"),
    ).reset_index()
    # Pointwise nonparametric percentile CIs from resampling the seed-level outcomes.
    ci_rows = []
    for group_id, ((algorithm, requested_c), frame) in enumerate(grouped):
        rng = np.random.default_rng(91_000 + group_id)
        n = len(frame)
        index = rng.integers(0, n, size=(20_000, n))
        regret_boot = frame.pseudo_regret.to_numpy()[index].mean(axis=1)
        wrong_boot = frame.wrong_basis_count.to_numpy()[index].mean(axis=1)
        ci_rows.append(
            {
                "algorithm": algorithm,
                "requested_C": requested_c,
                "regret_ci95_lower": float(np.quantile(regret_boot, 0.025)),
                "regret_ci95_upper": float(np.quantile(regret_boot, 0.975)),
                "wrong_basis_ci95_lower": float(np.quantile(wrong_boot, 0.025)),
                "wrong_basis_ci95_upper": float(np.quantile(wrong_boot, 0.975)),
            }
        )
    summary = summary.merge(pd.DataFrame(ci_rows), on=["algorithm", "requested_C"], how="left")

    bb = raw[raw["algorithm"] == "basis_barbar"].copy()
    clean = bb[bb["requested_C"] == 0].set_index("seed")
    charging_rows: list[dict[str, Any]] = []
    for _, row in bb.iterrows():
        base = clean.loc[row["seed"]]
        out: dict[str, Any] = {
            "seed": int(row["seed"]),
            "requested_C": float(row["requested_C"]),
            "realized_C": float(row["realized_C"]),
            "wrong_basis_count": int(row["wrong_basis_count"]),
            "clean_paired_wrong_basis_count": int(base["wrong_basis_count"]),
            "signed_excess_wrong_count": int(row["wrong_basis_count"] - base["wrong_basis_count"]),
            "positive_excess_wrong_count": max(
                0, int(row["wrong_basis_count"] - base["wrong_basis_count"])
            ),
        }
        for b, vertex in enumerate(vertices):
            col = f"count_b{b}_{vertex.name}"
            out[f"signed_excess_b{b}_{vertex.name}"] = int(row[col] - base[col])
            out[f"positive_excess_b{b}_{vertex.name}"] = max(0, int(row[col] - base[col]))
        charging_rows.append(out)
    charging = pd.DataFrame(charging_rows)
    return summary, charging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="use seeds 0..2 and C in {0,400}")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.quick:
        cfg["seeds"] = [0, 1, 2]
        cfg["corruption_budgets"] = [0, 400]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    costs = np.asarray(cfg["costs"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    vertices = enumerate_vertices(costs, means, float(cfg["rho"]))
    optimum = int(np.argmax([b.value for b in vertices]))
    print("Vertices:")
    for b, vertex in enumerate(vertices):
        print(b, vertex.name, vertex.probabilities.tolist(), vertex.value, "OPT" if b == optimum else "")

    trace_cfg = cfg["representative_trace"]
    raw_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    start = time.time()
    total = len(cfg["algorithms"]) * len(cfg["corruption_budgets"]) * len(cfg["seeds"])
    done = 0
    for algorithm in cfg["algorithms"]:
        for requested_c in cfg["corruption_budgets"]:
            for seed in cfg["seeds"]:
                keep_trace = seed == trace_cfg["seed"] and requested_c == trace_cfg["corruption_budget"]
                row, epochs, trace = run_one(
                    algorithm, cfg, int(seed), float(requested_c), vertices, keep_trace
                )
                raw_rows.append(row)
                epoch_rows.extend(epochs)
                trace_rows.extend(trace)
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"completed {done}/{total} runs in {time.time() - start:.1f}s", flush=True)

    raw = pd.DataFrame(raw_rows)
    epochs = pd.DataFrame(epoch_rows)
    traces = pd.DataFrame(trace_rows)
    summary, charging = summarize(raw, vertices)
    raw.to_csv(output / "raw_runs.csv", index=False)
    epochs.to_csv(output / "basis_barbar_epochs.csv", index=False)
    traces.to_csv(output / "representative_trace.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    charging.to_csv(output / "charging_paired.csv", index=False)

    metadata = {
        "configuration": cfg,
        "vertices": [
            {"id": i, "name": b.name, "probabilities": b.probabilities.tolist(), "value": b.value}
            for i, b in enumerate(vertices)
        ],
        "optimal_vertex": optimum,
        "optimal_value": vertices[optimum].value,
        "vertex_gaps": [vertices[optimum].value - b.value for b in vertices],
        "wall_clock_seconds": time.time() - start,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": __import__("os").cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": None,
            "matplotlib": None,
            "ci_method": "pointwise 20,000-resample nonparametric percentile bootstrap of the 30 seed-level outcomes, using a fixed bootstrap RNG seed",
        },
        "notes": [
            "lambda_coefficient=1 is a disclosed practical constant; the theorem only states a sufficiently large universal constant.",
            "Vertex UCB and explore-then-commit are feasibility-preserving heuristics, not claimed reproductions of published algorithms.",
            "Signed excess counts are paired-seed empirical diagnostics, not an estimator of an unknown theorem constant; the positive-part column is retained only for auditability.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote results to {output.resolve()}")


if __name__ == "__main__":
    main()
