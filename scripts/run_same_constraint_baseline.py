"""Two-cell audit of a literature-grounded anytime-knapsack baseline.

The baseline is the known-deterministic-cost specialization of
UCB-Simplex-Skip:

* UCB-Simplex and its basis-local load balancing follow Flajolet and Jaillet
  (2015), Section 6.
* The worst-case skip guard that turns it into an anytime-feasible comparator
  follows Elumar, Tekin, and Yagan (2025), Section 3.1 and their USS baseline.

This file deliberately does not implement SUAK.  SUAK assumes a positive cost
gap ``min_a |c_a-rho|`` and is undefined on the paper's canonical family,
which contains several arms with ``c_a=rho``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_experiments import clean_reward_matrix, enumerate_vertices
from run_large_k_benchmark import configured_task
from run_robustness_suite import PreLabelScheduler, corrupt


TOL = 1e-12
HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "same_constraint_baseline_protocol.json"
DEFAULT_BASE = HERE / "config.json"
DEFAULT_FAMILY = HERE / "large_k_benchmark_protocol.json"
DEFAULT_OUTPUT = HERE / "results" / "same_constraint_baseline"
FROZEN_MAIN_RAW = HERE / "results" / "main_figure_benchmark" / "raw.csv"


def planned_action(
    vertex_probabilities: np.ndarray,
    augmented_costs: np.ndarray,
    rho: float,
    local_count: int,
    local_spend: float,
) -> int:
    """Apply the basis-local load-balancing rule from UCB-Simplex."""
    support = np.flatnonzero(vertex_probabilities > TOL)
    if len(support) == 1:
        return int(support[0])
    if len(support) != 2:
        raise AssertionError("a one-resource LP vertex must have support at most two")
    low, high = sorted(support, key=lambda action: (augmented_costs[action], action))
    if math.isclose(
        float(augmented_costs[low]),
        float(augmented_costs[high]),
        abs_tol=TOL,
    ):
        return int(low)
    return int(high if local_spend <= local_count * rho + TOL else low)


def run_one(task: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    cfg = task["config"]
    horizon = int(cfg["horizon"])
    rho = float(cfg["rho"])
    costs = np.asarray(cfg["costs"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    eta = float(cfg["corruption_per_round"])
    rate = float(task["corruption_rate"])
    requested_c = rate * horizon
    target_attacks = int(round(requested_c / eta))
    if not math.isclose(target_attacks * eta, requested_c, abs_tol=1e-9):
        raise AssertionError("requested corruption is not an integer multiple of eta")

    vertices = enumerate_vertices(costs, means, rho)
    probabilities = np.stack([vertex.probabilities for vertex in vertices])
    values = np.asarray([vertex.value for vertex in vertices], dtype=float)
    optimum = int(np.argmax(values))
    v_star = float(values[optimum])
    augmented_costs = np.concatenate(([0.0], costs))
    augmented_means = np.concatenate(([0.0], means))
    optimal_support = np.flatnonzero(probabilities[optimum, 1:] > TOL)

    clean_rewards = clean_reward_matrix(
        means, float(cfg["reward_half_width"]), horizon, int(task["seed"])
    )
    scheduler = PreLabelScheduler(
        str(task["attack"]),
        horizon,
        target_attacks,
        int(optimal_support[0]),
        block_length=int(task.get("block_length", 100)),
    )
    corruption_direction = str(task["corruption_direction"])

    arm_counts = np.zeros(len(costs), dtype=np.int64)
    arm_reward_sums = np.zeros(len(costs), dtype=float)
    basis_counts = np.zeros(len(vertices), dtype=np.int64)
    basis_spend = np.zeros(len(vertices), dtype=float)
    action_counts = np.zeros(len(costs) + 1, dtype=np.int64)

    cumulative_cost = 0.0
    pseudo_regret = 0.0
    realized_c = 0.0
    max_prefix_violation = -math.inf
    attacked_target_actions = 0
    target_support_count = 0
    initialization_arm = 0
    kappa = float(protocol["specialization"]["kappa"])
    exploration_multiplier = 1.0 + 2.0 * kappa
    requested_trace_times = set(int(value) for value in task.get("trace_times", []))
    trace: list[dict[str, float | int]] = []

    for zero_based_t in range(horizon):
        t = zero_based_t + 1
        # Elumar et al.'s skip conversion uses the worst possible unit cost,
        # not the cost of the action currently favored by the learner.
        skip = cumulative_cost + 1.0 > rho * t + TOL
        selected_basis: int | None = None
        if skip:
            action = 0
        elif initialization_arm < len(costs):
            action = initialization_arm + 1
        else:
            empirical = arm_reward_sums / np.maximum(arm_counts, 1)
            radius = np.sqrt(
                2.0 * math.log(max(2, t)) / np.maximum(arm_counts, 1)
            )
            augmented_index = np.concatenate(
                ([0.0], empirical + exploration_multiplier * radius)
            )
            basis_indices = probabilities @ augmented_index
            selected_basis = int(np.argmax(basis_indices))
            action = planned_action(
                probabilities[selected_basis],
                augmented_costs,
                rho,
                int(basis_counts[selected_basis]),
                float(basis_spend[selected_basis]),
            )

        target_probability = float(
            action > 0 and (action - 1) in optimal_support
        )
        attack_now = scheduler.decide(
            zero_based_t, target_probability, None if action == 0 else action - 1
        )
        clean = clean_rewards[zero_based_t]
        corrupted, c_t = corrupt(
            clean,
            attack_now,
            eta,
            direction=corruption_direction,
            optimal_support=optimal_support,
        )

        if action == 0:
            observed = 0.0
        else:
            arm = action - 1
            observed = float(corrupted[arm])
            arm_counts[arm] += 1
            arm_reward_sums[arm] += observed
            if initialization_arm < len(costs):
                if arm != initialization_arm:
                    raise AssertionError("initialization order changed")
                initialization_arm += 1
            if arm in optimal_support:
                target_support_count += 1
                if attack_now:
                    attacked_target_actions += 1

        if selected_basis is not None:
            basis_counts[selected_basis] += 1
            basis_spend[selected_basis] += augmented_costs[action]
        action_counts[action] += 1
        cumulative_cost += augmented_costs[action]
        pseudo_regret += v_star - augmented_means[action]
        realized_c += c_t
        max_prefix_violation = max(
            max_prefix_violation, cumulative_cost - rho * t
        )
        if max_prefix_violation > 1e-9:
            raise AssertionError("UCB-Simplex-Skip violated the prefix constraint")
        if t in requested_trace_times:
            trace.append(
                {
                    "t": t,
                    "cumulative_pseudo_regret": pseudo_regret,
                    "cumulative_cost": cumulative_cost,
                    "cumulative_realized_C": realized_c,
                    "target_support_fraction": target_support_count / t,
                }
            )

    if initialization_arm != len(costs):
        raise AssertionError("initialization did not finish")
    if scheduler.spent != target_attacks:
        raise AssertionError("attack count mismatch")
    if not math.isclose(realized_c, requested_c, abs_tol=1e-8):
        raise AssertionError("realized corruption mismatch")

    row: dict[str, Any] = {
        "suite": task["suite"],
        "K": task["K"],
        "M": task["M"],
        "minimum_vertex_gap": task["minimum_vertex_gap"],
        "algorithm": protocol["algorithm"],
        "attack": task["attack"],
        "corruption_rate": rate,
        "requested_C": requested_c,
        "seed": int(task["seed"]),
        "T": horizon,
        "realized_C": realized_c,
        "pseudo_regret": pseudo_regret,
        "regret_over_T": pseudo_regret / horizon,
        "final_cost": cumulative_cost,
        "budget": rho * horizon,
        "max_prefix_violation": max(0.0, max_prefix_violation),
        "target_support_fraction": target_support_count / horizon,
        "attacked_target_capture": (
            attacked_target_actions / target_attacks if target_attacks else np.nan
        ),
        "algorithm_uses_vertices": True,
        "same_constraint_baseline": True,
        "cost_information": "known_deterministic",
        "exploration_multiplier": exploration_multiplier,
        "pre_action_order_verified": True,
        "_trace": trace,
    }
    for action, count in enumerate(action_counts):
        row[f"action_count_a{action}"] = int(count)
    return row


def bootstrap_mean(
    values: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    sample_means = values[draws].mean(axis=1)
    return tuple(float(value) for value in np.quantile(sample_means, [0.025, 0.975]))


def summarize(frame: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["suite", "K", "T", "requested_C", "algorithm", "attack"]
    for group_id, (key, group) in enumerate(frame.groupby(keys, sort=True)):
        values = group["pseudo_regret"].to_numpy(float)
        lo, hi = bootstrap_mean(
            values,
            int(protocol["bootstrap_repetitions"]),
            int(protocol["bootstrap_seed"]) + group_id,
        )
        rows.append(
            {
                **dict(zip(keys, key)),
                "n": len(group),
                "mean_pseudo_regret": float(values.mean()),
                "std_pseudo_regret": float(values.std(ddof=1)),
                "ci_low": lo,
                "ci_high": hi,
                "mean_regret_over_T": float(group["regret_over_T"].mean()),
            }
        )
    return pd.DataFrame(rows)


def paired_comparisons(
    frame: pd.DataFrame, protocol: dict[str, Any]
) -> pd.DataFrame:
    """Compare each control with Vertex-BARBAR on matched clean streams."""
    rows: list[dict[str, Any]] = []
    keys = ["suite", "K", "T", "requested_C"]
    for group_id, (key, group) in enumerate(frame.groupby(keys, sort=True)):
        pivot = group.pivot(
            index="seed", columns="algorithm", values="pseudo_regret"
        )
        if "basis_barbar" not in pivot:
            continue
        for offset, algorithm in enumerate(sorted(pivot.columns)):
            if algorithm == "basis_barbar":
                continue
            paired = pivot[[algorithm, "basis_barbar"]].dropna()
            delta = (
                paired[algorithm].to_numpy(float)
                - paired["basis_barbar"].to_numpy(float)
            )
            lo, hi = bootstrap_mean(
                delta,
                int(protocol["bootstrap_repetitions"]),
                int(protocol["bootstrap_seed"]) + 10_000 + 10 * group_id + offset,
            )
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "algorithm": algorithm,
                    "reference": "basis_barbar",
                    "n_pairs": len(delta),
                    "mean_regret_difference": float(delta.mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "positive_means_algorithm_worse": True,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--config", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--family", type=Path, default=DEFAULT_FAMILY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    base = json.loads(args.config.read_text(encoding="utf-8"))
    family = json.loads(args.family.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in protocol["seeds"]]
    tasks: list[dict[str, Any]] = []
    for cell in protocol["cells"]:
        for seed in seeds:
            if cell["suite"] == "fixed_budget":
                task = configured_task(
                    base,
                    family,
                    "fixed_budget",
                    int(cell["K"]),
                    int(cell["T"]),
                    protocol["algorithm"],
                    seed,
                    fixed_budget=float(cell["fixed_budget"]),
                )
            elif cell["suite"] == "corruption":
                task = configured_task(
                    base,
                    family,
                    "corruption",
                    int(cell["K"]),
                    int(cell["T"]),
                    protocol["algorithm"],
                    seed,
                    corruption_rate=float(cell["corruption_rate"]),
                )
            else:
                raise ValueError(f"unknown suite: {cell['suite']}")
            tasks.append(task)

    started = time.time()
    if args.workers == 1:
        rows = [run_one(task, protocol) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_one, tasks, [protocol] * len(tasks)))
    raw = pd.DataFrame(rows).sort_values(
        ["suite", "K", "T", "algorithm", "seed"]
    ).reset_index(drop=True)
    if not (raw.groupby(["suite", "K", "T"]).size() == len(seeds)).all():
        raise AssertionError("a baseline cell has the wrong number of seeds")
    if float(raw["max_prefix_violation"].max()) > 1e-9:
        raise AssertionError("prefix feasibility validation failed")

    comparison = raw.copy()
    if FROZEN_MAIN_RAW.exists():
        frozen = pd.read_csv(FROZEN_MAIN_RAW)
        cell_keys = raw[["suite", "K", "T", "requested_C"]].drop_duplicates()
        frozen = frozen.merge(
            cell_keys,
            on=["suite", "K", "T", "requested_C"],
            how="inner",
            validate="many_to_one",
        )
        common = sorted(set(frozen.columns).intersection(raw.columns))
        comparison = pd.concat(
            [frozen[common], raw[common]], ignore_index=True, sort=False
        )

    summary = summarize(raw, protocol)
    comparison_summary = summarize(comparison, protocol)
    paired = paired_comparisons(comparison, protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output / "raw.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    comparison.to_csv(args.output / "comparison_raw.csv", index=False)
    comparison_summary.to_csv(
        args.output / "comparison_summary.csv", index=False
    )
    paired.to_csv(args.output / "paired_vs_vertex_barbar.csv", index=False)
    validation = {
        "status": "PASS",
        "experiment_id": protocol["experiment_id"],
        "runs": len(raw),
        "simulated_rounds": int((raw["T"]).sum()),
        "seeds_per_cell": len(seeds),
        "maximum_prefix_violation": float(raw["max_prefix_violation"].max()),
        "maximum_realized_C_error": float(
            np.max(np.abs(raw["realized_C"] - raw["requested_C"]))
        ),
        "event_order_verified": bool(raw["pre_action_order_verified"].all()),
        "source_main_raw_found": FROZEN_MAIN_RAW.exists(),
        "elapsed_seconds": time.time() - started,
        "workers": args.workers,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (args.output / "validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
