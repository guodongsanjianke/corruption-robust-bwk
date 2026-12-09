"""Frozen many-arm benchmark for the corrupted one-resource BwK paper.

The script produces two complementary suites from a canonical binding family:
one low-cost arm and one high-cost arm form the unique optimal mixture, while
the remaining arms are binding-cost distractors.  Thus K grows while the
vertex count grows only linearly.  The corruption sweep compares Vertex-BARBAR
with direct primitive-arm UCB1 and EXP3 at K in {8,12,16}; the fixed-budget
sweep holds K=16 and varies the horizon at C in {200,400,600,800}.  Every
attack is committed before the private label/action and every learner is
checked for pathwise prefix feasibility.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_experiments import enumerate_vertices
from run_robustness_suite import PRIMITIVE_ALGORITHMS, run_one


HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "large_k_benchmark_protocol.json"
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_OUTPUT = HERE / "results" / "large_k_benchmark"


def instance_config(
    base: dict[str, Any], protocol: dict[str, Any], k: int, horizon: int
) -> tuple[dict[str, Any], dict[str, float | int]]:
    if k < 3:
        raise ValueError("the canonical extension requires at least three arms")
    family = protocol["instance_family"]
    costs = [
        float(family["low_cost"]),
        float(family["high_cost"]),
        *[float(family["distractor_cost"])] * (k - 2),
    ]
    means = [
        float(family["optimal_low_mean"]),
        float(family["optimal_high_mean"]),
        *[float(family["distractor_mean"])] * (k - 2),
    ]
    cfg = copy.deepcopy(base)
    cfg["horizon"] = int(horizon)
    cfg["rho"] = float(family["rho"])
    cfg["costs"] = costs
    cfg["means"] = means
    cfg["reward_half_width"] = float(family["reward_half_width"])
    cfg["corruption_per_round"] = float(family["corruption_per_attacked_round"])
    cfg["basis_barbar"]["lambda_coefficient"] = float(
        protocol["basis_barbar_lambda_coefficient"]
    )

    vertices = enumerate_vertices(
        np.asarray(costs, dtype=float), np.asarray(means, dtype=float), cfg["rho"]
    )
    values = np.asarray([vertex.value for vertex in vertices], dtype=float)
    order = np.argsort(values)[::-1]
    optimum = vertices[int(order[0])]
    gap = float(values[order[0]] - values[order[1]])
    augmented_costs = np.concatenate(([0.0], np.asarray(costs, dtype=float)))
    support = np.flatnonzero(optimum.probabilities > 1e-12)
    binding_cost = float(optimum.probabilities @ augmented_costs)
    if len(support) != 2 or support[0] == 0:
        raise AssertionError("the clean optimum is not a strict two-arm mixture")
    if not math.isclose(binding_cost, cfg["rho"], abs_tol=1e-12):
        raise AssertionError("the clean optimum is not resource binding")
    if np.sum(np.isclose(values, values[order[0]], atol=1e-12)) != 1:
        raise AssertionError("the clean optimum is not unique")
    declared_gap = float(family["minimum_vertex_gap"])
    if not math.isclose(gap, declared_gap, abs_tol=1e-12):
        raise AssertionError(f"LP gap mismatch: computed {gap}, declared {declared_gap}")
    return cfg, {"K": k, "M": len(vertices), "minimum_vertex_gap": gap}


def trace_times(horizon: int, count: int) -> list[int]:
    values = np.unique(np.rint(np.linspace(1, horizon, count)).astype(int))
    values[-1] = horizon
    return [int(value) for value in values]


def configured_task(
    base: dict[str, Any],
    protocol: dict[str, Any],
    suite: str,
    k: int,
    horizon: int,
    algorithm: str,
    seed: int,
    corruption_rate: float | None = None,
    fixed_budget: float | None = None,
) -> dict[str, Any]:
    cfg, geometry = instance_config(base, protocol, k, horizon)
    if suite == "corruption":
        if corruption_rate is None or fixed_budget is not None:
            raise ValueError("corruption tasks require only corruption_rate")
        rate = float(corruption_rate)
        attack_cfg = protocol["corruption_sweep_attack"]
        attack = "none" if math.isclose(rate, 0.0) else str(attack_cfg["name"])
    elif suite == "fixed_budget":
        if fixed_budget is None or corruption_rate is not None:
            raise ValueError("fixed-budget tasks require only fixed_budget")
        rate = float(fixed_budget / horizon)
        attack_cfg = protocol["fixed_budget_attack"]
        attack = str(attack_cfg["name"])
    else:
        raise ValueError(f"unknown suite: {suite}")

    task: dict[str, Any] = {
        "suite": suite,
        **geometry,
        "algorithm": algorithm,
        "attack": attack,
        "corruption_rate": rate,
        "corruption_direction": str(attack_cfg["direction"]),
        "attack_target": (
            "optimal_support_action" if suite == "corruption" else "optimal_vertex"
        ),
        "seed": int(seed),
        "config": cfg,
    }
    if attack == "block_predictability":
        task["block_length"] = int(attack_cfg["block_length"])
    if (
        suite == "corruption"
        and k == int(protocol["trajectory_arm_count"])
        and math.isclose(rate, float(protocol["trajectory_corruption_rate"]), abs_tol=1e-12)
    ):
        task["trace_times"] = trace_times(
            horizon, int(protocol["trajectory_checkpoints"])
        )
    return task


def build_tasks(
    base: dict[str, Any], protocol: dict[str, Any], suite: str, quick: bool
) -> list[dict[str, Any]]:
    algorithms = [str(value) for value in protocol["algorithms"]]
    if tuple(algorithms) != tuple(PRIMITIVE_ALGORITHMS):
        raise AssertionError("protocol algorithms differ from the paper benchmark")
    seeds = [int(value) for value in protocol["seeds"]]
    if quick:
        seeds = [int(value) for value in protocol["engineering_pilot"]["seeds"]]
    tasks: list[dict[str, Any]] = []
    if suite == "corruption":
        arm_counts = [int(value) for value in protocol["arm_counts"]]
        rates = [float(value) for value in protocol["corruption_rates"]]
        if quick:
            arm_counts = [arm_counts[0], arm_counts[-1]]
            rates = [0.0, 0.08, 0.12, 0.20]
        horizon = int(protocol["corruption_sweep_horizon"])
        for k in arm_counts:
            for algorithm in algorithms:
                for rate in rates:
                    for seed in seeds:
                        tasks.append(
                            configured_task(
                                base, protocol, suite, k, horizon, algorithm, seed,
                                corruption_rate=rate,
                            )
                        )
    elif suite == "fixed_budget":
        k = int(protocol["fixed_budget_arm_count"])
        horizons = [int(value) for value in protocol["fixed_horizons"]]
        budgets = [float(value) for value in protocol["fixed_budgets"]]
        if quick:
            horizons = [horizons[0], horizons[len(horizons) // 2], horizons[-1]]
            budgets = [budgets[0], budgets[-1]]
        eta = float(protocol["instance_family"]["corruption_per_attacked_round"])
        if any(budget > eta * horizon + 1e-12 for budget in budgets for horizon in horizons):
            raise AssertionError("a fixed budget is infeasible at a requested horizon")
        for budget in budgets:
            for horizon in horizons:
                for algorithm in algorithms:
                    for seed in seeds:
                        tasks.append(
                            configured_task(
                                base, protocol, suite, k, horizon, algorithm, seed,
                                fixed_budget=budget,
                            )
                        )
    else:
        raise ValueError(f"unknown suite: {suite}")
    return tasks


def execute(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result = run_one(task)
    trace = result.pop("_trace", [])
    result.update(
        {
            "suite": task["suite"],
            "K": task["K"],
            "M": task["M"],
            "minimum_vertex_gap": task["minimum_vertex_gap"],
            "algorithm_uses_vertices": task["algorithm"] == "basis_barbar",
        }
    )
    trace_rows = [
        {
            "suite": task["suite"],
            "K": task["K"],
            "M": task["M"],
            "minimum_vertex_gap": task["minimum_vertex_gap"],
            "algorithm": task["algorithm"],
            "attack": task["attack"],
            "corruption_rate": task["corruption_rate"],
            "requested_C": task["corruption_rate"] * task["config"]["horizon"],
            "seed": task["seed"],
            "T": task["config"]["horizon"],
            **row,
        }
        for row in trace
    ]
    return result, trace_rows


def bootstrap_mean(
    values: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def summarize(raw: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    keys = [
        "suite", "K", "M", "minimum_vertex_gap", "T", "requested_C",
        "corruption_rate", "algorithm", "attack",
    ]
    metrics = ["pseudo_regret", "regret_over_T", "target_support_fraction"]
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"])
    rows: list[dict[str, Any]] = []
    for group_id, (values, frame) in enumerate(raw.groupby(keys, sort=True)):
        row = dict(zip(keys, values))
        row["n"] = int(len(frame))
        row["max_prefix_violation"] = float(frame["max_prefix_violation"].max())
        row["maximum_realized_C_error"] = float(
            np.max(np.abs(frame["realized_C"] - frame["requested_C"]))
        )
        for metric_id, metric in enumerate(metrics):
            data = frame[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean(
                data, repetitions, seed0 + 101 * group_id + metric_id
            )
            row[f"{metric}_mean"] = float(data.mean())
            row[f"{metric}_ci95_lower"] = low
            row[f"{metric}_ci95_upper"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def summarize_trace(trace: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    if trace.empty:
        return trace
    keys = [
        "suite", "K", "M", "minimum_vertex_gap", "T", "requested_C",
        "corruption_rate", "algorithm", "attack", "t",
    ]
    metrics = ["cumulative_pseudo_regret", "cumulative_cost", "target_support_fraction"]
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"]) + 1_000_000
    rows: list[dict[str, Any]] = []
    for group_id, (values, frame) in enumerate(trace.groupby(keys, sort=True)):
        row = dict(zip(keys, values))
        row["n"] = int(len(frame))
        for metric_id, metric in enumerate(metrics):
            data = frame[metric].to_numpy(dtype=float)
            low, high = bootstrap_mean(
                data, repetitions, seed0 + 101 * group_id + metric_id
            )
            row[f"{metric}_mean"] = float(data.mean())
            row[f"{metric}_ci95_lower"] = low
            row[f"{metric}_ci95_upper"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def paired_comparisons(raw: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    group_keys = ["suite", "K", "M", "T", "requested_C", "corruption_rate", "attack"]
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"]) + 2_000_000
    rows: list[dict[str, Any]] = []
    for group_id, (values, frame) in enumerate(raw.groupby(group_keys, sort=True)):
        pivot = frame.pivot(index="seed", columns="algorithm", values="pseudo_regret")
        if pivot.isna().any().any():
            raise AssertionError("paired algorithm grid is incomplete")
        for baseline_id, baseline in enumerate(["primitive_ucb1", "primitive_exp3"]):
            difference = (pivot["basis_barbar"] - pivot[baseline]).to_numpy(dtype=float)
            low, high = bootstrap_mean(
                difference, repetitions, seed0 + 101 * group_id + baseline_id
            )
            row = dict(zip(group_keys, values))
            row.update(
                {
                    "comparison": f"basis_barbar_minus_{baseline}",
                    "n": int(len(difference)),
                    "regret_difference_mean": float(difference.mean()),
                    "regret_difference_ci95_lower": low,
                    "regret_difference_ci95_upper": high,
                    "seeds_favoring_basis_barbar": int(np.sum(difference < 0)),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows).sort_values(group_keys + ["comparison"]).reset_index(drop=True)


def validate_raw(raw: pd.DataFrame) -> dict[str, Any]:
    realized_error = float(np.max(np.abs(raw["realized_C"] - raw["requested_C"])))
    prefix_violation = float(raw["max_prefix_violation"].max())
    if realized_error > 1e-8:
        raise AssertionError(f"corruption accounting failed: {realized_error}")
    if prefix_violation > 1e-9:
        raise AssertionError(f"prefix feasibility failed: {prefix_violation}")
    if not raw["pre_label_order_verified"].all():
        raise AssertionError("pre-label event order was not verified")
    return {
        "runs": int(len(raw)),
        "simulated_rounds": int(raw["T"].sum()),
        "maximum_realized_C_error": realized_error,
        "maximum_prefix_violation": prefix_violation,
        "event_order_verified": True,
        "all_prefix_feasible": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--suite", choices=["corruption", "fixed_budget"], required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    base = json.loads(args.config.read_text(encoding="utf-8"))
    tasks = build_tasks(base, protocol, args.suite, args.quick)
    started = time.time()
    outputs: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    if args.workers == 1:
        for index, task in enumerate(tasks, start=1):
            outputs.append(execute(task))
            if index % 100 == 0 or index == len(tasks):
                print(f"completed {index}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                outputs.append(future.result())
                if index % 100 == 0 or index == len(tasks):
                    print(f"completed {index}/{len(tasks)}", flush=True)

    raw = pd.DataFrame([row for row, _ in outputs]).sort_values(
        ["K", "requested_C", "T", "algorithm", "seed"]
    ).reset_index(drop=True)
    trace = pd.DataFrame([row for _, rows in outputs for row in rows])
    summary = summarize(raw, protocol)
    paired = paired_comparisons(raw, protocol)
    trace_summary = summarize_trace(trace, protocol)
    checks = validate_raw(raw)

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    stem = args.suite
    raw.to_csv(args.output / f"{stem}_raw{suffix}.csv", index=False)
    summary.to_csv(args.output / f"{stem}_summary{suffix}.csv", index=False)
    paired.to_csv(args.output / f"{stem}_paired{suffix}.csv", index=False)
    if not trace.empty:
        trace.to_csv(args.output / f"{stem}_trajectory_raw{suffix}.csv", index=False)
        trace_summary.to_csv(
            args.output / f"{stem}_trajectory_summary{suffix}.csv", index=False
        )
    metadata = {
        "status": "PASS",
        "experiment_id": protocol["experiment_id"],
        "suite": args.suite,
        "quick": args.quick,
        **checks,
        "seeds_per_cell": 2 if args.quick else len(protocol["seeds"]),
        "lambda_coefficient": protocol["basis_barbar_lambda_coefficient"],
        "lambda_source": protocol["lambda_source"],
        "elapsed_seconds": time.time() - started,
        "workers": args.workers,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (args.output / f"{stem}_validation{suffix}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
