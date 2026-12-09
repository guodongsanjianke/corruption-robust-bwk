"""Frozen experiment extension for the four-panel main-paper figure.

The v2 simulations cover cells needed by the revised main figure: (i) K=8
with fixed C=400 across horizons, (ii) a K=8 trajectory with C_t=0.04t
(20% attacked rounds) at block-boundary checkpoints, and (iii) fixed C=400
at T=50,000 across K in {4,6,8,10,12,14,16}.  The K=8 corruption-rate sweep
used by panel (c) remains the prespecified frozen large-K sweep.
"""

from __future__ import annotations

import argparse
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

from run_large_k_benchmark import (
    configured_task,
    execute,
    paired_comparisons,
    summarize,
    summarize_trace,
    validate_raw,
)
from run_robustness_suite import PRIMITIVE_ALGORITHMS


HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "main_figure_benchmark_protocol.json"
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_OUTPUT = HERE / "results" / "main_figure_benchmark"


def block_trace_times(horizon: int, count: int, block_length: int) -> list[int]:
    """Return approximately even block endpoints, including the final round."""
    if horizon % block_length:
        raise ValueError("the horizon must be a multiple of the attack block length")
    blocks = horizon // block_length
    selected = np.unique(np.rint(np.linspace(1, blocks, count)).astype(int))
    selected[-1] = blocks
    return [int(value * block_length) for value in selected]


def build_tasks(
    base: dict[str, Any], protocol: dict[str, Any], quick: bool
) -> list[dict[str, Any]]:
    algorithms = [str(value) for value in protocol["algorithms"]]
    if tuple(algorithms) != tuple(PRIMITIVE_ALGORITHMS):
        raise AssertionError("protocol algorithms differ from the paper benchmark")
    seeds = [int(value) for value in protocol["seeds"]]
    if quick:
        seeds = [int(value) for value in protocol["engineering_pilot"]["seeds"]]

    fixed_budget = float(protocol["fixed_budget"])
    fixed_k = int(protocol["fixed_budget_arm_count"])
    fixed_horizons = [int(value) for value in protocol["fixed_horizons"]]
    scale_horizon = int(protocol["scale_horizon"])
    scale_arms = [int(value) for value in protocol["scale_arm_counts"]]
    if quick:
        fixed_horizons = [fixed_horizons[0], scale_horizon, fixed_horizons[-1]]
        scale_arms = [scale_arms[0], fixed_k, scale_arms[-1]]

    eta = float(protocol["instance_family"]["corruption_per_attacked_round"])
    fixed_cells = {(fixed_k, horizon) for horizon in fixed_horizons}
    fixed_cells.update((k, scale_horizon) for k in scale_arms)
    if any(fixed_budget > eta * horizon + 1e-12 for _, horizon in fixed_cells):
        raise AssertionError("fixed C is infeasible for a requested horizon")

    tasks: list[dict[str, Any]] = []
    for k, horizon in sorted(fixed_cells):
        for algorithm in algorithms:
            for seed in seeds:
                tasks.append(
                    configured_task(
                        base,
                        protocol,
                        "fixed_budget",
                        k,
                        horizon,
                        algorithm,
                        seed,
                        fixed_budget=fixed_budget,
                    )
                )

    proportional_k = int(protocol["proportional_arm_count"])
    proportional_horizon = int(protocol["proportional_horizon"])
    proportional_rate = float(protocol["proportional_corruption_rate"])
    attack_cfg = protocol["corruption_sweep_attack"]
    checkpoint_count = (
        21 if quick else int(protocol["proportional_checkpoints"])
    )
    checkpoints = block_trace_times(
        proportional_horizon, checkpoint_count, int(attack_cfg["block_length"])
    )
    for algorithm in algorithms:
        for seed in seeds:
            task = configured_task(
                base,
                protocol,
                "corruption",
                proportional_k,
                proportional_horizon,
                algorithm,
                seed,
                corruption_rate=proportional_rate,
            )
            task["trace_times"] = checkpoints
            tasks.append(task)
    return tasks


def validate_design(
    raw: pd.DataFrame,
    trace: pd.DataFrame,
    protocol: dict[str, Any],
    seeds: int,
    quick: bool,
) -> dict[str, float | int | bool]:
    checks = validate_raw(raw)
    cell_sizes = raw.groupby(["suite", "K", "T", "algorithm"]).size()
    if not (cell_sizes == seeds).all():
        raise AssertionError("not every main-figure cell has the declared seed count")

    fixed = raw[raw["suite"] == "fixed_budget"]
    if not np.allclose(fixed["requested_C"], float(protocol["fixed_budget"])):
        raise AssertionError("a fixed-budget cell does not use C=400")
    proportional = raw[raw["suite"] == "corruption"]
    rate = float(protocol["proportional_corruption_rate"])
    if not np.allclose(proportional["corruption_rate"], rate):
        raise AssertionError("the proportional cell does not use the declared rate")

    checkpoint_count = 21 if quick else int(protocol["proportional_checkpoints"])
    expected_trace_rows = checkpoint_count * len(protocol["algorithms"]) * seeds
    if len(trace) != expected_trace_rows:
        raise AssertionError("trajectory row count differs from the frozen design")
    corruption_path_error = float(
        np.max(np.abs(trace["realized_C"] - rate * trace["t"]))
    )
    if corruption_path_error > 1e-8:
        raise AssertionError(
            "C_t does not equal the declared proportional rate at a checkpoint"
        )

    terminal_trace = trace[trace["t"] == int(protocol["proportional_horizon"])]
    terminal_raw = proportional[
        ["K", "algorithm", "seed", "pseudo_regret", "realized_C"]
    ]
    joined = terminal_trace.merge(
        terminal_raw, on=["K", "algorithm", "seed"], validate="one_to_one"
    )
    trajectory_error = float(
        np.max(
            np.abs(
                joined["cumulative_pseudo_regret"] - joined["pseudo_regret"]
            )
        )
    )
    if trajectory_error > 1e-9:
        raise AssertionError("trajectory endpoints differ from terminal results")

    primitive = raw[raw["algorithm"].isin(["primitive_ucb1", "primitive_exp3"])]
    if primitive["algorithm_uses_vertices"].astype(bool).any():
        raise AssertionError("a primitive baseline was marked as using LP vertices")
    return {
        **checks,
        "maximum_checkpoint_corruption_error": corruption_path_error,
        "maximum_trajectory_terminal_error": trajectory_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    base = json.loads(args.config.read_text(encoding="utf-8"))
    tasks = build_tasks(base, protocol, args.quick)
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
        ["suite", "K", "T", "algorithm", "seed"]
    ).reset_index(drop=True)
    trace = pd.DataFrame([row for _, rows in outputs for row in rows]).sort_values(
        ["K", "algorithm", "seed", "t"]
    ).reset_index(drop=True)
    summary = summarize(raw, protocol)
    paired = paired_comparisons(raw, protocol)
    trace_summary = summarize_trace(trace, protocol)
    seed_count = 2 if args.quick else len(protocol["seeds"])
    checks = validate_design(raw, trace, protocol, seed_count, args.quick)

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    raw.to_csv(args.output / f"raw{suffix}.csv", index=False)
    summary.to_csv(args.output / f"summary{suffix}.csv", index=False)
    paired.to_csv(args.output / f"paired{suffix}.csv", index=False)
    trace.to_csv(args.output / f"trajectory_raw{suffix}.csv", index=False)
    trace_summary.to_csv(
        args.output / f"trajectory_summary{suffix}.csv", index=False
    )
    (args.output / f"effective_protocol{suffix}.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    metadata = {
        "status": "PASS",
        "experiment_id": protocol["experiment_id"],
        "basis_barbar_lambda_coefficient": protocol[
            "basis_barbar_lambda_coefficient"
        ],
        "quick": args.quick,
        **checks,
        "seeds_per_cell": seed_count,
        "new_simulation_cells": int(len(raw) / seed_count),
        "reused_corruption_sweep": protocol["corruption_sweep_source"],
        "elapsed_seconds": time.time() - started,
        "workers": args.workers,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (args.output / f"validation{suffix}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
