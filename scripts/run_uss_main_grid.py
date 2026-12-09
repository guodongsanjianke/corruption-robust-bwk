"""Run known-cost UCB-Simplex-Skip on every main-figure cell.

The implementation is imported from ``run_same_constraint_baseline.py``.
This driver only builds the frozen grid, summarizes seed-level outcomes, and
records the proportional-corruption trajectory used in panel (b).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_large_k_benchmark import configured_task
from run_main_figure_benchmark import block_trace_times
from run_same_constraint_baseline import bootstrap_mean, run_one


HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "uss_main_grid_protocol.json"
DEFAULT_BASE = HERE / "config.json"
DEFAULT_FAMILY = HERE / "main_figure_benchmark_protocol.json"
DEFAULT_OUTPUT = HERE / "results" / "uss_main_grid"


def build_tasks(
    protocol: dict[str, Any],
    base: dict[str, Any],
    family: dict[str, Any],
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    seeds = [int(value) for value in protocol["seeds"]]
    coverage_seeds = [int(value) for value in protocol["coverage_seeds"]]
    algorithm = str(protocol["algorithm"])
    k0 = int(protocol["arm_count"])

    for horizon in protocol["fixed_horizons"]:
        for seed in seeds:
            tasks.append(
                configured_task(
                    base,
                    family,
                    "fixed_budget",
                    k0,
                    int(horizon),
                    algorithm,
                    seed,
                    fixed_budget=float(protocol["fixed_budget"]),
                )
            )
    for k in protocol["scale_arm_counts"]:
        for seed in seeds:
            tasks.append(
                configured_task(
                    base,
                    family,
                    "fixed_budget",
                    int(k),
                    int(protocol["scale_horizon"]),
                    algorithm,
                    seed,
                    fixed_budget=float(protocol["fixed_budget"]),
                )
            )
    for rate in protocol["coverage_rates"]:
        for seed in coverage_seeds:
            task = configured_task(
                base,
                family,
                "corruption",
                k0,
                int(protocol["coverage_horizon"]),
                algorithm,
                seed,
                corruption_rate=float(rate),
            )
            task.pop("trace_times", None)
            tasks.append(task)
    checkpoints = block_trace_times(
        int(protocol["trajectory_horizon"]),
        int(protocol["trajectory_checkpoints"]),
        int(family["corruption_sweep_attack"]["block_length"]),
    )
    for seed in seeds:
        task = configured_task(
            base,
            family,
            "corruption",
            k0,
            int(protocol["trajectory_horizon"]),
            algorithm,
            seed,
            corruption_rate=float(protocol["trajectory_rate"]),
        )
        task["trace_times"] = checkpoints
        tasks.append(task)
    return tasks


def summarize(raw: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    keys = [
        "suite", "K", "M", "minimum_vertex_gap", "T", "requested_C",
        "corruption_rate", "algorithm", "attack",
    ]
    rows: list[dict[str, Any]] = []
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"])
    for group_id, (values, frame) in enumerate(raw.groupby(keys, sort=True)):
        data = frame["pseudo_regret"].to_numpy(float)
        low, high = bootstrap_mean(data, repetitions, seed0 + group_id)
        rows.append(
            {
                **dict(zip(keys, values)),
                "n": len(frame),
                "pseudo_regret_mean": float(data.mean()),
                "pseudo_regret_ci95_lower": low,
                "pseudo_regret_ci95_upper": high,
                "regret_over_T_mean": float(frame["regret_over_T"].mean()),
                "max_prefix_violation": float(frame["max_prefix_violation"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def summarize_trace(trace: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    keys = [
        "K", "T", "requested_C", "corruption_rate", "algorithm", "attack", "t",
    ]
    rows: list[dict[str, Any]] = []
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"]) + 100000
    for group_id, (values, frame) in enumerate(trace.groupby(keys, sort=True)):
        data = frame["cumulative_pseudo_regret"].to_numpy(float)
        low, high = bootstrap_mean(data, repetitions, seed0 + group_id)
        rows.append(
            {
                **dict(zip(keys, values)),
                "n": len(frame),
                "cumulative_pseudo_regret_mean": float(data.mean()),
                "cumulative_pseudo_regret_ci95_lower": low,
                "cumulative_pseudo_regret_ci95_upper": high,
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def execute(
    task: dict[str, Any], protocol: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    row = run_one(task, protocol)
    trace = row.pop("_trace")
    trace_rows = [
        {
            "K": task["K"],
            "T": task["config"]["horizon"],
            "requested_C": task["corruption_rate"] * task["config"]["horizon"],
            "corruption_rate": task["corruption_rate"],
            "algorithm": task["algorithm"],
            "attack": task["attack"],
            "seed": task["seed"],
            **entry,
        }
        for entry in trace
    ]
    return row, trace_rows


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
    tasks = build_tasks(protocol, base, family)
    started = time.time()
    if args.workers == 1:
        outputs = [execute(task, protocol) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(
                pool.map(execute, tasks, [protocol] * len(tasks))
            )

    raw = pd.DataFrame([row for row, _ in outputs])
    trace = pd.DataFrame([entry for _, rows in outputs for entry in rows])
    summary = summarize(raw, protocol)
    trace_summary = summarize_trace(trace, protocol)
    expected_cells = (
        len(protocol["fixed_horizons"])
        + len(protocol["scale_arm_counts"])
        + len(protocol["coverage_rates"])
        + 1
    )
    if len(summary) != expected_cells:
        raise AssertionError(f"expected {expected_cells} cells, found {len(summary)}")
    if not (summary["n"] == len(protocol["seeds"])).all():
        raise AssertionError("incomplete seed grid")
    run_key_columns = ["suite", "K", "T", "requested_C", "seed"]
    if len(raw[run_key_columns].drop_duplicates()) != len(tasks):
        raise AssertionError("duplicate run keys")
    cell_key_columns = [
        "suite", "K", "T", "requested_C", "corruption_rate",
        "algorithm", "attack",
    ]
    expected_cell_keys = {
        (
            task["suite"],
            int(task["K"]),
            int(task["config"]["horizon"]),
            float(task["corruption_rate"] * task["config"]["horizon"]),
            float(task["corruption_rate"]),
            str(task["algorithm"]),
            str(task["attack"]),
        )
        for task in tasks
    }
    observed_cell_keys = {
        (
            row.suite,
            int(row.K),
            int(row.T),
            float(row.requested_C),
            float(row.corruption_rate),
            str(row.algorithm),
            str(row.attack),
        )
        for row in raw[cell_key_columns].drop_duplicates().itertuples(index=False)
    }
    if observed_cell_keys != expected_cell_keys:
        raise AssertionError("observed terminal cell set does not match the protocol")
    if len(trace_summary) != int(protocol["trajectory_checkpoints"]):
        raise AssertionError("incomplete trajectory")
    block_length = int(family["corruption_sweep_attack"]["block_length"])
    if not (trace["t"] % block_length == 0).all():
        raise AssertionError("trajectory contains a non-block endpoint")
    expected_trace_c = trace["corruption_rate"] * trace["t"]
    if float(
        np.max(np.abs(trace["cumulative_realized_C"] - expected_trace_c))
    ) > 1e-8:
        raise AssertionError("trajectory corruption accounting failed")
    terminal_trace = trace[trace["t"] == trace["T"]][
        ["seed", "T", "cumulative_pseudo_regret", "cumulative_realized_C"]
    ]
    terminal_raw = raw[
        (raw["suite"] == "corruption")
        & (raw["T"] == int(protocol["trajectory_horizon"]))
    ][["seed", "T", "pseudo_regret", "realized_C"]]
    terminal = terminal_trace.merge(
        terminal_raw, on=["seed", "T"], how="inner", validate="one_to_one"
    )
    if len(terminal) != len(protocol["seeds"]):
        raise AssertionError("trajectory terminal grid is incomplete")
    if float(
        np.max(
            np.abs(
                terminal["cumulative_pseudo_regret"] - terminal["pseudo_regret"]
            )
        )
    ) > 1e-9:
        raise AssertionError("trajectory regret endpoint does not match raw run")
    if float(
        np.max(
            np.abs(
                terminal["cumulative_realized_C"] - terminal["realized_C"]
            )
        )
    ) > 1e-9:
        raise AssertionError("trajectory corruption endpoint does not match raw run")
    realized_error = float(
        np.max(np.abs(raw["realized_C"] - raw["requested_C"]))
    )
    if realized_error > 1e-8 or float(raw["max_prefix_violation"].max()) > 1e-9:
        raise AssertionError("validation failed")

    args.output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output / "raw.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    trace.to_csv(args.output / "trajectory_raw.csv", index=False)
    trace_summary.to_csv(args.output / "trajectory_summary.csv", index=False)
    metadata = {
        "status": "PASS",
        "experiment_id": protocol["experiment_id"],
        "runs": len(raw),
        "simulated_rounds": int(raw["T"].sum()),
        "cells": len(summary),
        "seeds_per_cell": len(protocol["seeds"]),
        "maximum_prefix_violation": float(raw["max_prefix_violation"].max()),
        "maximum_realized_C_error": realized_error,
        "event_order_verified": bool(raw["pre_action_order_verified"].all()),
        "elapsed_seconds": time.time() - started,
    }
    (args.output / "validation.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
