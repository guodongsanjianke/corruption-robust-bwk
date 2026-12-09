"""Run known-cost UCB-Simplex-Skip on the supplementary figure grids.

The algorithm implementation is imported unchanged from
``run_same_constraint_baseline.py``.  This driver adds the structured
same-constraint comparator to the existing K=12/16 attack-coverage sweep and
the K=16 four-budget horizon sweep.  The companion JSON protocol fixes every
cell, seed, parameter, and validation rule before execution.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_large_k_benchmark import configured_task
from run_same_constraint_baseline import bootstrap_mean, run_one


HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "uss_supplement_grid_protocol.json"
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_FAMILY = HERE / "large_k_benchmark_protocol.json"
DEFAULT_OUTPUT = HERE / "results" / "uss_supplement_grid"


def build_tasks(
    protocol: dict[str, Any],
    base: dict[str, Any],
    family: dict[str, Any],
    quick: bool,
) -> list[dict[str, Any]]:
    seeds = [int(value) for value in protocol["seeds"]]
    coverage_ks = [int(value) for value in protocol["coverage"]["arm_counts"]]
    coverage_rates = [
        float(value) for value in protocol["coverage"]["corruption_rates"]
    ]
    fixed_horizons = [
        int(value) for value in protocol["fixed_budget"]["horizons"]
    ]
    fixed_budgets = [
        float(value) for value in protocol["fixed_budget"]["budgets"]
    ]
    if quick:
        seeds = seeds[:2]
        coverage_rates = [
            coverage_rates[0],
            coverage_rates[len(coverage_rates) // 2],
            coverage_rates[-1],
        ]
        fixed_horizons = [
            fixed_horizons[0],
            fixed_horizons[len(fixed_horizons) // 2],
            fixed_horizons[-1],
        ]
        fixed_budgets = [fixed_budgets[0], fixed_budgets[-1]]

    if seeds != [int(value) for value in family["seeds"]][: len(seeds)]:
        raise AssertionError("supplement USS seeds differ from the family protocol")
    if not quick:
        if coverage_ks != [12, 16]:
            raise AssertionError("coverage arm counts changed")
        if coverage_rates != [
            float(value) for value in family["corruption_rates"]
        ]:
            raise AssertionError("coverage rates differ from the family protocol")
        if fixed_horizons != [int(value) for value in family["fixed_horizons"]]:
            raise AssertionError("fixed horizons differ from the family protocol")
        if fixed_budgets != [float(value) for value in family["fixed_budgets"]]:
            raise AssertionError("fixed budgets differ from the family protocol")

    algorithm = str(protocol["algorithm"])
    tasks: list[dict[str, Any]] = []
    for k in coverage_ks:
        for rate in coverage_rates:
            for seed in seeds:
                task = configured_task(
                    base,
                    family,
                    "corruption",
                    k,
                    int(protocol["coverage"]["horizon"]),
                    algorithm,
                    seed,
                    corruption_rate=rate,
                )
                # Supplementary figures use terminal cells only.
                task.pop("trace_times", None)
                tasks.append(task)

    fixed_k = int(protocol["fixed_budget"]["arm_count"])
    eta = float(family["instance_family"]["corruption_per_attacked_round"])
    if any(
        budget > eta * horizon + 1e-12
        for budget in fixed_budgets
        for horizon in fixed_horizons
    ):
        raise AssertionError("a fixed budget exceeds the attainable corruption")
    for budget in fixed_budgets:
        for horizon in fixed_horizons:
            for seed in seeds:
                task = configured_task(
                    base,
                    family,
                    "fixed_budget",
                    fixed_k,
                    horizon,
                    algorithm,
                    seed,
                    fixed_budget=budget,
                )
                task.pop("trace_times", None)
                tasks.append(task)
    return tasks


def execute(
    task: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    row = run_one(task, protocol)
    trace = row.pop("_trace")
    if trace:
        raise AssertionError("supplement grid unexpectedly produced a trace")
    return row


def summarize(raw: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    keys = [
        "suite",
        "K",
        "M",
        "minimum_vertex_gap",
        "T",
        "requested_C",
        "corruption_rate",
        "algorithm",
        "attack",
    ]
    rows: list[dict[str, Any]] = []
    repetitions = int(protocol["bootstrap_repetitions"])
    seed0 = int(protocol["bootstrap_seed"])
    for group_id, (values, frame) in enumerate(raw.groupby(keys, sort=True)):
        data = frame["pseudo_regret"].to_numpy(dtype=float)
        low, high = bootstrap_mean(data, repetitions, seed0 + group_id)
        rows.append(
            {
                **dict(zip(keys, values)),
                "n": int(len(frame)),
                "pseudo_regret_mean": float(data.mean()),
                "pseudo_regret_ci95_lower": low,
                "pseudo_regret_ci95_upper": high,
                "regret_over_T_mean": float(frame["regret_over_T"].mean()),
                "target_support_fraction_mean": float(
                    frame["target_support_fraction"].mean()
                ),
                "attacked_target_capture_mean": float(
                    frame["attacked_target_capture"].mean()
                ),
                "max_prefix_violation": float(
                    frame["max_prefix_violation"].max()
                ),
                "maximum_realized_C_error": float(
                    np.max(
                        np.abs(
                            frame["realized_C"].to_numpy(float)
                            - frame["requested_C"].to_numpy(float)
                        )
                    )
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def validate(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    protocol: dict[str, Any],
    quick: bool,
) -> dict[str, Any]:
    seeds_per_cell = 2 if quick else len(protocol["seeds"])
    if not (summary["n"] == seeds_per_cell).all():
        raise AssertionError("incomplete seed grid")
    if raw["pseudo_regret"].isna().any():
        raise AssertionError("missing regret")
    if not raw["pre_action_order_verified"].astype(bool).all():
        raise AssertionError("pre-action event order was not verified")
    if not raw["same_constraint_baseline"].astype(bool).all():
        raise AssertionError("a run was not marked as the same-constraint baseline")
    if set(raw["algorithm"]) != {str(protocol["algorithm"])}:
        raise AssertionError("unexpected algorithm")

    action_columns = [
        column for column in raw.columns if column.startswith("action_count_a")
    ]
    if not np.array_equal(
        raw[action_columns].fillna(0).sum(axis=1).to_numpy(dtype=int),
        raw["T"].to_numpy(dtype=int),
    ):
        raise AssertionError("action counts do not sum to the horizon")
    maximum_prefix_violation = float(raw["max_prefix_violation"].max())
    maximum_realized_c_error = float(
        np.max(
            np.abs(
                raw["realized_C"].to_numpy(float)
                - raw["requested_C"].to_numpy(float)
            )
        )
    )
    if maximum_prefix_violation > 1e-9:
        raise AssertionError("prefix feasibility failed")
    if maximum_realized_c_error > 1e-8:
        raise AssertionError("corruption accounting failed")

    run_keys = ["suite", "K", "T", "requested_C", "seed"]
    if len(raw[run_keys].drop_duplicates()) != len(raw):
        raise AssertionError("duplicate run keys")
    if not quick:
        expected_cells = (
            len(protocol["coverage"]["arm_counts"])
            * len(protocol["coverage"]["corruption_rates"])
            + len(protocol["fixed_budget"]["horizons"])
            * len(protocol["fixed_budget"]["budgets"])
        )
        expected_runs = expected_cells * len(protocol["seeds"])
        if len(summary) != expected_cells or len(raw) != expected_runs:
            raise AssertionError("terminal grid size differs from the protocol")
        coverage = summary[summary["suite"] == "corruption"]
        fixed = summary[summary["suite"] == "fixed_budget"]
        if set(coverage["K"]) != {12, 16}:
            raise AssertionError("coverage arm counts are incomplete")
        if set(fixed["K"]) != {16}:
            raise AssertionError("fixed-budget arm count changed")
        if not coverage.groupby("K").size().eq(11).all():
            raise AssertionError("coverage sweep is incomplete")
        if len(fixed) != 44:
            raise AssertionError("fixed-budget sweep is incomplete")

    return {
        "runs": int(len(raw)),
        "simulated_rounds": int(raw["T"].sum()),
        "cells": int(len(summary)),
        "seeds_per_cell": int(seeds_per_cell),
        "maximum_prefix_violation": maximum_prefix_violation,
        "maximum_realized_C_error": maximum_realized_c_error,
        "event_order_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--family", type=Path, default=DEFAULT_FAMILY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    base = json.loads(args.config.read_text(encoding="utf-8"))
    family = json.loads(args.family.read_text(encoding="utf-8"))
    tasks = build_tasks(protocol, base, family, args.quick)
    started = time.time()

    rows: list[dict[str, Any]] = []
    if args.workers == 1:
        for index, task in enumerate(tasks, start=1):
            rows.append(execute(task, protocol))
            if index % 100 == 0 or index == len(tasks):
                print(f"completed {index}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(execute, task, protocol)
                for task in tasks
            ]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if index % 100 == 0 or index == len(tasks):
                    print(f"completed {index}/{len(tasks)}", flush=True)

    raw = pd.DataFrame(rows).sort_values(
        ["suite", "K", "requested_C", "T", "seed"]
    ).reset_index(drop=True)
    summary = summarize(raw, protocol)
    checks = validate(raw, summary, protocol, args.quick)
    metadata = {
        "status": "PASS",
        "experiment_id": protocol["experiment_id"],
        "quick": bool(args.quick),
        **checks,
        "elapsed_seconds": time.time() - started,
        "workers": int(args.workers),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    raw.to_csv(args.output / f"raw{suffix}.csv", index=False)
    summary.to_csv(args.output / f"summary{suffix}.csv", index=False)
    (args.output / f"validation{suffix}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
