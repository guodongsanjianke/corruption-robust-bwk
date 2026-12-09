"""Held-out benchmark for a block-wise action-predictability attack.

The protocol is frozen in ``predictability_benchmark_protocol.json``.  BARBAR's
confidence coefficient is selected using only BARBAR calibration losses.  The
three-learner comparison is then evaluated on disjoint test seeds.
"""

from __future__ import annotations

import argparse
import copy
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

from run_robustness_suite import PRIMITIVE_ALGORITHMS as ALGORITHMS, run_one


HERE = Path(__file__).resolve().parent
BOOTSTRAP_DRAWS = 10_000


def configured_task(
    base: dict[str, Any],
    protocol: dict[str, Any],
    algorithm: str,
    rate: float,
    seed: int,
    coefficient: float | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg["horizon"] = int(protocol["horizon"])
    if coefficient is not None:
        cfg["basis_barbar"]["lambda_coefficient"] = float(coefficient)
    return {
        "algorithm": algorithm,
        "attack": "none" if math.isclose(rate, 0.0) else "block_predictability",
        "corruption_rate": float(rate),
        "seed": int(seed),
        "config": cfg,
        "block_length": int(protocol["attack"]["block_length"]),
        "corruption_direction": "optimal_support_down",
        "attack_target": "optimal_support_action",
    }


def execute_tasks(tasks: list[dict[str, Any]], workers: int) -> pd.DataFrame:
    if workers == 1:
        rows = [run_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_one, tasks, chunksize=2))
    return pd.DataFrame(rows)


def bootstrap_mean(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def validate_raw(raw: pd.DataFrame) -> dict[str, Any]:
    requested_error = float(np.max(np.abs(raw["realized_C"] - raw["requested_C"])))
    prefix_error = float(raw["max_prefix_violation"].max())
    if requested_error > 1e-8:
        raise AssertionError(f"corruption accounting failed: {requested_error}")
    if prefix_error > 1e-9:
        raise AssertionError(f"prefix feasibility failed: {prefix_error}")
    if not raw["pre_label_order_verified"].all():
        raise AssertionError("the pre-label information order was not verified")
    return {
        "runs": int(len(raw)),
        "simulated_rounds": int(raw["T"].sum()),
        "maximum_realized_C_error": requested_error,
        "maximum_prefix_violation": prefix_error,
        "event_order_verified": True,
    }


def calibration(
    base: dict[str, Any],
    protocol: dict[str, Any],
    output: Path,
    workers: int,
) -> float:
    rates = [0.0] + [
        float(rate) for rate in protocol["corruption_rates"] if float(rate) <= 0.16
    ]
    coefficients = [
        float(value)
        for value in protocol["calibration"]["basis_barbar_lambda_coefficients"]
    ]
    seeds = [int(seed) for seed in protocol["calibration"]["seeds"]]
    tasks: list[dict[str, Any]] = []
    for coefficient in coefficients:
        for rate in rates:
            for seed in seeds:
                task = configured_task(
                    base, protocol, "basis_barbar", rate, seed, coefficient
                )
                task["lambda_coefficient"] = coefficient
                tasks.append(task)
    raw = execute_tasks(tasks, workers)
    raw["lambda_coefficient"] = [
        float(task["lambda_coefficient"]) for task in tasks
    ]
    checks = validate_raw(raw)

    cell = (
        raw.groupby(["lambda_coefficient", "corruption_rate"], sort=True)[
            "regret_over_T"
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    scores = (
        cell.groupby("lambda_coefficient", sort=True)["mean"]
        .mean()
        .rename("selection_score")
        .reset_index()
        .sort_values(["selection_score", "lambda_coefficient"])
    )
    selected = float(scores.iloc[0]["lambda_coefficient"])
    raw.to_csv(output / "calibration_raw.csv", index=False)
    cell.to_csv(output / "calibration_cells.csv", index=False)
    scores.to_csv(output / "calibration_scores.csv", index=False)
    (output / "selection.json").write_text(
        json.dumps(
            {
                "selected_lambda_coefficient": selected,
                "selection_metric": protocol["calibration"]["selection_metric"],
                "baseline_results_used": False,
                "validation": checks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return selected


def summarize_test(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    for group_id, ((algorithm, rate), frame) in enumerate(
        raw.groupby(["algorithm", "corruption_rate"], sort=True)
    ):
        values = frame["regret_over_T"].to_numpy(dtype=float)
        low, high = bootstrap_mean(values, 120_000_000 + group_id)
        summary_rows.append(
            {
                "algorithm": algorithm,
                "corruption_rate": float(rate),
                "requested_C": float(frame["requested_C"].iloc[0]),
                "n": int(len(frame)),
                "regret_over_T_mean": float(values.mean()),
                "regret_over_T_ci95_lower": low,
                "regret_over_T_ci95_upper": high,
                "pseudo_regret_mean": float(frame["pseudo_regret"].mean()),
                "attacked_target_capture_mean": float(
                    frame["attacked_target_capture"].dropna().mean()
                ),
                "max_prefix_violation": float(frame["max_prefix_violation"].max()),
            }
        )

    comparisons: list[dict[str, Any]] = []
    for rate in sorted(raw["corruption_rate"].unique()):
        frame = raw[np.isclose(raw["corruption_rate"], rate)]
        pivot = frame.pivot(index="seed", columns="algorithm", values="regret_over_T")
        if pivot.isna().any().any():
            raise AssertionError("paired comparison grid is incomplete")
        for comparison_id, baseline in enumerate(
            ["primitive_ucb1", "primitive_exp3"]
        ):
            difference = (
                pivot["basis_barbar"] - pivot[baseline]
            ).to_numpy(dtype=float)
            low, high = bootstrap_mean(
                difference, 130_000_000 + 1000 * comparison_id + int(round(100 * rate))
            )
            comparisons.append(
                {
                    "comparison": f"basis_barbar_minus_{baseline}",
                    "corruption_rate": float(rate),
                    "n": int(len(difference)),
                    "regret_over_T_difference_mean": float(difference.mean()),
                    "regret_over_T_difference_ci95_lower": low,
                    "regret_over_T_difference_ci95_upper": high,
                    "basis_barbar_better_in_seeds": int(np.sum(difference < 0)),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(comparisons)


def test(
    base: dict[str, Any],
    protocol: dict[str, Any],
    output: Path,
    workers: int,
    selected: float,
) -> dict[str, Any]:
    rates = [0.0] + [float(rate) for rate in protocol["corruption_rates"]]
    seeds = [int(seed) for seed in protocol["test"]["seeds"]]
    tasks = [
        configured_task(base, protocol, algorithm, rate, seed, selected)
        for algorithm in ALGORITHMS
        for rate in rates
        for seed in seeds
    ]
    raw = execute_tasks(tasks, workers)
    checks = validate_raw(raw)
    summary, comparisons = summarize_test(raw)
    raw.to_csv(output / "test_raw.csv", index=False)
    summary.to_csv(output / "test_summary.csv", index=False)
    comparisons.to_csv(output / "test_paired_comparisons.csv", index=False)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path, default=HERE / "predictability_benchmark_protocol.json"
    )
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument(
        "--output", type=Path, default=HERE / "results" / "predictability_benchmark"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--reuse-selection",
        action="store_true",
        help="reuse output/selection.json and rerun only the disjoint final test",
    )
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    base = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    if args.reuse_selection:
        selection_path = args.output / "selection.json"
        if not selection_path.exists():
            raise FileNotFoundError("--reuse-selection requires an existing selection.json")
        selected = float(
            json.loads(selection_path.read_text(encoding="utf-8"))[
                "selected_lambda_coefficient"
            ]
        )
    else:
        selected = calibration(base, protocol, args.output, args.workers)
    test_checks = test(base, protocol, args.output, args.workers, selected)
    metadata = {
        "status": "PASS",
        "protocol_id": protocol["protocol_id"],
        "selected_lambda_coefficient": selected,
        "selection_reused_for_fresh_test": bool(args.reuse_selection),
        "test_validation": test_checks,
        "elapsed_seconds": time.time() - start,
        "workers": args.workers,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "python": sys.version,
        "platform": platform.platform(),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
