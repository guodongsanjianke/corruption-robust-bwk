"""Finite-horizon sensitivity to the confidence coefficient c_lambda.

The grid includes the manuscript value 0.5, practical coefficients through 64,
and the explicit conservative sufficient constant 4096 derived in the
supplement.  At 4096 the first epoch exceeds the horizon, so pointwise
completed-epoch rates are undefined rather than silently treated as successes.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from run_experiments import enumerate_vertices, run_one


HERE = Path(__file__).resolve().parent
COEFFICIENTS = [
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    16.0,
    24.0,
    32.0,
    48.0,
    64.0,
    4096.0,
]
BUDGETS = [0.0, 800.0]
SEEDS = list(range(30))
BOOTSTRAP_DRAWS = 20_000


def execute(task: dict[str, Any]) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Run one independent coefficient--budget--seed cell."""
    cfg = deepcopy(task["config"])
    cfg["basis_barbar"]["lambda_coefficient"] = float(task["coefficient"])
    vertices = enumerate_vertices(
        np.asarray(cfg["costs"], dtype=float),
        np.asarray(cfg["means"], dtype=float),
        float(cfg["rho"]),
    )
    row, epochs, _ = run_one(
        "basis_barbar",
        cfg,
        int(task["seed"]),
        float(task["requested_C"]),
        vertices,
        trace=False,
    )
    row["lambda_coefficient"] = float(task["coefficient"])
    for epoch in epochs:
        epoch["lambda_coefficient"] = float(task["coefficient"])
    return row, epochs


def bootstrap_mean(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def cluster_bootstrap_rate(
    successes: np.ndarray, totals: np.ndarray, seed: int
) -> tuple[float, float]:
    """Resample independent runs and recompute the pooled label-epoch rate."""
    rng = np.random.default_rng(seed)
    n = len(successes)
    indices = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    numerators = successes[indices].sum(axis=1)
    denominators = totals[indices].sum(axis=1)
    rates = np.divide(
        numerators,
        denominators,
        out=np.zeros_like(numerators, dtype=float),
        where=denominators > 0,
    )
    lower, upper = np.quantile(rates, [0.025, 0.975])
    return float(lower), float(upper)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    phat = successes / n
    denominator = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denominator
    half = (
        z
        * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    tasks = [
        {
            "config": cfg,
            "coefficient": coefficient,
            "requested_C": c_value,
            "seed": seed,
        }
        for coefficient in COEFFICIENTS
        for c_value in BUDGETS
        for seed in SEEDS
    ]
    if args.workers == 1:
        completed = [execute(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            completed = list(pool.map(execute, tasks, chunksize=2))
    rows = [row for row, _ in completed]
    epoch_rows = [epoch for _, epochs in completed for epoch in epochs]

    raw = pd.DataFrame(rows)
    epochs = pd.DataFrame(epoch_rows)
    complete = epochs[epochs.complete.astype(str).str.lower().isin(["true", "1"])].copy()
    complete["epoch_length"] = complete.epoch_end - complete.epoch_start + 1
    complete["rhs"] = 2 * complete.epoch_C / complete.epoch_length + complete.g_before / 16
    complete["estimate_event"] = complete.absolute_error <= complete.rhs + 1e-12
    complete["count_event"] = complete.actual_count <= 2 * complete.nominal_count

    completed_event = (
        complete.groupby(["lambda_coefficient", "requested_C", "seed"])
        .agg(
            completed_label_epochs=("label", "count"),
            estimator_successes=("estimate_event", "sum"),
            count_successes=("count_event", "sum"),
            estimator_all_holds=("estimate_event", "all"),
            count_all_holds=("count_event", "all"),
        )
        .reset_index()
    )
    run_keys = raw[["lambda_coefficient", "requested_C", "seed"]].drop_duplicates()
    run_event = run_keys.merge(
        completed_event,
        on=["lambda_coefficient", "requested_C", "seed"],
        how="left",
        validate="one_to_one",
    )
    for column in ["completed_label_epochs", "estimator_successes", "count_successes"]:
        run_event[column] = run_event[column].fillna(0).astype(int)
    for column in ["estimator_all_holds", "count_all_holds"]:
        run_event[column] = run_event[column].fillna(True).astype(bool)

    summary_rows: list[dict[str, object]] = []
    for group_index, ((coefficient, requested_c), cell) in enumerate(
        raw.groupby(["lambda_coefficient", "requested_C"], sort=True)
    ):
        cell = cell.sort_values("seed")
        run_cell = run_event[
            (run_event["lambda_coefficient"] == coefficient)
            & np.isclose(run_event["requested_C"], requested_c)
        ].sort_values("seed")
        if len(cell) != len(SEEDS) or len(run_cell) != len(SEEDS):
            raise AssertionError("every lambda cell must contain all independent seeds")

        regrets = cell["pseudo_regret"].to_numpy(dtype=float)
        regret_low, regret_high = bootstrap_mean(regrets, 74_000_000 + group_index)
        totals = run_cell["completed_label_epochs"].to_numpy(dtype=int)
        estimator_successes = run_cell["estimator_successes"].to_numpy(dtype=int)
        count_successes = run_cell["count_successes"].to_numpy(dtype=int)
        if totals.sum() > 0:
            estimator_rate = float(estimator_successes.sum() / totals.sum())
            count_rate = float(count_successes.sum() / totals.sum())
            estimator_low, estimator_high = cluster_bootstrap_rate(
                estimator_successes, totals, 75_000_000 + group_index
            )
            count_low, count_high = cluster_bootstrap_rate(
                count_successes, totals, 76_000_000 + group_index
            )
        else:
            estimator_rate = count_rate = math.nan
            estimator_low = estimator_high = math.nan
            count_low = count_high = math.nan
        estimator_simultaneous = int(run_cell["estimator_all_holds"].sum())
        count_simultaneous = int(run_cell["count_all_holds"].sum())
        estimator_sim_low, estimator_sim_high = wilson_interval(
            estimator_simultaneous, len(SEEDS)
        )
        count_sim_low, count_sim_high = wilson_interval(
            count_simultaneous, len(SEEDS)
        )
        summary_rows.append(
            {
                "lambda_coefficient": coefficient,
                "requested_C": requested_c,
                "n": len(cell),
                "regret_mean": float(regrets.mean()),
                "regret_std": float(regrets.std(ddof=1)),
                "regret_ci95_lower": regret_low,
                "regret_ci95_upper": regret_high,
                "wrong_basis_mean": float(cell["wrong_basis_count"].mean()),
                "completed_epochs_mean": float(cell["completed_epochs"].mean()),
                "completed_label_epochs": int(totals.sum()),
                "vacuous_no_completed_epochs": bool(totals.sum() == 0),
                "estimator_event_rate": estimator_rate,
                "estimator_event_rate_ci95_lower": estimator_low,
                "estimator_event_rate_ci95_upper": estimator_high,
                "count_event_rate": count_rate,
                "count_event_rate_ci95_lower": count_low,
                "count_event_rate_ci95_upper": count_high,
                "estimator_simultaneous_runs": estimator_simultaneous,
                "estimator_simultaneous_run_rate": estimator_simultaneous / len(SEEDS),
                "estimator_simultaneous_ci95_lower": estimator_sim_low,
                "estimator_simultaneous_ci95_upper": estimator_sim_high,
                "count_simultaneous_runs": count_simultaneous,
                "count_simultaneous_run_rate": count_simultaneous / len(SEEDS),
                "count_simultaneous_ci95_lower": count_sim_low,
                "count_simultaneous_ci95_upper": count_sim_high,
            }
        )

    summary = pd.DataFrame(summary_rows)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    raw.to_csv(results / "lambda_sensitivity_raw.csv", index=False)
    complete.to_csv(results / "lambda_sensitivity_epochs.csv", index=False)
    run_event.to_csv(results / "lambda_sensitivity_run_events.csv", index=False)
    summary.to_csv(results / "lambda_sensitivity_summary.csv", index=False)
    metadata = {
        "coefficients": COEFFICIENTS,
        "budgets": BUDGETS,
        "seeds": SEEDS,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "workers": args.workers,
        "grid_status": (
            "the grid contains the manuscript coefficient 0.5, practical "
            "coefficients through 64, and the explicit "
            "conservative sufficient constant derived after the theory--experiment audit"
        ),
        "uncertainty": {
            "regret": "seed-level percentile bootstrap",
            "pointwise_estimator_event": "run-cluster percentile bootstrap",
            "simultaneous_estimator_event": "run-level Wilson interval",
        },
    }
    (results / "lambda_sensitivity_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
