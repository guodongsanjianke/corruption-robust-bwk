"""Validate the stored c_lambda sensitivity grid without rerunning simulations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    config = json.loads(
        (RESULTS / "lambda_sensitivity_config.json").read_text(encoding="utf-8")
    )
    raw = pd.read_csv(RESULTS / "lambda_sensitivity_raw.csv")
    summary = pd.read_csv(RESULTS / "lambda_sensitivity_summary.csv")
    epochs = pd.read_csv(RESULTS / "lambda_sensitivity_epochs.csv")

    coefficients = {float(value) for value in config["coefficients"]}
    budgets = {float(value) for value in config["budgets"]}
    seeds = {int(value) for value in config["seeds"]}
    expected_runs = len(coefficients) * len(budgets) * len(seeds)
    run_keys = ["lambda_coefficient", "requested_C", "seed"]
    if len(raw) != expected_runs or len(raw[run_keys].drop_duplicates()) != expected_runs:
        raise AssertionError("lambda grid is incomplete or contains duplicate runs")
    if set(raw["lambda_coefficient"]) != coefficients:
        raise AssertionError("coefficient grid mismatch")
    if set(raw["requested_C"]) != budgets or set(raw["seed"]) != seeds:
        raise AssertionError("budget or seed grid mismatch")
    if len(summary) != len(coefficients) * len(budgets):
        raise AssertionError("summary grid is incomplete")
    if not (summary["n"] == len(seeds)).all():
        raise AssertionError("summary cell has the wrong number of runs")

    maximum_prefix_violation = float(max(0.0, raw["max_prefix_violation"].max()))
    maximum_realized_c_error = float(
        np.max(np.abs(raw["realized_C"] - raw["requested_C"]))
    )
    if maximum_prefix_violation > 1e-9:
        raise AssertionError("prefix-feasibility check failed")
    if maximum_realized_c_error > 1e-8:
        raise AssertionError("corruption-budget check failed")
    if not (
        summary["regret_ci95_lower"]
        <= summary["regret_mean"] + 1e-12
    ).all() or not (
        summary["regret_ci95_upper"]
        >= summary["regret_mean"] - 1e-12
    ).all():
        raise AssertionError("invalid regret interval")

    theory = summary[np.isclose(summary["lambda_coefficient"], 4096.0)]
    if len(theory) != len(budgets):
        raise AssertionError("missing proof-sufficient checkpoint")
    if not theory["vacuous_no_completed_epochs"].all():
        raise AssertionError("4096 checkpoint unexpectedly completed an epoch")
    if len(epochs[np.isclose(epochs["lambda_coefficient"], 4096.0)]) != 0:
        raise AssertionError("stored completed epoch at the vacuous checkpoint")

    validation = {
        "status": "PASS",
        "runs": int(len(raw)),
        "cells": int(len(summary)),
        "seeds_per_cell": int(len(seeds)),
        "maximum_prefix_violation": maximum_prefix_violation,
        "maximum_realized_C_error": maximum_realized_c_error,
        "manuscript_coefficient_included": 0.5 in coefficients,
        "proof_sufficient_checkpoint_vacuous": True,
    }
    (RESULTS / "lambda_sensitivity_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
