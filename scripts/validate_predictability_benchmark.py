"""Independent reductions for the held-out predictability benchmark."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "predictability_benchmark"
TOL = 1e-12


def audit_primitive_runner_source() -> None:
    """Verify that the arm-baseline routine never touches mechanical words."""
    source = (HERE / "run_robustness_suite.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_primitive_one"
    ]
    assert len(functions) == 1
    names = {
        node.id for node in ast.walk(functions[0]) if isinstance(node, ast.Name)
    }
    attributes = {
        node.attr for node in ast.walk(functions[0]) if isinstance(node, ast.Attribute)
    }
    assert "MechanicalWords" not in names
    assert "words" not in names
    assert not ({"peek_action", "next_action"} & attributes)


def main() -> None:
    audit_primitive_runner_source()
    protocol = json.loads(
        (HERE / "predictability_benchmark_protocol.json").read_text(encoding="utf-8")
    )
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    calibration = pd.read_csv(RESULTS / "calibration_raw.csv")
    scores = pd.read_csv(RESULTS / "calibration_scores.csv")
    raw = pd.read_csv(RESULTS / "test_raw.csv")
    summary = pd.read_csv(RESULTS / "test_summary.csv")
    comparisons = pd.read_csv(RESULTS / "test_paired_comparisons.csv")

    calibration_seeds = set(int(v) for v in protocol["calibration"]["seeds"])
    test_seeds = set(int(v) for v in protocol["test"]["seeds"])
    pilot_seeds = set(
        int(v) for v in protocol["test"]["excluded_engineering_pilot_seeds"]
    )
    assert calibration_seeds.isdisjoint(test_seeds)
    assert pilot_seeds.isdisjoint(test_seeds)
    assert set(calibration["algorithm"]) == {"basis_barbar"}
    assert set(calibration["seed"].astype(int)) == calibration_seeds
    assert set(raw["seed"].astype(int)) == test_seeds
    assert set(raw["algorithm"]) == {
        "basis_barbar",
        "primitive_ucb1",
        "primitive_exp3",
    }
    expected_rates = {0.0, *(float(v) for v in protocol["corruption_rates"])}
    assert set(np.round(raw["corruption_rate"], 12)) == expected_rates
    assert len(raw) == 3 * len(expected_rates) * len(test_seeds)
    assert raw.groupby(["algorithm", "corruption_rate"]).size().eq(30).all()
    assert set(raw["corruption_direction"]) == {"optimal_support_down"}
    assert set(raw["block_length"].astype(int)) == {
        int(protocol["attack"]["block_length"])
    }
    assert np.max(np.abs(raw["realized_C"] - raw["requested_C"])) <= 1e-8
    assert raw["max_prefix_violation"].max() <= 1e-9
    assert raw["pre_label_order_verified"].all()
    assert set(raw["attack_target"]) == {
        "optimal_support_action",
        "next_primitive_action_in_optimal_support",
    }
    primitive = raw[raw["algorithm"].str.startswith("primitive_")]
    assert not primitive["algorithm_uses_vertices"].astype(bool).any()

    recomputed_scores = (
        calibration.groupby(["lambda_coefficient", "corruption_rate"])[
            "regret_over_T"
        ]
        .mean()
        .groupby("lambda_coefficient")
        .mean()
        .sort_values()
    )
    selected = float(recomputed_scores.index[0])
    assert abs(selected - float(selection["selected_lambda_coefficient"])) <= TOL
    stored_scores = scores.set_index("lambda_coefficient")["selection_score"]
    calibration_score_error = float(
        np.max(np.abs(recomputed_scores.sort_index() - stored_scores.sort_index()))
    )
    assert calibration_score_error <= TOL

    stored_summary = summary.set_index(["algorithm", "corruption_rate"])
    mean_errors: list[float] = []
    for keys, frame in raw.groupby(["algorithm", "corruption_rate"], sort=True):
        mean = float(frame["regret_over_T"].mean())
        stored = float(stored_summary.loc[keys, "regret_over_T_mean"])
        mean_errors.append(abs(mean - stored))
    summary_mean_error = max(mean_errors)
    assert summary_mean_error <= TOL

    stored_comparisons = comparisons.set_index(["comparison", "corruption_rate"])
    comparison_errors: list[float] = []
    for rate, frame in raw.groupby("corruption_rate", sort=True):
        pivot = frame.pivot(index="seed", columns="algorithm", values="regret_over_T")
        for baseline in ["primitive_ucb1", "primitive_exp3"]:
            name = f"basis_barbar_minus_{baseline}"
            difference = pivot["basis_barbar"] - pivot[baseline]
            stored = float(
                stored_comparisons.loc[(name, rate), "regret_over_T_difference_mean"]
            )
            comparison_errors.append(abs(float(difference.mean()) - stored))
    comparison_mean_error = max(comparison_errors)
    assert comparison_mean_error <= TOL

    report = {
        "status": "PASS",
        "calibration_and_test_seeds_disjoint": True,
        "engineering_pilot_and_test_seeds_disjoint": True,
        "selection_uses_barbar_only": True,
        "primitive_baseline_static_audit": True,
        "selected_lambda_coefficient": selected,
        "test_runs": int(len(raw)),
        "test_simulated_rounds": int(raw["T"].sum()),
        "all_prefix_feasible": True,
        "maximum_realized_C_error": float(
            np.max(np.abs(raw["realized_C"] - raw["requested_C"]))
        ),
        "calibration_score_reduction_error": calibration_score_error,
        "summary_mean_reduction_error": summary_mean_error,
        "comparison_mean_reduction_error": comparison_mean_error,
    }
    (RESULTS / "independent_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
