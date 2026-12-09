"""Independent arithmetic and design audit for the four-panel main figure."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import enumerate_vertices


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "main_figure_benchmark_protocol.json"
RESULTS = HERE / "results" / "main_figure_benchmark"
LARGE_K = HERE / "results" / "large_k_benchmark"


def maximum_mean_error(raw: pd.DataFrame, summary: pd.DataFrame) -> float:
    keys = [
        "suite", "K", "M", "minimum_vertex_gap", "T", "requested_C",
        "corruption_rate", "algorithm", "attack",
    ]
    recomputed = (
        raw.groupby(keys, sort=True)[["pseudo_regret", "regret_over_T"]]
        .mean()
        .reset_index()
        .rename(
            columns={
                "pseudo_regret": "pseudo_regret_recomputed",
                "regret_over_T": "regret_over_T_recomputed",
            }
        )
    )
    joined = summary.merge(recomputed, on=keys, how="outer", validate="one_to_one")
    if joined.isna().any().any():
        raise AssertionError("raw and summary grids differ")
    errors = np.concatenate(
        [
            np.abs(joined["pseudo_regret_mean"] - joined["pseudo_regret_recomputed"]),
            np.abs(joined["regret_over_T_mean"] - joined["regret_over_T_recomputed"]),
        ]
    )
    return float(errors.max())


def maximum_trace_mean_error(raw: pd.DataFrame, summary: pd.DataFrame) -> float:
    keys = [
        "suite", "K", "M", "minimum_vertex_gap", "T", "requested_C",
        "corruption_rate", "algorithm", "attack", "t",
    ]
    recomputed = (
        raw.groupby(keys, sort=True)["cumulative_pseudo_regret"]
        .mean()
        .reset_index(name="trace_recomputed")
    )
    joined = summary.merge(recomputed, on=keys, how="outer", validate="one_to_one")
    if joined.isna().any().any():
        raise AssertionError("trajectory raw and summary grids differ")
    return float(
        np.abs(joined["cumulative_pseudo_regret_mean"] - joined["trace_recomputed"]).max()
    )


def geometry_check(protocol: dict) -> list[tuple[int, int, float]]:
    family = protocol["instance_family"]
    rows: list[tuple[int, int, float]] = []
    for k in protocol["scale_arm_counts"]:
        costs = np.asarray(
            [family["low_cost"], family["high_cost"]]
            + [family["distractor_cost"]] * (int(k) - 2),
            dtype=float,
        )
        means = np.asarray(
            [family["optimal_low_mean"], family["optimal_high_mean"]]
            + [family["distractor_mean"]] * (int(k) - 2),
            dtype=float,
        )
        vertices = enumerate_vertices(costs, means, float(family["rho"]))
        values = np.asarray([vertex.value for vertex in vertices], dtype=float)
        order = np.argsort(values)[::-1]
        if np.sum(np.isclose(values, values[order[0]], atol=1e-12)) != 1:
            raise AssertionError(f"K={k}: optimum is not unique")
        optimum = vertices[int(order[0])]
        support = np.flatnonzero(optimum.probabilities > 1e-12)
        augmented_costs = np.concatenate(([0.0], costs))
        if len(support) != 2 or support[0] == 0:
            raise AssertionError(f"K={k}: optimum is not a two-arm mixture")
        if not math.isclose(
            float(optimum.probabilities @ augmented_costs),
            float(family["rho"]),
            abs_tol=1e-12,
        ):
            raise AssertionError(f"K={k}: resource does not bind")
        gap = float(values[order[0]] - values[order[1]])
        if not math.isclose(gap, float(family["minimum_vertex_gap"]), abs_tol=1e-12):
            raise AssertionError(f"K={k}: LP gap mismatch")
        rows.append((int(k), len(vertices), gap))
    return rows


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    validation = json.loads((RESULTS / "validation.json").read_text(encoding="utf-8"))
    effective_protocol = json.loads(
        (RESULTS / "effective_protocol.json").read_text(encoding="utf-8")
    )
    expected_coefficient = float(protocol["basis_barbar_lambda_coefficient"])
    if not math.isclose(
        float(validation["basis_barbar_lambda_coefficient"]),
        expected_coefficient,
        abs_tol=0.0,
    ):
        raise AssertionError("validation record uses a different c_lambda")
    if not math.isclose(
        float(effective_protocol["basis_barbar_lambda_coefficient"]),
        expected_coefficient,
        abs_tol=0.0,
    ):
        raise AssertionError("effective protocol uses a different c_lambda")
    raw = pd.read_csv(RESULTS / "raw.csv")
    summary = pd.read_csv(RESULTS / "summary.csv")
    trace = pd.read_csv(RESULTS / "trajectory_raw.csv")
    trace_summary = pd.read_csv(RESULTS / "trajectory_summary.csv")
    old_raw = pd.read_csv(LARGE_K / "corruption_raw.csv")
    old_summary = pd.read_csv(LARGE_K / "corruption_summary.csv")

    algorithms = [str(value) for value in protocol["algorithms"]]
    seeds = [int(value) for value in protocol["seeds"]]
    fixed_cells = {
        (int(protocol["fixed_budget_arm_count"]), int(horizon))
        for horizon in protocol["fixed_horizons"]
    }
    fixed_cells.update(
        (int(k), int(protocol["scale_horizon"]))
        for k in protocol["scale_arm_counts"]
    )
    expected_new_cells = {
        ("fixed_budget", k, horizon, algorithm)
        for k, horizon in fixed_cells
        for algorithm in algorithms
    }
    expected_new_cells.update(
        {
            (
                "corruption",
                int(protocol["proportional_arm_count"]),
                int(protocol["proportional_horizon"]),
                algorithm,
            )
            for algorithm in algorithms
        }
    )
    observed_new_cells = set(
        map(
            tuple,
            raw[["suite", "K", "T", "algorithm"]].drop_duplicates().itertuples(
                index=False, name=None
            ),
        )
    )
    if observed_new_cells != expected_new_cells:
        raise AssertionError("new experiment grid differs from the frozen protocol")
    if raw.duplicated(["suite", "K", "T", "algorithm", "seed"]).any():
        raise AssertionError("duplicate formal runs")
    if not (raw.groupby(["suite", "K", "T", "algorithm"]).size() == len(seeds)).all():
        raise AssertionError("not every new cell contains 30 seeds")

    budget_error = float(np.max(np.abs(raw["realized_C"] - raw["requested_C"])))
    prefix_violation = float(raw["max_prefix_violation"].max())
    path_error = float(
        np.max(
            np.abs(
                trace["realized_C"]
                - float(protocol["proportional_corruption_rate"]) * trace["t"]
            )
        )
    )
    if budget_error > 1e-8 or prefix_violation > 1e-9 or path_error > 1e-8:
        raise AssertionError("budget, prefix, or proportional-path audit failed")
    if not raw["pre_label_order_verified"].all():
        raise AssertionError("pre-action event order is not verified")
    primitive = raw[raw["algorithm"].isin(["primitive_ucb1", "primitive_exp3"])]
    if primitive["algorithm_uses_vertices"].astype(bool).any():
        raise AssertionError("a primitive baseline was marked as using LP vertices")

    mean_error = maximum_mean_error(raw, summary)
    trace_error = maximum_trace_mean_error(trace, trace_summary)
    if mean_error > 1e-10 or trace_error > 1e-10:
        raise AssertionError("stored summary means do not match raw data")
    for stem in ["pseudo_regret", "regret_over_T"]:
        if not (
            (summary[f"{stem}_ci95_lower"] <= summary[f"{stem}_mean"])
            & (summary[f"{stem}_mean"] <= summary[f"{stem}_ci95_upper"])
        ).all():
            raise AssertionError(f"{stem} mean lies outside a reported interval")

    sweep = old_raw[
        (old_raw["K"] == int(protocol["fixed_budget_arm_count"]))
        & (old_raw["T"] == int(protocol["corruption_sweep_horizon"]))
    ]
    sweep_summary = old_summary[
        (old_summary["K"] == int(protocol["fixed_budget_arm_count"]))
        & (old_summary["T"] == int(protocol["corruption_sweep_horizon"]))
    ]
    if len(sweep) != 11 * len(algorithms) * 30 or len(sweep_summary) != 11 * len(algorithms):
        raise AssertionError("the reused K=8 corruption sweep is incomplete")
    if set(np.round(sweep["corruption_rate"], 12)) != set(
        np.round(np.arange(0, 0.201, 0.02), 12)
    ):
        raise AssertionError("the reused sweep rates differ from the declared grid")
    old_budget_error = float(
        np.max(np.abs(sweep["realized_C"] - sweep["requested_C"]))
    )
    old_prefix_violation = float(sweep["max_prefix_violation"].max())
    if old_budget_error > 1e-8 or old_prefix_violation > 1e-9:
        raise AssertionError("the reused sweep fails its original audit")

    geometry = geometry_check(protocol)
    total_runs = len(raw) + len(sweep)
    total_rounds = int(raw["T"].sum() + sweep["T"].sum())
    lines = [
        "# Four-panel main-figure validation",
        "",
        "Status: **PASS**",
        "",
        f"- New formal runs: {len(raw):,}",
        f"- Reused frozen sweep runs: {len(sweep):,}",
        f"- Total main-figure runs: {total_runs:,}",
        f"- Total simulated rounds represented: {total_rounds:,}",
        f"- Seeds per cell: {len(seeds)} (new) and 30 (reused sweep)",
        f"- Maximum realized-budget error: {max(budget_error, old_budget_error):.3g}",
        f"- Maximum prefix violation: {max(prefix_violation, old_prefix_violation):.3g}",
        f"- Maximum C_t path error at plotted checkpoints: {path_error:.3g}",
        f"- Maximum new summary-mean discrepancy: {mean_error:.3g}",
        f"- Maximum trajectory-mean discrepancy: {trace_error:.3g}",
        "- All attacks are recorded as pre-action and pre-label.",
        "- Primitive UCB1 and EXP3 do not enumerate LP vertices.",
        "",
        "## Instance geometry",
        "",
        "| K | M | LP gap | Unique mixed binding optimum |",
        "|---:|---:|---:|:---:|",
    ]
    lines.extend(f"| {k} | {m} | {gap:.3f} | yes |" for k, m, gap in geometry)
    report = "\n".join(lines) + "\n"
    (HERE / "MAIN_FIGURE_BENCHMARK_VALIDATION.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
