"""Independent arithmetic and design checks for the frozen large-K suite."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import enumerate_vertices


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "large_k_benchmark_protocol.json"
RESULTS = HERE / "results" / "large_k_benchmark"


def build_geometry(protocol: dict, k: int) -> tuple[int, float, bool, bool]:
    family = protocol["instance_family"]
    costs = np.asarray(
        [family["low_cost"], family["high_cost"]]
        + [family["distractor_cost"]] * (k - 2),
        dtype=float,
    )
    means = np.asarray(
        [family["optimal_low_mean"], family["optimal_high_mean"]]
        + [family["distractor_mean"]] * (k - 2),
        dtype=float,
    )
    rho = float(family["rho"])
    vertices = enumerate_vertices(costs, means, rho)
    values = np.asarray([vertex.value for vertex in vertices], dtype=float)
    order = np.argsort(values)[::-1]
    optimum = vertices[int(order[0])]
    support = np.flatnonzero(optimum.probabilities > 1e-12)
    augmented_costs = np.concatenate(([0.0], costs))
    mixed = len(support) == 2 and support[0] != 0
    binding = math.isclose(
        float(optimum.probabilities @ augmented_costs), rho, abs_tol=1e-12
    )
    unique = int(np.sum(np.isclose(values, values[order[0]], atol=1e-12))) == 1
    if not unique:
        raise AssertionError(f"K={k}: optimum is not unique")
    return len(vertices), float(values[order[0]] - values[order[1]]), mixed, binding


def check_grid(raw: pd.DataFrame, expected: set[tuple], key_columns: list[str]) -> None:
    observed = set(map(tuple, raw[key_columns].itertuples(index=False, name=None)))
    if observed != expected:
        missing = sorted(expected - observed)[:5]
        extra = sorted(observed - expected)[:5]
        raise AssertionError(f"grid mismatch; missing={missing}, extra={extra}")
    duplicate_keys = key_columns + ["seed"]
    if raw.duplicated(duplicate_keys).any():
        raise AssertionError(f"duplicate raw runs for {duplicate_keys}")


def check_summary(raw: pd.DataFrame, summary: pd.DataFrame) -> float:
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
    merged = summary.merge(recomputed, on=keys, how="outer", validate="one_to_one")
    if merged.isna().any().any():
        raise AssertionError("summary and raw grids do not match")
    errors = np.concatenate(
        [
            np.abs(merged["pseudo_regret_mean"] - merged["pseudo_regret_recomputed"]),
            np.abs(merged["regret_over_T_mean"] - merged["regret_over_T_recomputed"]),
        ]
    )
    return float(np.max(errors))


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    algorithms = [str(value) for value in protocol["algorithms"]]
    seeds = [int(value) for value in protocol["seeds"]]
    corruption = pd.read_csv(RESULTS / "corruption_raw.csv")
    fixed = pd.read_csv(RESULTS / "fixed_budget_raw.csv")
    corruption_summary = pd.read_csv(RESULTS / "corruption_summary.csv")
    fixed_summary = pd.read_csv(RESULTS / "fixed_budget_summary.csv")
    trajectory = pd.read_csv(RESULTS / "corruption_trajectory_raw.csv")

    expected_corruption = {
        (k, float(rate), algorithm)
        for k in protocol["arm_counts"]
        for rate in protocol["corruption_rates"]
        for algorithm in algorithms
    }
    check_grid(corruption, expected_corruption, ["K", "corruption_rate", "algorithm"])
    expected_fixed = {
        (int(horizon), float(budget), algorithm)
        for horizon in protocol["fixed_horizons"]
        for budget in protocol["fixed_budgets"]
        for algorithm in algorithms
    }
    check_grid(fixed, expected_fixed, ["T", "requested_C", "algorithm"])
    if not (corruption.groupby(["K", "corruption_rate", "algorithm"]).size() == len(seeds)).all():
        raise AssertionError("corruption cells do not all contain the declared seed count")
    if not (fixed.groupby(["T", "requested_C", "algorithm"]).size() == len(seeds)).all():
        raise AssertionError("fixed-budget cells do not all contain the declared seed count")

    all_raw = pd.concat([corruption, fixed], ignore_index=True)
    realized_error = float(np.max(np.abs(all_raw["realized_C"] - all_raw["requested_C"])))
    prefix_violation = float(all_raw["max_prefix_violation"].max())
    if realized_error > 1e-8 or prefix_violation > 1e-9:
        raise AssertionError("corruption accounting or prefix feasibility failed")
    if not all_raw["pre_label_order_verified"].all():
        raise AssertionError("event-order flag failed")
    primitive = all_raw[all_raw["algorithm"].isin(["primitive_ucb1", "primitive_exp3"])]
    if primitive["algorithm_uses_vertices"].astype(bool).any():
        raise AssertionError("a primitive baseline was marked as using vertices")

    geometry_rows = []
    for k in protocol["arm_counts"]:
        m, gap, mixed, binding = build_geometry(protocol, int(k))
        observed_m = set(corruption.loc[corruption["K"] == k, "M"].astype(int))
        if observed_m != {m}:
            raise AssertionError(f"K={k}: stored M differs from enumeration")
        if not math.isclose(gap, protocol["instance_family"]["minimum_vertex_gap"], abs_tol=1e-12):
            raise AssertionError(f"K={k}: gap mismatch")
        if not mixed or not binding:
            raise AssertionError(f"K={k}: optimum is not mixed and binding")
        geometry_rows.append((int(k), int(m), gap, mixed, binding))

    final_trace = trajectory[trajectory["t"] == trajectory["T"]]
    terminal = corruption[
        (corruption["K"] == protocol["trajectory_arm_count"])
        & np.isclose(
            corruption["corruption_rate"], protocol["trajectory_corruption_rate"]
        )
    ][["K", "algorithm", "seed", "pseudo_regret"]]
    joined = final_trace.merge(
        terminal, on=["K", "algorithm", "seed"], how="outer", validate="one_to_one"
    )
    trace_error = float(
        np.max(np.abs(joined["cumulative_pseudo_regret"] - joined["pseudo_regret"]))
    )
    if trace_error > 1e-9:
        raise AssertionError("trajectory terminals do not match raw terminal regret")

    summary_error = max(
        check_summary(corruption, corruption_summary),
        check_summary(fixed, fixed_summary),
    )
    if summary_error > 1e-10:
        raise AssertionError(f"summary mean mismatch: {summary_error}")

    lines = [
        "# Large-K benchmark validation",
        "",
        "Status: **PASS**",
        "",
        f"- Raw runs: {len(all_raw):,}",
        f"- Simulated rounds: {int(all_raw['T'].sum()):,}",
        f"- Seeds per cell: {len(seeds)}",
        f"- Maximum realized-budget error: {realized_error:.3g}",
        f"- Maximum prefix violation: {prefix_violation:.3g}",
        f"- Maximum summary-mean discrepancy: {summary_error:.3g}",
        f"- Maximum trajectory-terminal discrepancy: {trace_error:.3g}",
        "- All attacks are recorded as pre-label.",
        "- Primitive UCB1 and EXP3 are recorded as not using LP vertices.",
        "",
        "## Instance geometry",
        "",
        "| K | M | LP gap | Mixed optimum | Binding resource |",
        "|---:|---:|---:|:---:|:---:|",
    ]
    lines.extend(
        f"| {k} | {m} | {gap:.3f} | {'yes' if mixed else 'no'} | {'yes' if binding else 'no'} |"
        for k, m, gap, mixed, binding in geometry_rows
    )
    report = "\n".join(lines) + "\n"
    (HERE / "LARGE_K_BENCHMARK_VALIDATION.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
