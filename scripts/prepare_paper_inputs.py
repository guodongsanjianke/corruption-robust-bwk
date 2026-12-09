"""Prepare the exact MATLAB inputs used by the current paper figures and tables.

Run this script after the full simulation drivers listed in README.md.  It
copies only audited summary tables and derives both the eight-arm coverage
slice and the quadratic-vertex stress slice deterministically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARTIFACT_ROOT = HERE.parent
DEFAULT_RESULTS = HERE / "results"
DEFAULT_INPUTS = ARTIFACT_ROOT / "matlab" / "inputs"


@dataclass(frozen=True)
class TableSpec:
    source: Path
    destination: str
    expected_rows: int


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"missing full-run summary: {path}\n"
            "Run the corresponding simulation command in README.md first."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def validate_summary(
    name: str,
    fields: list[str],
    rows: list[dict[str, str]],
    expected_rows: int,
) -> None:
    if len(rows) != expected_rows:
        raise ValueError(
            f"{name}: expected {expected_rows} rows, found {len(rows)}"
        )
    if "n" not in fields or any(int(float(row["n"])) != 30 for row in rows):
        raise ValueError(f"{name}: every paper-facing cell must contain 30 seeds")
    if "max_prefix_violation" in fields:
        maximum = max(float(row["max_prefix_violation"]) for row in rows)
        if maximum > 1e-9:
            raise ValueError(
                f"{name}: maximum prefix violation {maximum:.3g} exceeds 1e-9"
            )
    if "maximum_realized_C_error" in fields:
        maximum = max(float(row["maximum_realized_C_error"]) for row in rows)
        if maximum > 1e-8:
            raise ValueError(
                f"{name}: realized-budget error {maximum:.3g} exceeds 1e-8"
            )

    for mean_name in (
        "pseudo_regret_mean",
        "regret_over_T_mean",
        "cumulative_pseudo_regret_mean",
    ):
        lower_name = mean_name.replace("_mean", "_ci95_lower")
        upper_name = mean_name.replace("_mean", "_ci95_upper")
        if {mean_name, lower_name, upper_name}.issubset(fields):
            for row in rows:
                lower = float(row[lower_name])
                mean = float(row[mean_name])
                upper = float(row[upper_name])
                if lower > mean + 1e-12 or upper < mean - 1e-12:
                    raise ValueError(f"{name}: confidence interval misses its mean")


def write_table(
    path: Path, fields: list[str], rows: list[dict[str, str]]
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(row: dict[str, str], key: str) -> float:
    return float(row[key])


def validate_parameter_lineage(results_root: Path, *, paper_only: bool = False) -> None:
    main_protocol = json.loads(
        (HERE / "main_figure_benchmark_protocol.json").read_text(encoding="utf-8")
    )
    main_validation = json.loads(
        (
            results_root
            / "main_figure_benchmark"
            / "validation.json"
        ).read_text(encoding="utf-8")
    )
    main_effective = json.loads(
        (
            results_root
            / "main_figure_benchmark"
            / "effective_protocol.json"
        ).read_text(encoding="utf-8")
    )
    main_expected = float(main_protocol["basis_barbar_lambda_coefficient"])
    for name, record, key in (
        (
            "main-figure validation",
            main_validation,
            "basis_barbar_lambda_coefficient",
        ),
        (
            "main-figure effective protocol",
            main_effective,
            "basis_barbar_lambda_coefficient",
        ),
    ):
        if not math.isclose(float(record[key]), main_expected, abs_tol=0.0):
            raise ValueError(
                f"{name} uses c_lambda={record[key]}, expected {main_expected}"
            )

    large_protocol = json.loads(
        (HERE / "large_k_benchmark_protocol.json").read_text(encoding="utf-8")
    )
    large_expected = float(large_protocol["basis_barbar_lambda_coefficient"])
    for suite in ("corruption", "fixed_budget"):
        record = json.loads(
            (
                results_root
                / "large_k_benchmark"
                / f"{suite}_validation.json"
            ).read_text(encoding="utf-8")
        )
        if not math.isclose(
            float(record["lambda_coefficient"]), large_expected, abs_tol=0.0
        ):
            raise ValueError(
                f"large-K {suite} uses c_lambda={record['lambda_coefficient']}, "
                f"expected {large_expected}"
            )

    if paper_only:
        return

    quadratic_protocol = json.loads(
        (HERE / "quadratic_stress_protocol.json").read_text(encoding="utf-8")
    )
    quadratic_validation = json.loads(
        (
            results_root
            / "large_k_benchmark_v1_quadratic_archive"
            / "corruption_validation.json"
        ).read_text(encoding="utf-8")
    )
    quadratic_expected = float(
        quadratic_protocol["basis_barbar_lambda_coefficient"]
    )
    if not math.isclose(
        float(quadratic_validation["lambda_coefficient"]),
        quadratic_expected,
        abs_tol=0.0,
    ):
        raise ValueError(
            "quadratic stress validation uses a different c_lambda"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--paper-only",
        action="store_true",
        help="prepare only the eight input tables used by the current paper figures",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS,
        help="root containing fresh full-run output directories",
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=DEFAULT_INPUTS,
        help="destination MATLAB input directory",
    )
    args = parser.parse_args()
    validate_parameter_lineage(args.results_root, paper_only=args.paper_only)

    specs = (
        TableSpec(
            args.results_root / "large_k_benchmark" / "corruption_summary.csv",
            "large_k_corruption.csv",
            99,
        ),
        TableSpec(
            args.results_root / "large_k_benchmark" / "fixed_budget_summary.csv",
            "large_k_fixed_budget.csv",
            132,
        ),
        TableSpec(
            args.results_root / "main_figure_benchmark" / "summary.csv",
            "main_figure_summary.csv",
            57,
        ),
        TableSpec(
            args.results_root / "main_figure_benchmark" / "trajectory_summary.csv",
            "main_figure_trajectory.csv",
            183,
        ),
        TableSpec(
            args.results_root / "uss_main_grid" / "summary.csv",
            "uss_main_summary.csv",
            30,
        ),
        TableSpec(
            args.results_root / "uss_main_grid" / "trajectory_summary.csv",
            "uss_main_trajectory.csv",
            61,
        ),
        TableSpec(
            args.results_root / "uss_supplement_grid" / "summary.csv",
            "uss_supplement_summary.csv",
            66,
        ),
        TableSpec(
            args.results_root / "lambda_sensitivity_summary.csv",
            "lambda_sensitivity.csv",
            28,
        ),
    )

    if args.paper_only:
        specs = tuple(spec for spec in specs if spec.destination != "lambda_sensitivity.csv")

    prepared: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    for spec in specs:
        fields, rows = read_table(spec.source)
        validate_summary(spec.destination, fields, rows, spec.expected_rows)
        prepared[spec.destination] = (fields, rows)

    corruption_fields, corruption_rows = prepared["large_k_corruption.csv"]
    eight_arm_rows = [
        row
        for row in corruption_rows
        if int(numeric(row, "K")) == 8 and int(numeric(row, "T")) == 20000
    ]
    eight_arm_rows.sort(
        key=lambda row: (
            numeric(row, "corruption_rate"),
            row["algorithm"],
        )
    )
    validate_summary(
        "main_figure_corruption.csv",
        corruption_fields,
        eight_arm_rows,
        33,
    )
    prepared["main_figure_corruption.csv"] = (
        corruption_fields,
        eight_arm_rows,
    )

    if not args.paper_only:
        quadratic_source = (
            args.results_root
            / "large_k_benchmark_v1_quadratic_archive"
            / "corruption_summary.csv"
        )
        quadratic_fields, quadratic_rows = read_table(quadratic_source)
        validate_summary(
            "quadratic stress full summary",
            quadratic_fields,
            quadratic_rows,
            99,
        )
        quadratic_slice = [
            row
            for row in quadratic_rows
            if math.isclose(numeric(row, "corruption_rate"), 0.0, abs_tol=1e-12)
            or math.isclose(numeric(row, "corruption_rate"), 0.04, abs_tol=1e-12)
        ]
        quadratic_slice.sort(
            key=lambda row: (
                numeric(row, "corruption_rate"),
                numeric(row, "K"),
                row["algorithm"],
            )
        )
        validate_summary(
            "quadratic_vertex_stress.csv",
            quadratic_fields,
            quadratic_slice,
            18,
        )
        prepared["quadratic_vertex_stress.csv"] = (
            quadratic_fields,
            quadratic_slice,
        )

    print("Prepared MATLAB paper inputs:")
    for destination in sorted(prepared):
        fields, rows = prepared[destination]
        digest = write_table(args.inputs_dir / destination, fields, rows)
        print(f"  {destination}: {len(rows)} rows, sha256={digest}")


if __name__ == "__main__":
    main()
