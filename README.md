# Corruption-Robust Bandits with One Knapsack Under Prefix Feasibility

Research materials for the AAAI-27 paper by Ziwei Li, Haoran Zhang, and Lin Yang,
School of Intelligence Science and Technology, Nanjing University.

This repository contains the paper and extended version in `paper/`, the
Vertex-BARBAR simulations, recorded seed-level results, and code for the four
figures used in the paper. All experiments use synthetic rewards; no external
dataset or pretrained model is needed.

- [Paper](paper/paper.pdf)
- [Extended version with complete appendices](paper/extended.pdf)
- [Repository](https://github.com/guodongsanjianke/vertex-barbar)

## Contents

| Directory | Contents |
| --- | --- |
| `paper/` | Paper and extended version generated from the authors' manuscript source. |
| `scripts/` | Simulation drivers, validators, and the JSON configurations used by those drivers. |
| `recorded_runs/` | Full-run raw records, summaries, and validation metadata retained for the paper-facing experiments and calibration. |
| `matlab/inputs/` | The scalar tables consumed by the figure scripts. |
| `matlab/` | Editable MATLAB figure source and shared plotting style. |
| `matlab/figures/` | Current paper figure PDFs and their input-table mapping. |
| `results/` | Compact validation/summary records, including separately labeled additional diagnostics. |

The JSON files beside the Python scripts are the canonical editable experiment
configurations. The retained `recorded_runs/` data describe the completed runs;
editing a configuration does not change those existing measurements.

## Environment

- Python 3.12 or newer; install the pinned environment in `requirements.txt`.
- MATLAB R2023b or newer for publication figures.
- CPU execution; no GPU is required.

From this repository root, using an activated Python environment:

```text
python -m pip install -r requirements.txt
```

The current simulation and validation scripts use NumPy and pandas. The
requirements file also retains the original experiment environment's Pillow
and reportlab pins.

## Recreate the current figures without rerunning simulations

The recorded full runs are sufficient to rebuild the eight current figure
input tables. Run from the repository root:

```text
python scripts/prepare_paper_inputs.py --paper-only --results-root recorded_runs
matlab -batch "cd('matlab'); make_paper_figures"
```

The first command checks full-run table sizes, 30-seed cell counts, coefficient
lineage, available prefix-feasibility fields, and confidence-interval columns
before updating `matlab/inputs/`. The `K=8, T=20000` coverage input is derived
from the large-K corruption summary rather than maintained independently.

`make_paper_figures` generates exactly:

- `mechanism_overview`: Figure 1, a deterministic construction;
- `large_k_corruption`: Figure 2, the four-panel main experiment figure;
- `supp_fixed_budget`: Supplementary Figure S1;
- `supp_attack_coverage`: Supplementary Figure S2.

Use `make_paper_figures`, not a bare call to `make_bandit_benchmark_figures`:
the latter defaults to a larger historical plotting suite whose exploratory
inputs are not part of this repository.

## Rerun the paper-facing simulations

Full runs are computationally substantial. The following commands use at most
12 workers; lower `--workers` to suit the machine. From the repository root:

```text
python scripts/run_large_k_benchmark.py --suite corruption --workers 12
python scripts/run_large_k_benchmark.py --suite fixed_budget --workers 12
python scripts/validate_large_k_benchmark.py
python scripts/run_main_figure_benchmark.py --workers 12
python scripts/validate_main_figure_benchmark.py
python scripts/run_uss_main_grid.py --workers 12
python scripts/run_uss_supplement_grid.py --workers 12
python scripts/prepare_paper_inputs.py --paper-only
matlab -batch "cd('matlab'); make_paper_figures"
```

Fresh results go to `scripts/results/`, leaving `recorded_runs/` unchanged.
The drivers' `--quick` option is an engineering smoke test, not a reproduction
of the reported results. Quick outputs are not accepted by the input-table
preparer.

The protocols specify the instances, horizons, attack rules, random seeds,
bootstrap seeds, and output grids. Each reported cell contains 30 seeds.
The plotted statistic is mean cumulative clean pseudo-regret; ribbons are
pointwise 95% percentile-bootstrap intervals, not simultaneous confidence
bands.

## Recorded results and figure traceability

| Record group | Current use |
| --- | --- |
| `recorded_runs/main_figure_benchmark/` | Main fixed-budget, proportional-attack, and arm-count comparisons, including trajectories. |
| `recorded_runs/large_k_benchmark/` | Coverage and fixed-budget grids for the main and supplementary figures. |
| `recorded_runs/uss_main_grid/` | USS comparator for the main figure. |
| `recorded_runs/uss_supplement_grid/` | USS comparator for Supplementary Figures S1 and S2. |
| `recorded_runs/predictability_benchmark/` | Three-arm calibration, candidate scores, selected coefficient, and disjoint held-out test records. |

The main and supplementary figure grids contain 384 endpoint cells, each with
30 seed-level records. `matlab/figures/figure_manifest.csv` maps each figure to
its input tables. The additional calibration/held-out records are separate
from these 384 cells.

The coefficient `c_lambda=0.5` was selected once on the calibration family and
then fixed for the reported settings. Its selection record is
`recorded_runs/predictability_benchmark/selection.json`; candidate scores and
raw outcomes are in the same directory. The theoretical regret guarantee uses
the sufficient condition `c_lambda >= 728`; prefix feasibility holds for every
positive coefficient.

To rerun the calibration and held-out benchmark:

```text
python scripts/run_predictability_benchmark.py --workers 12
python scripts/validate_predictability_benchmark.py
```

## Additional diagnostics

The compact records `results/quadratic_stress_*` and
`results/lambda_sensitivity_*`, and the corresponding input tables and scripts,
are retained as additional diagnostics. They are not numbered tables in the
current paper and are not needed to regenerate its four figures. The default
mode of `prepare_paper_inputs.py` also prepares these extra tables; use
`--paper-only` for the current paper or rerun their respective drivers before
using the default all-diagnostics mode.

```text
python scripts/run_large_k_benchmark.py --protocol scripts/quadratic_stress_protocol.json --suite corruption --output scripts/results/large_k_benchmark_v1_quadratic_archive --workers 12
python scripts/run_lambda_sensitivity.py --workers 8
python scripts/validate_lambda_sensitivity.py
python scripts/prepare_paper_inputs.py
```

## Citation and license

Author and title metadata are provided in `CITATION.cff`. Publication metadata
and a DOI will be added when available.

The original Python and MATLAB source code (`scripts/*.py`, `matlab/*.m`)
and experiment configuration files (`scripts/*.json`) are licensed under
the [MIT License](LICENSE).

This software license does not cover the paper PDFs, figure files, or
experimental data and recorded results. Their existing rights are unchanged;
no additional license for those materials is granted here. Third-party
dependencies remain under their respective licenses.
