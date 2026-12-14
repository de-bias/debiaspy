# R-to-Python API mapping

This document records where the public functions in `debiasR` should be
implemented in `debiaspy`. Contributors should check this mapping before
starting a function so that related code is placed in the same module and two
people do not implement the same behaviour independently.

The mapping describes the intended public API. Private implementation helpers
do not need to be translated one by one from R. Add a private Python helper only
when it makes the implementation clearer, avoids duplication or supports more
than one public function.

## General rules

- Keep the public R function name when it is already a clear Python name.
- Use a leading underscore for private Python helpers.
- Define public functions in the mapped module and export them from
  `src/debiaspy/__init__.py` only when they are ready for users.
- Preserve the documented meaning, defaults, output names, errors and warnings
  from `debiasR` where they make sense in Python.
- Use pandas DataFrames for tabular inputs and outputs.
- Record and explain any deliberate difference from `debiasR` in the pull
  request.
- Do not carry R-only compatibility aliases or package-checking files into the
  Python API without a clear Python use case.

## Public function mapping

| `debiasR` source | `debiaspy` module | Public Python function | Implementation status |
|---|---|---|---|
| `R/measure_bias.R` | `measure_bias.py` | `measure_bias()` | Implemented |
| `R/measure_bias.R` | `measure_bias.py` | `measure_bias_distribution()` | Implemented |
| `R/measure_bias.R` | `measure_bias.py` | `validate_bias_residual_structure()` | Implemented |
| `R/adjust_inverse_penetration.R` | `adjust_inverse_penetration.py` | `adjust_inverse_penetration()` | Implemented |
| `R/adjust_selection_rate.R` | `adjust_selection_rate.py` | `adjust_selection_rate()` | Implemented |
| `R/adjust_selection_rate2.R` | `adjust_selection_rate2.py` | `adjust_selection_rate2()` | Implemented |
| `R/adjust_raking_ratio.R` | `adjust_raking_ratio.py` | `adjust_raking_ratio()` | Implemented |
| `R/adjust_coefficient.R` | `adjust_coefficient.py` | `adjust_coefficient()` | Planned |
| `R/adjust_multilevel_bayes.R` | `adjust_multilevel_bayes.py` | `adjust_multilevel_bayes()` | Design required |
| `R/adjust_all_methods.R` | `adjust_all_methods.py` | `adjust_all_methods()` | Planned after individual methods |
| `R/example-data.R` | `example_data.py` | `debiaspy_example_data()` | Implemented |
| `R/validate_flows.R` | `validate_flows.py` | `validate_flow_overall()` | Implemented |
| `R/validate_flows.R` | `validate_flows.py` | `validate_flow_pairs()` | Implemented |
| `R/validate_flows.R` | `validate_flows.py` | `validate_flow_distribution()` | Implemented |
| `R/validate_flows.R` | `validate_flows.py` | `validate_flow_residuals()` | Implemented |
| `R/validate_flows.R` | `validate_flows.py` | `validate_flow_residual_structure()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_prepare_output()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_prepare_outputs()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_overall_methods()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_residual_methods()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_distribution_methods()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_residual_structure_methods()` | Implemented |
| `R/validate_flow_methods.R` | `validate_flow_methods.py` | `validate_flow_margins()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_metrics()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_residuals()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_scatter()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_residual_bands()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_distribution()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_distribution_pairwise()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_structure()` | Implemented |
| `R/plot_validation.R` | `plot_validation.py` | `validate_flow_plot_lisa_map()` | Implemented |

`debiasR_example_data()` is renamed `debiaspy_example_data()` because the R
package name should not appear in the Python API.

## Inverse-penetration parity notes

The inverse-penetration implementation preserves R's three weighting modes,
source-aware joins, selected-column deduplication, ambiguous-coverage row
expansion, missing-key matching, and non-finite arithmetic. Unambiguous
`weight_by` prefixes are accepted and `None` corresponds to R's `NULL` default.
Tests compare 27 output tables and warning counts generated from the unchanged
R source, covering nine input scenarios under all three weighting modes.

Python returns a pandas DataFrame with a fresh positional index. Numeric missing
values use NaN; Python warning and exception classes replace R conditions.
DataFrames must have unique column names and real numeric flow/coverage values.
Complex values are rejected explicitly rather than cast to real numbers.
Conflicting generated column names fail with explicit Python errors. No
positivity, finite-value, or unique-area restrictions are added.

## Overall and pair-level validation parity

`validate_flow_overall()` returns a dictionary of scalar metrics for one
comparison, or `method` plus a `summary` DataFrame for multiple comparisons,
with optional `data` and `by_source` tables. `validate_flow_pairs()` returns a
DataFrame. Metric names, comparison metadata and residual directions follow
the R implementation. No legacy function aliases are exported.

Both functions use an inner join on OD keys, including missing-key matches and
duplicate expansion. Benchmark source labels are ignored. Overall filtering is
comparison-specific; `drop_zeros=True` retains strictly positive x/y values.
Per-source tables exclude missing source IDs and follow source-level then
comparison order. With `na_rm=False`, individual metrics preserve R's different
missing-value rules. MAPE excludes zero denominators and is not multiplied by
100. OLS is undefined for constant or singleton series; the default R QR rank
tolerance is retained for predictors nearly collinear with the intercept.

The test fixture contains results from 22 R scenarios. Numeric comparisons use
relative/absolute tolerance `1e-12`, except for slope and R-squared in a large
offset regression scenario (absolute tolerance `5e-8`, reflecting floating-point
differences between R QR and centered NumPy calculations). Column/row order,
missingness and warning counts are also verified.

Python-specific validation requires DataFrames with unique column names,
distinct real-valued flow columns separate from identifiers, boolean controls,
and a non-empty sequence of valid comparison IDs. `method_name=None` represents
the missing R method label. Pandas uses positional indices and NaN for numeric
missing values. Error and warning classes are Python equivalents of R
conditions; exact R message formatting is not reproduced.

## Raking-ratio behaviour

`adjust_raking_ratio()` uses iterative proportional fitting to match selected
origin and/or destination totals, with independent fits when `group_cols` is
supplied. Explicit target tables override the corresponding benchmark-derived
margins. Inputs are not modified.

Weights are clipped only after fitting, then adjusted flows are recomputed as
`flow_adj = flow * weight_ipf`. Changing any finite weight through clipping
sets `ipf_converged=False`, since the returned margins may no longer match
their targets. Reaching the iteration limit without meeting the stopping
criterion also returns `ipf_converged=False`. The overall flag combines all
strata, and `ipf_iterations` is the maximum iteration count across strata.
Users should inspect both this flag and the returned margins.

Observed zeros remain zero. A positive origin or destination target with
all-zero observed-flow support raises an informative error. An individual
zero-flow cell in an otherwise supported fit has weight 1 before clipping
and adjusted flow zero. Existing tests cover clipping, non-convergence,
unsupported positive targets and individual zero-flow cells.

## Multi-method validation

All seven functions in `validate_flow_methods.py` are implemented and publicly
exported. Preparation joins original MPD flows to adjusted outputs on OD keys,
preserving an existing `flow` as `adjusted_input_flow`. Margin preparation
independently sums each method and the benchmark by origin or destination.
Missing values are omitted from sums; all-missing groups sum to zero.

The four `_methods()` functions call the corresponding real single-output
validators without duplicating their calculations. Methods are supplied as an
ordered mapping with non-empty string keys; results preserve method names and
order. Empty mappings return empty dictionaries. Residual-structure validation
also accepts an ordered method selection. Repeated selections are rejected
because Python dictionary keys must be unique. Invalid inputs identify the
method and retain the original exception as their cause. Column collisions
receive explicit errors rather than silent suffixes.

Defaults follow the R multi-method functions. In particular, overall validation
uses all comparisons, keeps zero flows and omits joined data by default, unlike
the single-output validator's defaults. Other options pass through unchanged.
Tests cover recorded R call defaults, explicit preparation/margin calculations
and end-to-end execution with the real validators, including custom columns,
missing values, zero flows, margins and seeded spatial diagnostics. No new
dependencies are needed.

## Residual and spatial-structure parity

`validate_flow_residuals()` reuses the public pair validator. Its residuals,
percentages, improvement flags, sample-SD scores, strict threshold flags,
summary fields and stable worst-pair ordering follow R. Missing improvement
values become `unchanged` and missing direction comparisons become False;
missing SD flags remain nullable booleans. Positive fractional `top_n` values
are truncated as in R.

`validate_flow_residual_structure()` supports all three comparisons, both
spatial roles, mean/sum aggregation, covariates, geometry joins, global Moran,
and opt-in Local Moran/LISA. It reuses the existing Pearson, neighbour-link
and global Moran helpers. The area aliases `mean_residual`, `sum_residual` and
`mean_abs_residual` reflect the aggregated scalar `selected_residual`: this
preserves R's sequential summarise evaluation, rather than recomputing those
aliases from OD rows. Missing links, islands, constant series, duplicate and
self-links, missing keys, and zero/missing flows are retained consistently.

Local Moran uses raw weighted lag sums and population variance. Conditional
permutations fix the focal value; two-sided pseudo p-values include a plus-one
correction and finite-p-value adjustment. All eight R adjustment names are
supported. A private NumPy MT19937 adapter reproduces R's default seed
expansion and rejection sampling, including the single-positive-value
`sample()` behaviour and its replacement warning. Fixed results cover 22 R
scenarios, including seeded p-values and LISA clusters, with tolerance `1e-12`.
Additional fixed examples cover all p-value adjustments and four RNG seeds.
The reference configuration is R 4.5 with default Mersenne-Twister/Rejection;
other R RNG configurations are not claimed to match.

Python returns pandas tables and Matplotlib figures. Missing method/covariate
labels use None, and missing logical flags use pandas nullable booleans.
Validation requires DataFrames with unique columns, real numeric quantities,
distinct endpoint/weight columns and boolean controls. Seeds must fit a signed
32-bit integer after truncation; invalid seeds are rejected before simulation.
Without a seed, a private generator uses fresh entropy rather than consuming
R or NumPy global RNG state. Plot names and plotted quantities are preserved;
Matplotlib styling replaces ggplot styling. Exact R condition formatting is
not reproduced. No new dependencies are needed.

## Flow-distribution validation parity

`validate_flow_distribution()` returns a summary DataFrame and optional
`origin_level` and `od_level` DataFrames. Comparisons preserve the existing
IDs and ordering; KL is `KL(y || x)` and JSD uses natural logarithms. Shares,
KL contributions, JSD contributions and epsilon validation are centralized in
`distribution_metrics.py` and reused by `measure_bias_distribution()`.

The full OD join uses benchmark row order followed by unmatched adjusted rows,
including missing-key matches and duplicate expansion. Sources are ignored;
missing flows become zero before smoothing. Origin output is sorted by origin
within each comparison. Zero-reference origins have missing KL/JSD but retain
OD contributions. Weighted means always use positive finite benchmark totals
and finite metric values, even for `raw_vs_adjusted`. Negative flows are not
clipped or silently rejected: nonpositive/non-finite smoothed totals fail,
while negative log arguments warn and yield NaN, following R arithmetic.

Fixed results from 22 executed R scenarios verify numerical agreement at
relative/absolute tolerance `1e-12`, table names/order, missingness, errors and
warning presence. The existing measurement tests and a cross-API calculation
example verify that centralizing the calculations preserves measurement
behaviour. Python uses explicit DataFrame, real-valued column and boolean
validation, Python errors/warnings, and `None` for an absent method label.
Unambiguous weighting prefixes are accepted; `weight_by=None` selects `"none"`.

A deliberate edge-case difference: an empty adjusted DataFrame without the
optional raw column is accepted if benchmark support exists. R fails while
assigning a scalar to that empty frame; Python consistently fills absent raw
flows with zero, as for nonempty input. An empty union still raises ValueError.
Exact R condition text and aggregated warning counts are not replicated.

## Example-data loader notes

`debiaspy_example_data()` follows R's area ranking, positive-flow
normalisation, OD-derived coverage and optional grid-completion order. Coverage
is computed before completing the grid and is not loaded from the companion's
population-coverage datasets. Optional covariates fall back to flow-derived
teaching variables; missing centroid support returns an empty distance table.

The Python companion's named CSV assets replace R object/file discovery and
local environment-variable search paths. Explicit OD CSV paths are supported.
The current companion supplies centroids rather than precomputed distance
assets. Metadata source labels identify the Python companion. Boolean controls
and whole-number area counts are validated explicitly; Python does not coerce
fractional area counts or accept abbreviated geography names.

The implementation adapts Nick Sweeney's reference contribution and adds the
optional-data fallbacks and positive-coverage filtering needed for R behaviour.
No Bayesian implementation or other draft contribution is included.

On 15 November 2026, eight returned tables (MPD, benchmark, coverage, active
users, population, OD audit, covariates and distance) were compared directly
against the local R source using the same companion OD files. All matched
within numerical tolerance for five-area LAD and MSOA selections under three
settings: observed support, complete grids and complete grids without self
flows. Distance source labels were excluded because they identify different
R and Python companion packages. These were manual integration checks; the
automated tests use small local tables and do not require R or the companion.

## Selection-rate verification

Tests compare 54 output tables across 36 input scenarios with unchanged
`debiasR` commit `6fa2709ae42de6dc525a4a46182fdfb448b14a3f`. Inputs and generated
outputs are stored in `tests/fixtures/selection_rate_inputs.json` and
`tests/fixtures/selection_rate_r.json`; the output also records the R runtime.
Checks cover values (rtol=atol=1e-12), output structure, selected parameters,
calibration losses, warning counts and input preservation.

Ordinary pytest uses the stored outputs and requires no R installation. To run
the same comparisons with fresh R output, or regenerate the stored reference:

```bash
DEBIASR_ROOT=../debiasR uv run pytest tests/test_adjust_selection_rate.py
Rscript scripts/generate_selection_reference.R ../debiasR selection_rate
```

These commands require R, dplyr and jsonlite, and a clean R checkout at the
reference commit. Adjust the checkout path as needed.

Python returns an empty DataFrame with the expected columns for empty flow
inputs. Explicit parameters must be finite numeric scalars, excluding booleans;
clipping bounds must be ordered and non-negative. Inputs require unique column
names and real-valued arithmetic; existing endpoint-weight columns are rejected.
Explicit `r_global` and `r_grid` values must be non-negative; zero remains
accepted. The deprecated R-only `income_col` alias is omitted; use
`covariate_col`.

## Selection Rate II verification

Tests compare 42 output tables across 28 input scenarios with unchanged
`debiasR` commit `6fa2709ae42de6dc525a4a46182fdfb448b14a3f`. Inputs and generated
outputs are stored in `tests/fixtures/selection_rate2_inputs.json` and
`tests/fixtures/selection_rate2_r.json`; the output also records the R runtime.
Checks cover values (rtol=atol=1e-12), output structure, selected parameters,
calibration losses, warning counts and input preservation.

Ordinary pytest uses the stored outputs and requires no R installation. To run
the same comparisons with fresh R output, or regenerate the stored reference:

```bash
DEBIASR_ROOT=../debiasR uv run pytest tests/test_adjust_selection_rate2.py
Rscript scripts/generate_selection_reference.R ../debiasR selection_rate2
```

These commands require R, dplyr and jsonlite, and a clean R checkout at the
reference commit. Adjust the checkout path as needed.

Python returns an empty DataFrame with the expected columns for empty flow
inputs. Explicit parameters must be finite numeric scalars, excluding booleans;
clipping bounds must be ordered and non-negative. Inputs require unique column
names and real-valued arithmetic; existing endpoint-weight columns are rejected.
Group columns must be non-key stratum names and cannot use internal `P`/`U`
or generated output names. Invalid or non-positive `k_grid` candidates are
skipped as in R; an exhausted grid raises an informative error.

## Functions that will not be carried into the Python API

`validate_flow_benchmark()` and `validate_flow_all()` are compatibility aliases
for older `debiasR` names. `debiaspy` has no earlier API to support, so users
should call `validate_flow_overall()` and `validate_flow_pairs()` directly.

## Internal support modules

### `distribution_metrics.py`

This module may contain shared private calculations used by distributional
measurement and validation, including:

- `_validate_distribution_epsilon()`
- `_distribution_shares()`
- `_distribution_jsd_contributions()`
- `_normalise_distribution_comparisons()`

### `flow_comparisons.py`

This module may contain shared private definitions for comparing adjusted, raw
and benchmark flows, including:

- `_normalise_flow_comparisons()`
- `_flow_comparison_spec()`
- `_flow_comparison_label()`
- `_flow_comparison_residual()`
- `_flow_comparison_x()`
- `_flow_comparison_y()`

These private names describe intended responsibilities, not a requirement to
translate every R helper literally. Contributors should reuse an existing
helper rather than create competing implementations.

## R files without a direct Python module requirement

- `R/debiasR-package.R` maps to package metadata in `pyproject.toml` and public
  exports in `src/debiaspy/__init__.py`.
- `R/globals.R` supports R package checks and has no direct Python equivalent.
  The current `globals.py` placeholder can be removed unless a Python-specific
  use emerges.
- `R/data-simulated.R` documents bundled R datasets. Empirical Python datasets
  belong in `debiaspydata`, while small test fixtures belong in `tests/`. The
  current `data_simulated.py` placeholder can be removed unless simulation
  functions are designed later.

## Implementation order and dependencies

1. Complete the measurement functions in `measure_bias.py`.
2. Implement each deterministic adjustment function independently.
3. Implement `debiaspy_example_data()` for a consistent example-data route.
4. Implement `adjust_all_methods()` after the individual adjustment methods.
5. Implement overall, pair-level, distributional, residual and spatial flow
   validation.
6. Implement the helpers that compare several adjustment methods.
7. Implement validation plotting after the corresponding validation outputs
   are stable.
8. Agree the Python Bayesian backend and model-parity strategy before
   implementing `adjust_multilevel_bayes()`.
9. Develop the tutorials after the relevant public interfaces are stable.

## Requirements for every implementation issue

The contributor should:

- inspect the corresponding function and documentation in `debiasR`
- inspect the corresponding R tests under `debiasR/tests/testthat`
- implement the Python behaviour in the module specified above
- use normal Python, NumPy and pandas conventions rather than translate R syntax
  mechanically
- preserve documented argument meanings, output names, errors and warnings
  where appropriate
- export completed public functions from `src/debiaspy/__init__.py`
- follow the shared [testing guide](../../tests/README.md) and add meaningful
  pytest tests in the same PR for numerical results, required columns, output
  structure, missing values, zero values, errors and warnings as relevant
- include fixed examples that demonstrate agreement with `debiasR` where
  possible
- run `uv run pytest`, `uv run ruff check .` and
  `uv run ruff format --check .`
- update user-facing package documentation when behaviour becomes available
- explain any deliberate difference from `debiasR` in the pull request
- keep the pull request focused on the assigned issue
- disclose AI assistance in the pull request and confirm that the named human
  contributor reviewed the code, tests and documentation

Tutorial writing is outside the initial implementation issues. It will begin
after the relevant functions and outputs are stable.
