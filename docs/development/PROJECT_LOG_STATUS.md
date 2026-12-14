# Project log and status

Last reviewed: 14 December 2026

## Purpose

This document provides a concise snapshot of the current state of `debiaspy`.
It records what is available on `main`, the main areas of active and planned
development, important project decisions and known limitations.

This is not a replacement for the
[R-to-Python API mapping](api-mapping.md), which records the intended location
and status of individual functions, or the
[GitHub issue tracker](https://github.com/de-bias/debiaspy/issues), which holds
detailed tasks and acceptance criteria.

## Current package status

- **Development stage:** early development
- **Package version:** `0.0.0`
- **Supported Python versions:** Python 3.11, 3.12 and 3.13
- **Development environment:** `uv` with Python 3.12 as the shared local
  development version and committed dependency resolution in `uv.lock`
- **Dependency security:** Pillow 13.0.0 is locked; GitHub reported zero open
  Dependabot alerts when checked on 15 November 2026
- **Package layout:** `src` layout with a flat set of public modules
- **Public interface:** the bias-measurement functions, inverse-penetration,
  selection-rate, selection-rate II and raking-ratio adjustments, the flow
  validation helpers and the eight validation plots are implemented and
  exported. The LISA map needs the optional `plot` extra (`geopandas`).
  Coefficient regression, the all-method orchestrator and Bayesian adjustment
  remain planned
- **Documentation:** the README, contribution guidance, development workflow,
  testing guide, API mapping and Quarto website structure are in place
- **Tutorials:** the planned tutorial sequence exists as placeholders and will
  be developed as the corresponding public interfaces stabilise
- **Example data:** `debiaspy_example_data()` prepares aligned LAD/MSOA inputs
  from the optional `debiaspydata` package or explicit OD CSV paths

## Implemented functionality

The public measurement interface currently includes:

- `measure_bias()`
- `measure_bias_distribution()`
- `validate_bias_residual_structure()`

These functions are implemented in `src/debiaspy/measure_bias.py`, exported
from `src/debiaspy/__init__.py` and covered by focused pytest tests.

The public adjustment interface also includes `adjust_inverse_penetration()`,
implemented in `src/debiaspy/adjust_inverse_penetration.py`. It supports origin,
destination and geometric-mean weighting, with source-specific coverage
matching when both inputs contain `mpd_source`. It is publicly exported and
covered by calculation, input-validation and fixed R-reference tests.

`adjust_selection_rate()` is implemented in
`src/debiaspy/adjust_selection_rate.py` and publicly exported. It supports
origin, destination and geometric-mean weighting with a normalised area
covariate, both coverage formats and source-specific matching. The selection
parameter can be fixed, calibrated against benchmark flows or derived from
coverage. Results include endpoint weights, missing-weight flags, adjusted
flows and parameter/calibration diagnostics in DataFrame attributes.

`adjust_selection_rate2()` is implemented in
`src/debiaspy/adjust_selection_rate2.py` and publicly exported. It supports
both coverage formats, optional population strata, source-specific matching
and origin, destination or geometric-mean weighting. Population and user
counts are summed by area/source/group before calculating penetration.
The curvature parameter `k` can be fixed, calibrated against benchmark flows
or left at its default of 1. Results include endpoint weights, adjusted flows
and parameter/calibration diagnostics in DataFrame attributes.

`adjust_raking_ratio()` is implemented in
`src/debiaspy/adjust_raking_ratio.py` and publicly exported. It uses iterative
proportional fitting to match origin and/or destination totals supplied
directly or derived from a benchmark. Optional groups are fitted independently.
Results include `weight_ipf`, `flow_adj` and the `ipf_converged` and
`ipf_iterations` attributes. Clipping is applied to weights before adjusted
flows are recalculated, preserving `flow_adj = flow * weight_ipf`.

`debiaspy_example_data()` is implemented in `src/debiaspy/example_data.py` and
publicly exported. It returns aligned OD flows, flow-derived coverage,
population and active-user tables, covariates, centroid distances, an OD audit
and metadata. It supports area selection and optional complete grids, following
the R loader's coverage construction and filtering order.

The repository also contains the package scaffold, developer tooling,
contribution guidance and the initial Quarto documentation website.

`validate_flow_overall()` and `validate_flow_pairs()` are implemented in
`src/debiaspy/validate_flows.py` and publicly exported. Overall validation
provides metrics for adjusted versus benchmark, raw versus benchmark and raw
versus adjusted comparisons. Pair-level validation returns matched flows and
signed differences. Private comparison conventions are shared through
`flow_comparisons.py`.

`validate_flow_distribution()` is implemented and publicly exported. It
compares destination shares within each origin using directional KL and
Jensen–Shannon divergence, with optional benchmark-weighted summaries and
origin/OD-level detail. Private distribution calculations in
`distribution_metrics.py` are reused by measurement and flow validation.

`validate_flow_residuals()` and `validate_flow_residual_structure()` are
implemented and publicly exported. They provide OD residuals, improvement
measures, standard-deviation thresholds, area-level aggregation, correlations,
global Moran's I and optional Local Moran/LISA diagnostics with permutation
p-values and multiple-testing adjustment. Optional Matplotlib figures show
residual distributions, relationships and coordinate maps.

All seven functions in `validate_flow_methods.py` are implemented and publicly
exported. They prepare adjusted tables with original MPD flows, construct
origin/destination totals and apply the overall, residual, distributional and
residual-structure validators across named methods. They reuse the individual
validators and preserve method names and order. Integration tests exercise
complete workflows with the real validators.

The eight functions in `plot_validation.py` are implemented and publicly
exported. They plot overall metrics, residual violins and scatterplots,
residual-severity bands, distributional summaries, residual-structure
diagnostics and a Local Moran map. Figures use a paper Matplotlib style
applied only while each figure is built. Residual violins requested with
`y_transform="pseudo_log"` use Matplotlib's native `asinh` scale. The map
requires the optional `plot` extra.

## Active development

The immediate development programme is organised through GitHub issues. Work
should be claimed and discussed on the relevant issue before implementation so
that contributors do not duplicate effort.

Issue [#19](https://github.com/de-bias/debiaspy/issues/19) establishes this
project-status process and connects it to the agent, contribution and pull
request guidance.

## Planned work

The next planned areas are:

- **Remaining deterministic adjustment method:** coefficient regression
  ([issue #8](https://github.com/de-bias/debiaspy/issues/8))
- **Multi-method adjustment:** an orchestrator after the individual adjustment
  methods are stable ([issue #10](https://github.com/de-bias/debiaspy/issues/10))
- **Bayesian adjustment:** agreement on the Python backend and parity strategy
  before implementation ([issue #16](https://github.com/de-bias/debiaspy/issues/16))
- **Tutorials:** development of the Quarto tutorials after their corresponding
  public functions and outputs are stable

See the [API mapping](api-mapping.md) for the intended implementation order and
the complete function-level plan.

## Important project decisions

- `debiaspy` is a self-contained Python package. `debiasR` is used internally as
  a methodological and behavioural reference, but users should not need to
  know R or `debiasR` to use the Python package.
- Public tabular interfaces use pandas DataFrames and follow normal Python,
  NumPy, pandas and Matplotlib conventions.
- Public functions remain in a flat module layout while the package is at this
  stage of development.
- Public functions are exported from `src/debiaspy/__init__.py` only when they
  are implemented, documented and tested.
- Empirical example datasets belong in `debiaspydata`; small deterministic test
  fixtures belong in this repository under `tests/`.
- Every change to `main` is made through a branch and pull request. Direct
  pushes to `main` are not part of the project workflow.
- Contributors use `uv` for the shared local development environment. Python
  3.12 is the standard development version, while the package continues to
  support Python 3.11, 3.12 and 3.13.
- Dependencies are added only when implemented functionality requires them.
  Broad compatibility requirements belong in `pyproject.toml`; `uv.lock`
  records the exact shared resolution and is committed.
- New or changed functions and their meaningful tests are submitted together
  in the same pull request. `tests/README.md` is the shared testing guide;
  empty, `pass`-only and unjustifiably skipped placeholder tests are not used.
- Human contributors remain responsible for reviewing agent-assisted code,
  tests and documentation.
- Carmen maintains this log after implementation PRs are merged, recording
  merge dates, PR numbers and summaries in merge order through separate
  documentation PRs. Contributors describe status changes in their PR bodies.

## Known limitations

- The package is not yet a stable release.
- Coefficient regression, the all-method adjustment orchestrator and Bayesian
  adjustment remain placeholders on `main`.
- Raking results can have `ipf_converged=False` when fitting reaches its
  iteration limit or clipping changes a finite weight. Inspect the returned
  margins before interpreting them as matching targets. Positive targets with
  all-zero observed-flow support raise an error. Individual zero-flow cells
  remain zero, with weight 1 under default clipping.
- Selection-rate calibration omits missing adjusted values from loss sums,
  matching R. An all-missing OD-level loss is therefore zero, not evidence of
  a good fit. Benchmarks used for calibration are not independent validation
  data.
- Selection rate II can reduce observed flows. Zero penetration produces a
  missing weight and adjusted flow, while full penetration gives weight 1,
  matching R. Calibration matches OD keys without source or group keys and
  selects one parameter for the entire call.
- Overall validation defaults to strictly positive, finite matched flows;
  `drop_zeros=False` includes zero and negative values. With `na_rm=False`,
  metrics retain R's different missing-value rules. Both validators match only
  on origin/destination: unmatched pairs are excluded and duplicate keys can
  expand rows; provider labels are not join keys.
- The multi-method overall wrapper has different defaults from the individual
  overall validator: all comparisons, `drop_zeros=False` and
  `return_joined=False`. Pass explicit options when consistent settings are
  needed across individual and multi-method calls.
- Distribution validation uses union OD support, fills missing flows with zero
  and smooths shares. Zero reference totals are excluded from origin summaries.
  An empty adjusted table can therefore produce smoothed comparison shares;
  inspect the returned zero-total flags when interpreting results.
- The example loader derives coverage from selected travel-to-work outflows,
  rather than independent population-coverage counts, and excludes origins
  without positive MPD and Census totals before grid completion, as in R.
- Validation violins use Matplotlib's `asinh` scale when
  `y_transform="pseudo_log"`. That is the agreed difference from R's
  `scales::transform_pseudo_log()` (`arcsinh(x / 2)` versus `arcsinh(x)`).
  The LISA map is unavailable until the `plot` extra is installed.
- The Bayesian backend and model-parity strategy have not yet been agreed.
- The Quarto tutorials are placeholders and do not yet provide a complete
  user-learning pathway.
- The current empirical scope and cross-language parity will need broader
  evaluation as adjustment and validation functions are implemented.

## Recent milestones

- **14 December 2026, 12:28 UTC — raking-ratio adjustment:** merged Antonio
  Desiderio's implementation through
  [PR #25](https://github.com/de-bias/debiaspy/pull/25), completing
  [issue #7](https://github.com/de-bias/debiaspy/issues/7). Carmen reviewed
  origin and destination targets, combined margins, benchmark-derived targets,
  independent groups, convergence, clipping and zero-flow handling. Retained
  the implemented calculations and clarified the function documentation,
  README and API mapping: clipped weights determine adjusted flows, clipping
  that changes a finite weight marks non-convergence, unsupported positive
  targets raise an error and individual zero-flow cells retain weight 1 under
  default clipping. All 681 package tests, Ruff linting, formatting and
  documentation rendering passed after integration with current `main`.
  The README example ran successfully. Review and integration used AI
  assistance under Carmen's direction. No dependencies changed.

- **13 December 2026, 18:43 UTC — selection-rate II adjustment:** merged Ciro
  Beneduce's implementation through
  [PR #36](https://github.com/de-bias/debiaspy/pull/36), completing
  [issue #6](https://github.com/de-bias/debiaspy/issues/6). Carmen reviewed
  endpoint weighting, coverage formats, population groups, aggregation of
  repeated coverage records, fixed parameters, calibration, clipping, missing
  values and source-specific matching. All 28 tested scenarios, comprising
  42 output tables, agreed with the current R implementation. Retained the
  documented Python interface choices and R-compatible behaviour. All 667
  package tests passed, including 90 selection-rate II tests with fresh R
  comparisons, alongside Ruff linting, formatting and documentation rendering.
  The README example ran successfully. Integration preserved both selection-rate
  methods and the validation documentation; shared helpers and dependencies
  were unchanged. Review and integration used AI assistance under Carmen's
  direction.

- **13 December 2026, 18:36 UTC — selection-rate adjustment:** merged Ciro
  Beneduce's implementation through
  [PR #35](https://github.com/de-bias/debiaspy/pull/35), completing
  [issue #5](https://github.com/de-bias/debiaspy/issues/5). Carmen reviewed
  endpoint weighting, coverage formats, covariate normalisation, fixed
  parameters, calibration, fallback behaviour, clipping, missing values,
  duplicates and source-specific matching. All 36 tested scenarios, comprising
  54 output tables, agreed with the current R implementation. Retained the
  documented Python interface choices and R-compatible behaviour. All 577
  package tests passed, including 99 selection-rate tests with fresh R
  comparisons, alongside Ruff linting, formatting and documentation rendering.
  The README example ran successfully. Review and integration used AI
  assistance under Carmen's direction. No dependencies changed. Selection
  rate II in PR #36 remains for review.

- **13 December 2026, 18:28 UTC — multi-method flow validation:** merged
  Massimiliano Luca's implementation through
  [PR #26](https://github.com/de-bias/debiaspy/pull/26), implementing the seven
  helpers in [issue #14](https://github.com/de-bias/debiaspy/issues/14). Carmen
  reviewed method naming and order, flow preparation, origin/destination
  margins, all validation routes and method selection. Nine end-to-end
  scenarios, comprising 47 output tables, agreed with the current R
  implementation. Added 20 integration tests using the real validators,
  covering complete workflows, custom columns, missing values, zero flows,
  margins, seeded spatial diagnostics and method-specific errors. All 478
  package tests, Ruff linting, formatting and documentation rendering passed
  after integration with current `main`. Updated the README, API mapping and
  outdated dependency notes, and checked that the README example runs.
  Review and integration used AI assistance under Carmen's direction. No
  dependencies changed.

- **13 December 2026, 18:12 UTC — residual and spatial flow validation:**
  merged Massimiliano Luca's implementation through
  [PR #33](https://github.com/de-bias/debiaspy/pull/33), completing
  [issue #13](https://github.com/de-bias/debiaspy/issues/13). Carmen reviewed
  residual calculations, improvement measures, aggregation, correlations,
  neighbour weights, areas without neighbours, global and local Moran
  statistics, permutation p-values and cluster classifications against R.
  All 22 tested scenarios, comprising 135 output tables, agreed with the
  current R implementation. The documented behaviour was retained. All 387
  package tests passed, including 98 residual tests, alongside Ruff linting,
  formatting and documentation rendering. The four optional plots were
  inspected and rendered correctly. Review and integration used AI assistance
  under Carmen's direction. No dependencies changed. Multi-method PR #26
  remains for review.

- **13 December 2026, 17:53 UTC — flow-distribution validation:** merged
  Massimiliano Luca's implementation through
  [PR #32](https://github.com/de-bias/debiaspy/pull/32), completing
  [issue #12](https://github.com/de-bias/debiaspy/issues/12). Carmen reviewed
  examples against R covering shares, absent pairs, zero totals, comparison
  options, weighted summaries and invalid numerical inputs. Accepted the
  documented improvement allowing an empty adjusted table without the optional
  raw-flow column when benchmark support exists. All 289 package tests, Ruff
  linting, formatting and documentation rendering passed after integration
  with `main`. Tests include 22 stored R-reference scenarios and checks that
  measurement reuses the shared distribution calculations correctly. Review
  and integration used AI assistance under Carmen's direction. No dependencies
  changed. Residual/spatial PR #33 and multi-method PR #26 remain for review.

- **13 December 2026, 16:18 UTC — overall and pair-level flow validation:**
  merged Massimiliano Luca's implementation through
  [PR #31](https://github.com/de-bias/debiaspy/pull/31), completing
  [issue #11](https://github.com/de-bias/debiaspy/issues/11). Carmen reviewed
  small examples against R covering metrics, residual signs, all comparison
  options, zero/missing values, unmatched pairs, duplicates and provider labels.
  The examples agreed and the documented R-compatible behaviour was accepted.
  All 230 package tests, Ruff linting, formatting and documentation rendering
  passed after integration with current `main`. Validation tests include 22
  stored R-reference scenarios. Review and integration used AI assistance under
  Carmen's direction. No dependencies changed. The next validation review is
  PR #32 (issue #12), followed by the residual/spatial and multi-method work.

- **15 November 2026, 21:39 UTC — example-data loader:** merged
  [PR #34](https://github.com/de-bias/debiaspy/pull/34), completing
  [issue #9](https://github.com/de-bias/debiaspy/issues/9). Carmen led the
  implementation with AI assistance, adapting Nick Sweeney's reference code.
  Added 34 loader test cases and extended the public import check; all 150
  package tests, linting and formatting passed. Eight returned tables matched
  R within numerical tolerance across six LAD/MSOA settings, excluding
  companion-specific distance source labels. Real-data examples included the
  full LAD grid (313 areas and 97,969 pairs). Carmen checked LAD and MSOA
  examples in Jupyter. No dependencies changed. Raking PR #25 remains pending
  team decisions on clipping and zero-flow behaviour.

- **15 November 2026 — Pillow security update:** merged
  [PR #29](https://github.com/de-bias/debiaspy/pull/29) after the inverse
  penetration contribution and its project-status update. Updated the locked
  Pillow version from 12.3.0 to 13.0.0 without changing other dependency
  versions. All 116 tests, Ruff linting and formatting, the documentation render
  and a Matplotlib PNG export/Pillow read check passed on Python 3.12. GitHub
  subsequently reported zero open Dependabot alerts. No package interfaces
  changed.

- **15 November 2026 — inverse penetration:** merged Massimiliano Luca's
  implementation through [PR #27](https://github.com/de-bias/debiaspy/pull/27),
  completing [issue #4](https://github.com/de-bias/debiaspy/issues/4). Carmen
  reviewed the behaviour against R and confirmed that the full test suite,
  linting, formatting and public import checks passed. The contribution includes
  27 stored R-reference output tables across nine scenarios and three weighting
  modes. No dependencies were changed. Raking-ratio PR #25 remains unmerged and
  is next for review.

Earlier milestones:

- Established the initial package structure, development tooling and Quarto
  website.
- Implemented the complete bias-measurement interface and focused tests.
- Created the `debiaspydata` companion package for empirical example data.
- Recorded the agreed R-to-Python public API mapping and implementation order.
- Added repository-level guidance for human contributors working with coding
  agents.
- Established this project log and status process through issue
  [#19](https://github.com/de-bias/debiaspy/issues/19).
- Standardised the contributor development environment with `uv` through issue
  [#21](https://github.com/de-bias/debiaspy/issues/21).
- Established the shared testing workflow through issue
  [#23](https://github.com/de-bias/debiaspy/issues/23).

## How to update this document

Carmen Cabrera maintains this document after implementation PRs are merged.
Contributors and coding agents should review it before work and describe
relevant status changes, checks and remaining work in their PR descriptions.
Leave the log unchanged unless Carmen requests an edit.

After a merge, Carmen updates the current snapshot and adds a dated milestone
with the merged PR number and a concise summary. Record milestones in merge
order, with the newest first, and distinguish completed work from open PRs.
Update the review date and link to the relevant issue or PR for detail.

Log updates use a separate documentation branch and PR. Implementation PRs
should still include necessary README, API mapping and other documentation
changes. Small changes that do not affect recorded status do not require a new
milestone.
