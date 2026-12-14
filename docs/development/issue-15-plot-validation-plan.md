# Issue #15: validation-plot design contract

## Decisions recorded on 14 December 2026

Carmen Cabrera and Francisco Rowe answered the gate:

1. Issues 11–14 are merged. This branch starts from updated `main` (`6602d33` at the time the branch was recreated).
2. The Matplotlib paper style is the figure default. There is no switch between that style and the ggplot theme. Styling is applied with `matplotlib.rc_context` while each figure is built, so the caller's global Matplotlib settings are restored and the returned figure can still be edited.
3. `y_transform="pseudo_log"` uses Matplotlib's native `asinh` scale (`linear_width=1`, `arcsinh(x)`). This is an agreed difference from `scales::transform_pseudo_log()` (`arcsinh(x / 2)`). `"identity"` remains the untransformed residual scale.

## Scope and ownership

- **Issue:** [#15 — visualisation: implement validation plotting module](https://github.com/de-bias/debiaspy/issues/15)
- **Human owner for this local work:** Antonio (`RiegelGestr`)
- **Branch:** `antonio/issue-15-plot-validation`, recreated from updated `main`
- **Target:** `src/debiaspy/plot_validation.py`
- **Companion tests:** `tests/test_plot_validation.py` and `tests/test_plot_validation_lisa.py`

One issue, one branch and one future pull request. No direct push to `main`, and no commit, push or pull request is authorised until Antonio asks.

`docs/tutorials/t08-visualising-flows.qmd` stays out of scope. Tutorials start after the public interface is stable.

## Validation outputs this branch builds on

Issues 11–14 are on `main`. The plots read those outputs and reuse `_normalise_flow_comparisons` and `_flow_comparison_spec` from `src/debiaspy/flow_comparisons.py`. `src/debiaspy/plot_validation.py` is the module implemented for this issue. `_make_flow_residual_plots()` stays inside `validate_flows.py`.

The sections below remain the behavioural contract. Where they still say the work is waiting on the gate, the decisions at the top of this file supersede that wait.

The [API mapping](api-mapping.md) still marks `validate_flow_plot_metrics()`, `validate_flow_plot_residuals()`, `validate_flow_plot_scatter()`, `validate_flow_plot_residual_bands()`, `validate_flow_plot_distribution()`, `validate_flow_plot_distribution_pairwise()`, `validate_flow_plot_structure()` and `validate_flow_plot_lisa_map()` as planned. The [project log](PROJECT_LOG_STATUS.md) places visualisation after the validation outputs are stable.

Issues [#11](https://github.com/de-bias/debiaspy/issues/11), [#12](https://github.com/de-bias/debiaspy/issues/12), [#13](https://github.com/de-bias/debiaspy/issues/13) and [#14](https://github.com/de-bias/debiaspy/issues/14) were still open on 8 December 2026. Pull request [#31](https://github.com/de-bias/debiaspy/pull/31) targets `main` and conflicts with it. Pull requests [#32](https://github.com/de-bias/debiaspy/pull/32), [#33](https://github.com/de-bias/debiaspy/pull/33) and [#26](https://github.com/de-bias/debiaspy/pull/26) are drafts by `MassimilianoLuca`. The distribution and residual drafts both start from the overall-validation branch and both edit `validate_flows.py`.

`contribution/issue-15` is an auditable reference. It is based on `contribution/issue-14`, not on `main`, and it already contains the validation implementation. It is not the base of this branch and it is not copied wholesale.

No alternative table layer is introduced here. The plots will read the merged validation outputs and the private comparison helpers in `flow_comparisons.py`. They will not recompute validation and they will not redefine comparison identifiers once those helpers exist.

## Gate before any plotting code

Implementation of `plot_validation.py`, its tests, the GeoPandas extra and the public exports waits until Carmen Cabrera and Francisco Rowe answer these three questions.

1. Does issue 15 start only after issues 11–14 are merged to `main`, or from a base branch they name?
2. Is the paper Matplotlib style proposed below an accepted difference from the ggplot theme in `debiasR`, or must the plots translate `.validation_theme()` (11 pt text, no tick marks, axis colour `#A7ADB7`)?
3. The `pseudo_log` axis is specified below with the `scales::pseudo_log_trans` formula. Matplotlib's `asinh` scale is a different transform and needs an explicit approval if they prefer it.

Until the answer to the first question is that the validation outputs are on `main`, this contract is the deliverable. The raking-ratio branch stays separate from this work.

When the gate is open, continue on one branch cut from that updated `main`, in one pull request. Rebase this document onto that `main` if history has moved. Leave the result uncommitted until Antonio asks for a commit.

## Required public behaviour

Each function returns a `matplotlib.figure.Figure`. The signatures below preserve the `debiasR` arguments in `R/plot_validation.R`. Defaults are the first `match.arg` choice or the explicit R default. The R reference used by the contribution checks is revision `6fa2709ae42de6dc525a4a46182fdfb448b14a3f`.

```python
validate_flow_plot_metrics(
    metrics,
    error_measures=("mae", "rmse", "mape"),
    metric_cols=None,
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_family_col=None,
    method_labels=None,
    palette=None,
    relative_error_breaks=tuple(range(0, 101, 10)),
    sort="none",
    sort_metric=None,
)

validate_flow_plot_residuals(
    residuals,
    residual="signed",
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    palette=None,
    show_points=True,
    show_counts=True,
    point_alpha=0.25,
    point_size=0.6,
    jitter_width=0.12,
    violin_alpha=0.5,
    max_points=5000,
    y_transform="pseudo_log",
    sort="none",
    sort_metric="median_absolute_residual",
)

validate_flow_plot_scatter(
    residuals,
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    facet_ncol=None,
    difference_limits=None,
    difference_quantile=0.95,
    white_band=0.22,
    point_alpha=0.45,
    point_size=1.1,
    point_outline=True,
    point_outline_colour="#6B7280",
    point_stroke=0.12,
    sort="none",
    sort_metric="median_absolute_residual",
)

validate_flow_plot_residual_bands(
    residuals,
    method_col="method",
    method_labels=None,
    comparisons="adjusted_vs_benchmark",
    methods=None,
    band_method="sd",
    sd_reference="selected",
    quantile_reference="selected",
    quantile_probs=(0.5, 0.75, 0.9, 0.95),
    palette=None,
    label_min_share=8,
    orientation="horizontal",
    sort="none",
    sort_metric="severe_share",
)

validate_flow_plot_distribution(
    distribution_results,
    metric="jsd",
    value="mean",
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    sort="none",
)

validate_flow_plot_distribution_pairwise(
    distribution_results,
    metric="jsd",
    value="mean",
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    plot_type="comparison",
    sort="none",
    mirror_jsd=True,
)

validate_flow_plot_structure(
    structure_results,
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    palette=None,
    near_zero_band=0.1,
    show_value_labels=True,
    value_digits=2,
    sort="none",
    sort_metric=None,
)

validate_flow_plot_lisa_map(
    structure_results,
    boundaries,
    boundary_area_col="area",
    area_col="area",
    comparisons="adjusted_vs_benchmark",
    methods=None,
    method_col="method",
    method_labels=None,
    cluster_col="lisa_cluster",
    p_value_col="p_value",
    p_value_threshold=0.05,
    palette=None,
    missing_fill="#F3F4F6",
    boundary_colour=None,
    boundary_linewidth=0,
    outline_boundaries=None,
    outline_colour="white",
    outline_linewidth=0.45,
    sort="none",
    sort_metric="significant_area_share",
)
```

Accepted choices, matching R `match.arg`:

- `sort`: `none`, `ascending`, `descending`
- `residual`: `signed`, `absolute`, `percent`
- `y_transform`: `pseudo_log`, `identity`
- `band_method`: `sd`, `quantile`
- `sd_reference` and `quantile_reference`: `selected`, `adjusted`, `pooled`
- `orientation`: `horizontal`, `vertical`
- `metric`: `jsd`, `kl`
- `value`: `mean`, `weighted_mean`, `median`
- `plot_type`: `comparison`, `heatmap`
- residual `sort_metric`: `median_absolute_residual`, `mean_absolute_residual`, `mean_residual`
- band `sort_metric`: `severe_share`, `mean_band_score`
- map `sort_metric`: `significant_area_share`, `mean_abs_local_moran`, `mean_local_moran`

A value outside those lists raises `ValueError` and names the allowed choices. `metric_cols` is the compatibility alias of `error_measures`. Supplying both raises `ValueError` with the message `Use only one of error_measures or metric_cols`. Accepted measure aliases are `MAE`, `RMSE`, `MAPE`, `Mean absolute error`, `Root mean squared error`, `Mean absolute percentage error`, and the matrix labels that include a line break. `sort_metric=None` uses the first plotted metric.

## Table schemas the plots read

Comparison order for `"all"`, taken from `debiasR` `R/flow_comparisons.R`:

- `adjusted_vs_benchmark`: x is adjusted, y is benchmark, signed residual is `benchmark_flow - adj_flow`, label `Adjusted vs benchmark`
- `raw_vs_benchmark`: x is raw MPD, y is benchmark, signed residual is `benchmark_flow - mpd_flow`, label `Raw MPD vs benchmark`
- `raw_vs_adjusted`: x is raw MPD, y is adjusted, signed residual is `adj_flow - mpd_flow`, label `Raw MPD vs adjusted`

Repeated comparison ids keep the first occurrence. Any other id, other than `"all"`, raises `ValueError`. A `raw_vs_benchmark` row is a single baseline, id `raw_mpd_baseline`, label `Unadjusted raw MPD`, even when several methods supply it.

Before writing tests, check these column names against the merged Python outputs. If a merged function renames a column, the plot contract follows that output and the pull request records the difference from R.

Accepted input shapes, matching the R `.as_validate_*` adapters:

- a pandas table
- one validation result with `summary` (metrics, distribution, structure), `data` (residuals) or `map_data` (LISA)
- a named dictionary of results; the key fills `method` when that column is missing or entirely missing

Columns required after adaptation:

- Metrics: `method`, `comparison` (assumed `adjusted_vs_benchmark` when absent), and the requested metric columns. The default drawing uses `mae`, `rmse` and `mape`.
- Residuals for violins, scatter plots and bands: `method`, `origin`, `destination`, `mpd_flow`, `adj_flow`, `benchmark_flow`.
- Distribution: `method`, `comparison`, and `{jsd|kl}_{mean|weighted_mean|median}`. The pairwise plot also requires `reference_distribution` and `comparison_distribution`. Display labels are `benchmark` = Benchmark, `adjusted_mpd` = Adjusted, `raw_mpd` = Raw MPD.
- Structure: `method`, plus `comparison` or `residual_type` (`mpd` maps to `raw_vs_benchmark`, `adjustment` maps to `raw_vs_adjusted`, otherwise `adjusted_vs_benchmark`), and `pearson_residual_benchmark_flow`, `moran_i`, `pearson_residual_covariate`.
- LISA: `area`, `method`, `lisa_cluster`. A p-value threshold also requires a numeric `p_value`. `local_moran_i` is optional and stays missing when absent. `boundaries` has a geometry column and `boundary_area_col`.

LISA class colours: high-high `#fa8775`, low-low `#0000ff`, high-low `#ffb14e`, low-high `#9d02d7`, not significant `#D1D5DB`, no neighbours `#F3F4F6`, undefined `#6B7280`. The default categorical palette is `#ffd700`, `#ffb14e`, `#fa8775`, `#ea5f94`, `#cd34b5`, `#9d02d7`, `#0000ff`. The relative-error matrix starts at `#fff7bc`.

The map draws every boundary first with `missing_fill`. Classified areas are drawn on top only where a boundary and a result share an area id. When both coordinate reference systems are defined and differ, `outline_boundaries` is reprojected onto the boundary CRS. A missing CRS is left unchanged.

GeoPandas is imported inside `validate_flow_plot_lisa_map` only. The other seven functions stay importable without that extra.

## Errors, empty inputs, non-finite values and duplicates

Contract violations raise `ValueError`. The messages below are the Python form of the R `stop()` text.

- A missing required column: `` `{arg}` must contain: {names} ``.
- `methods` matches no method id and no display label.
- The requested comparison is absent: `` `{arg}` does not contain the requested comparison(s). ``
- `relative_error_breaks` is not a finite, strictly increasing numeric vector of length at least 2 that covers 0 through 100.
- `palette` is empty.
- `error_measures` is empty or not text.
- `facet_ncol` is neither `None` nor a positive whole number.
- `difference_limits` is not a finite pair with the lower limit first.
- `white_band` is not a single finite number in `[0, 1)`.
- `quantile_probs` is not a strictly increasing numeric vector with values in `(0, 1)`.
- `label_min_share` or `near_zero_band` is negative or non-finite. `near_zero_band=None` removes the band.
- `show_value_labels` is not boolean. `value_digits` is not a non-negative whole number.
- Quantile bands have no finite residual.
- LISA is called without `boundaries`, or boundaries or outlines have no geometry. R names an `sf` object; Python asks for a geometry-bearing object, typically a `GeoDataFrame`.
- `boundary_area_col` is missing from the boundaries. `p_value_col` is missing or non-numeric when the threshold is not `None`. The threshold is outside `[0, 1]`.
- Boundaries and results share no area identifiers.

Missing Matplotlib raises `ImportError`, by analogy with the ggplot2 stop in R. Missing GeoPandas raises `ImportError` only when the map is called, and the message names the `plot` extra.

These cases do not raise:

- Non-finite metric values receive no relative-error colour. R sets `na.translate = FALSE`.
- Non-finite residuals are excluded from violins, points and counts. A zero denominator leaves the percentage residual missing.
- A non-finite or non-positive standard deviation for `sd` bands falls back to 1.
- Duplicate origin-destination pairs stay as separate points. The functions do not aggregate them. The raw baseline used for bands is distinct on `origin`, `destination`, `mpd_flow` and `benchmark_flow`.
- Non-finite or `None` `max_points` draws every point. `max_points <= 0` draws no points, while the violin and the count still use every finite row. Above the cap, indexes are kept on an evenly spaced grid, as in `.validation_thin_points`.
- LISA classes `no neighbours` and `undefined` stay in place even when the p-value is above the threshold. `p_value_threshold=None` draws `cluster_col` with no mask.
- An optional diagnostic column that is present but entirely missing, such as the covariate correlation, remains on the structure plot without a numeric label. Absence of that column is an error: R requires it.

Caller inputs are not mutated.

## Style and pseudo_log

The maintainers accepted the paper style and Matplotlib's native `asinh` scale. The notes below record the values and the formula that was not chosen.

`setup_mpl()` does not become a public function and does not call `mpl.rc` on the process. `src/debiaspy/measure_bias.py` builds figures with `plt.subplots()` and no private style, so a global change would affect those diagnostics. Each plotting function uses `matplotlib.rc_context`. A test asserts that `rcParams` after the call equals `rcParams` before the call.

Proposed values, adjusted so they are safe inside a library:

- `font.size = 10`, tick labels and legend `small`, `mathtext.default = regular`
- `font.family = sans-serif` and `font.sans-serif = ["Helvetica", "Arial", "DejaVu Sans"]`, because Helvetica is not available on every system
- tick pad `2.3` stored as a float; axis and tick width `0.75`; major tick size `3`; minor tick size `1.5`
- the snippet's `ColorConverter` call and unused `alpha = 0.6` are omitted; `ColorConverter` is deprecated, and opacity stays on `point_alpha` and `violin_alpha`
- `lines.markersize` and `lines.linewidth` do not replace `point_size`, `point_stroke` or `boundary_linewidth`
- grid colour `#E5E7EB` only on the plots where R turns a grid on

If the maintainers reject the proposal, the implementation translates `.validation_theme()` and does not invent a third appearance.

For `y_transform="pseudo_log"`, numerical parity with `scales::pseudo_log_trans(sigma = 1, base = exp(1))` is the behaviour to implement unless question 3 approves a difference:

```text
forward: arcsinh(x / (2 * sigma)) / log(base)
inverse: 2 * sigma * sinh(y * log(base))
```

Matplotlib's `asinh` scale is not that transform. Tests compare a few transformed values with the formula above. They do not compare pixels.

## GeoPandas

`uv sync` alone does not install an optional extra. When the map is implemented:

```bash
uv add --optional plot "geopandas>=1.1.4"
uv sync --extra plot
uv run pytest
```

`pytest.importorskip("geopandas")` may protect a minimal environment. The pull-request check installs the extra and actually runs `tests/test_plot_validation_lisa.py`. The GeoPandas import stays inside `validate_flow_plot_lisa_map`.

No dependency change belongs in this contract-only change.

## Test matrix to write before the plotting code

After the gate, and against real `validate_flow_*` outputs on the merged `main`, add focused tests. Use a small six-pair origin-destination fixture of the same shape as `debiasR` `tests/testthat/test-plot-validation.R`. Do not compare pixels.

- Signatures, defaults and rejection of unknown options for all eight functions.
- x/y direction and signed residual for the three comparisons.
- One raw baseline; method subsets; `method_labels`; ascending and descending sorts with the baseline held at the edge R uses.
- Metric matrix: measure aliases, exactly one of `error_measures` and `metric_cols`, default bands `0-10` through `91-100`, and custom bands `0-50`, `51-100`.
- Violins: counts of finite rows, `max_points`, and `identity` against `pseudo_log` using the formula above.
- Scatter: `facet_ncol`, limits, `white_band`, outline.
- Bands: `sd` and `quantile`, orientation, labels below `label_min_share`, and the standard-deviation fallback of 1.
- Distribution: `jsd`/`kl` and `mean`/`weighted_mean`/`median`. Pairwise: `mirror_jsd=True` fills the symmetric matrix; `False` and `kl` stay directional.
- Structure: the three diagnostics, `near_zero_band`, and labels at `value_digits`.
- LISA: classes, threshold `0.05`, isolates and `undefined` preserved, unmatched polygons in `missing_fill`, no shared area id, and a reprojected outline.
- The caller's input is unchanged. The errors listed above are raised. `rcParams` is unchanged after every call.

## Work sequence after the gate

1. Keep this contract on the issue branch and rebase it onto the `main` that contains the validation outputs.
2. Add the tests against those outputs and see them fail.
3. Implement metrics, violins, scatter plots and bands, reusing the merged comparison helpers.
4. Implement the two distribution plots and the structure plot.
5. Add the `plot` extra, implement the map, and verify with `uv sync --extra plot`.
6. Export the eight functions from `src/debiaspy/__init__.py` only when they are documented and tested. Update the README and the API mapping. Review `PROJECT_LOG_STATUS.md` and describe the state that will be true after merge.
7. Run `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`.

## Sources inspected

- `AGENTS.md`, `CONTRIBUTING.md`, `docs/development/PROJECT_LOG_STATUS.md`, `docs/development/api-mapping.md` and `tests/README.md` on `main` at `64945190475b2908be6e9926b4418808c6c992da`.
- [Issue #15](https://github.com/de-bias/debiaspy/issues/15) and the open validation issues #11–#14 with pull requests #31, #32, #33 and #26.
- `debiasR` `R/plot_validation.R`, `R/flow_comparisons.R` and `tests/testthat/test-plot-validation.R`.
- `contribution/issue-15` and `docs/development/issue-contributions.md` on `contribution/non-bayesian-parity`, used as a reference rather than as this branch's dependency.
- The issue #7 plan in the raking-ratio work, as the model for locking the API, the R parity, the deliberate differences, the test matrix and the dependency limits before writing code.

## Current setup state

On 8 December 2026 this branch contains this contract only. `plot_validation.py` is still the one-line placeholder. No test file, export, README edit, API-mapping edit, project-log edit or dependency change is included. `PROJECT_LOG_STATUS.md` was reviewed; it needs no update while the plots remain planned. The working tree is uncommitted until Antonio authorises a commit.
