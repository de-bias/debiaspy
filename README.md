# debiaspy

`debiaspy` is a Python package for assessing, adjusting and validating
population representation bias in digital trace data. It is designed for
spatio-temporally aggregated data that provide population counts by location and
flows between locations.

The package workflow focuses on three linked tasks:

1. measuring coverage and representativeness bias
2. adjusting biased origin-destination flows
3. validating adjusted flows against benchmark data

Mobile-phone-derived mobility data are the main motivating example, but the
same logic can apply to other location-to-location flow data with comparable
spatial and temporal aggregation and a validation target. Examples include trade
of goods, Internet traffic, supply chains and other forms of interaction between
places.

Implemented functionality includes population coverage measurement,
inverse-penetration, selection-rate, selection-rate II and raking-ratio
adjustment alongside
overall, pair-level,
distributional and residual/spatial flow validation.
Multi-method validation helpers prepare and compare several adjusted outputs
against a shared benchmark. Other adjustment methods and dedicated validation
plotting functions remain under development.

## Installation for development

The contributor workflow uses
[`uv`](https://docs.astral.sh/uv/getting-started/installation/) to manage the
shared Python development environment. Ordinary package users do not need
`uv`.

After installing `uv`, run this once from the repository root:

```bash
uv sync
```

This creates `.venv/`, installs `debiaspy` in editable mode and installs the
current development tools. You do not need to activate the environment:
commands beginning with `uv run` use it automatically.

The repository commits `uv.lock` so contributors receive the same resolved
dependency versions. The local `.venv/` directory is not committed.

Install the empirical data companion when you need to reproduce tutorials or
examples that use mobility, Census, covariate and coverage data:

```bash
uv pip install git+https://github.com/de-bias/debiaspydata.git
```

If `debiaspy` and `debiaspydata` are cloned side by side under the same parent
folder, install the local data package in editable mode with:

```bash
uv pip install -e ../debiaspydata
```

The companion package is not required for the core `debiaspy` installation.

## Current measurement functions

The package currently provides three functions for measuring population
coverage bias and examining its structure:

- `measure_bias()` calculates coverage scores and coverage bias for each area
- `measure_bias_distribution()` compares population and active-user shares
  across areas
- `validate_bias_residual_structure()` examines departures from a constant
  global coverage rate and can add benchmark-flow, covariate and spatial
  diagnostics

```python
import pandas as pd
from debiaspy import (
    measure_bias,
    measure_bias_distribution,
    validate_bias_residual_structure,
)

coverage = pd.DataFrame(
    {
        "area": ["A", "B", "C"],
        "population": [1000, 800, 1200],
        "user_count": [100, 40, 180],
    }
)

area_bias = measure_bias(coverage)
distribution_bias = measure_bias_distribution(coverage, area_col="area")
residual_bias = validate_bias_residual_structure(
    coverage,
    coverage_area_col="area",
)
```

`measure_bias()` returns a DataFrame. The other two functions return
dictionaries containing summary and area-level DataFrames, along with any
optional diagnostics requested by the user.

## Raking-ratio adjustment

`adjust_raking_ratio()` adjusts observed origin-destination flows with
iterative proportional fitting so selected origin and/or destination margins
match supplied targets. Targets may be provided directly or derived from a
benchmark OD table. Optional `group_cols` run the fit independently within
each stratum.

```python
import pandas as pd
from debiaspy import adjust_raking_ratio

mpd_od = pd.DataFrame(
    {
        "origin": ["A", "A", "B", "B"],
        "destination": ["X", "Y", "X", "Y"],
        "flow": [10.0, 20.0, 30.0, 40.0],
    }
)
origin_targets = pd.DataFrame({"origin": ["A", "B"], "target": [60.0, 40.0]})
destination_targets = pd.DataFrame({"destination": ["X", "Y"], "target": [50.0, 50.0]})

adjusted = adjust_raking_ratio(
    mpd_od_df=mpd_od,
    origin_targets=origin_targets,
    destination_targets=destination_targets,
)
```

The returned DataFrame includes the original `flow`, the adjusted `flow_adj`
and the multiplicative `weight_ipf`. Convergence is reported in
`adjusted.attrs["ipf_converged"]` and `adjusted.attrs["ipf_iterations"]`.

Always check `adjusted.attrs["ipf_converged"]` before interpreting the result.
If the iteration limit is reached before the stopping criterion is met, the
function returns its current estimates with this flag set to `False`. For
grouped fits, every stratum must converge for the overall flag to be `True`;
`ipf_iterations` records the largest iteration count across strata.

`clip_min` and `clip_max` bound the weights after fitting. The adjusted flows
are then recalculated so that `flow_adj = flow * weight_ipf`. If clipping
changes a finite weight, `ipf_converged` is set to `False`: the returned flows
may no longer match the targets, even if fitting had converged beforehand.
When the flag is `False`, inspect the returned origin/destination totals
against the requested targets.

IPF multiplies existing flows and cannot create a positive flow from an
observed zero. A positive target for an origin or destination with all-zero
observed flows therefore raises an informative error. An individual zero-flow
cell is allowed when the remaining flows support the adjustment. Its adjusted
flow remains zero, with weight 1 under default clipping. The weight of 1 is
a neutral convention, not an estimated multiplier for that zero-flow cell.

## Inverse-penetration adjustment

`adjust_inverse_penetration()` scales observed flows using the ratio of
population to active users at origins, destinations, or both:

```python
import pandas as pd

from debiaspy import adjust_inverse_penetration

flows = pd.DataFrame({"origin": ["A", "B"], "destination": ["B", "A"], "flow": [2, 3]})
coverage = pd.DataFrame(
    {"origin": ["A", "B"], "population": [100, 200], "user_count": [10, 50]}
)
adjusted = adjust_inverse_penetration(flows, coverage, weight_by="origin")
# adjusted["flow_adj"] contains [20.0, 12.0].
```

The default `weight_by="origin"` uses origin coverage. `"destination"` uses
destination coverage, and `"both"` uses the geometric mean of the two weights.
The result preserves the original columns, adds the applicable `weight_*`
columns and `flow_adj`, and renames a custom `flow_col` to `flow`. If both inputs
contain `mpd_source`, coverage is matched by area and source.

Missing coverage produces missing adjusted flows. Zero user counts can produce
infinite weights or NaN; this function does not clip or fill those results.
Identical coverage records are deduplicated, but different records for the same
area/source can expand the output. Neither input DataFrame is modified.

## Selection-rate adjustment

`adjust_selection_rate()` combines active-user penetration with a normalized
area covariate. It requires `mpd_source` in both flow and coverage tables:

```python
import pandas as pd

from debiaspy import adjust_selection_rate

flows = pd.DataFrame(
    {
        "origin": ["A", "B"],
        "destination": ["B", "A"],
        "flow": [10, 20],
        "mpd_source": ["s", "s"],
    }
)
coverage = pd.DataFrame(
    {
        "origin": ["A", "B"],
        "population": [100, 200],
        "user_count": [25, 100],
        "mpd_source": ["s", "s"],
    }
)
covariates = pd.DataFrame({"area": ["A", "B"], "index": [0, 1]})
adjusted = adjust_selection_rate(
    flows,
    coverage,
    covariates,
    covariate_col="index",
    r_global=0.25,
)
# adjusted["flow_adj"] contains [40.0, 40.0].
```

Choose `weight_by="origin"`, `"destination"` or `"both"` (geometric mean).
Legacy coverage uses `origin`, `population`, `user_count` and `mpd_source`.
When present, separate endpoint counts take precedence. This schema has
`origin`, `origin_population`, `origin_user_count`, `destination`,
`destination_population`, `destination_user_count` and `mpd_source`.

Explicit `covariate_col` supports numeric area-level variables beyond income.
Values already in [0, 1] are retained. Other values use min-max scaling over the
column. Missing/unmatched covariates use 1, reducing the weight to inverse
penetration. Income columns embedded in coverage are not used.

A fixed `r_global` overrides calibration. Otherwise, supply `benchmark_od_df`
with origin, destination and a flow column (`flow_col_bench`, default `"flow"`)
to search `r_grid` (default 0 to 3 in steps of 0.01), or omit both to use the
descriptive overall users/population ratio. Without a usable covariate the
weights do not depend on `r_global`, so calibration cannot identify it.
`adjusted.attrs["r_global"]` records the value used; calibrated results also
contain `adjusted.attrs["r_calibration"]`, a DataFrame of `r` and `loss`.

The result includes both endpoint weights, `weight_missing` and `flow_adj`.
`keep_cols` retains requested extra columns from the input flow table.
`clip_min` and `clip_max` bound valid weights. Invalid coverage rows leave
missing weights. Side-specific coverage and covariate duplicates can expand
joins. Legacy coverage uses the first weight per area/source. Missing keys match
missing keys. Neither input is modified.

Calibration compares only overlapping origin/destination pairs, with one global
parameter across sources. `calibration_aggregate="origin"` compares totals by
origin, and `"od"` compares matched rows. Missing adjusted values are omitted
from loss sums, so an all-missing OD loss is zero. Benchmarks used for fitting
do not constitute an independent validation set.
See the [development verification guide](docs/development/api-mapping.md#selection-rate-verification)
for reference checks and interface differences.

## Selection Rate II adjustment

`adjust_selection_rate2()` multiplies flow by the nonlinear correction
`p * (exp(-k) - 1) / (exp(-k*p) - 1)`, where `p` is active users/population:

```python
import pandas as pd

from debiaspy import adjust_selection_rate2

flows = pd.DataFrame(
    {
        "origin": ["A", "B"],
        "destination": ["B", "A"],
        "flow": [10, 20],
        "mpd_source": ["s", "s"],
    }
)
coverage = pd.DataFrame(
    {
        "origin": ["A", "B"],
        "population": [100, 200],
        "user_count": [25, 100],
        "mpd_source": ["s", "s"],
    }
)
adjusted = adjust_selection_rate2(flows, coverage, k=1)
# adjusted["flow_adj"] is approximately [7.144245, 16.065307].
```

The factor can be below 1 and reduce observed flows. Choose origin, destination
or geometric-mean weighting with `weight_by`. Supply `group_cols` for strata
present in both tables; the same group values identify the origin and destination
lookups. Population and users are summed by area/source/group before taking
their ratio, including repeated coverage records.

Legacy coverage uses `origin`, `population`, `user_count` and `mpd_source`.
When present, separate endpoint counts take precedence. This schema has
`origin`, `origin_population`, `origin_user_count`, `destination`,
`destination_population`, `destination_user_count` and `mpd_source`.

A fixed positive `k` overrides calibration. If `k` is omitted, a supplied
`benchmark_od_df` selects one global `k` from `k_grid` (default 0.1 to 5
in steps of 0.1). The benchmark has origin, destination and a flow column
(`flow_col_bench`, default `"flow"`). Without a benchmark, `k=1`.
The result includes both endpoint weights, `weight_missing` and `flow_adj`.
`keep_cols` retains requested extra columns from the input flow table.
`clip_min` and `clip_max` bound valid weights. The selected value is in
`adjusted.attrs["k"]`; calibrated results also contain the `k`/`loss` DataFrame
`adjusted.attrs["k_calibration"]`. Neither input is modified.

Invalid coverage leaves missing weights. Penetration is limited to [0, 1];
a zero penetration ultimately produces a missing weight, while full penetration
produces weight 1. Missing identifiers and missing group values are retained.
Calibration matches only overlapping origin/destination pairs, ignoring source
and group columns, with one parameter for the entire call.
`calibration_aggregate="origin"` compares totals by origin, and `"od"`
compares matched rows. Missing adjusted values are omitted from loss sums, so
an all-missing OD loss is zero. Benchmarks used for fitting do not constitute
an independent validation set. See the [development verification guide](docs/development/api-mapping.md#selection-rate-ii-verification)
for reference checks and interface differences.

## Overall and pair-level flow validation

Use `validate_flow_overall()` for fit metrics and `validate_flow_pairs()` for
individual origin-destination differences:

```python
import pandas as pd

from debiaspy import validate_flow_overall, validate_flow_pairs

adjusted = pd.DataFrame(
    {
        "origin": ["A", "B"],
        "destination": ["B", "A"],
        "flow": [2, 3],
        "flow_adj": [4, 6],
    }
)
benchmark = pd.DataFrame(
    {"origin": ["A", "B"], "destination": ["B", "A"], "flow": [5, 7]}
)
metrics = validate_flow_overall(adjusted, benchmark, comparisons="all")
summary = metrics["summary"]
pairs = validate_flow_pairs(adjusted, benchmark)
```

Comparison IDs are `adjusted_vs_benchmark`, `raw_vs_benchmark` and
`raw_vs_adjusted`. The first series is the baseline x; the second is the
reference y. Canonical signed residuals are **y minus x**, while the retained
`diff_*` columns in the pair table use first minus second. MAPE is a fraction,
not a percentage, and omits zero reference flows.

Overall validation defaults to `adjusted_vs_benchmark` and returns a dictionary
of scalar metrics for one comparison, or a `summary` DataFrame for multiple
comparisons. `return_joined=True` includes the rows used for each comparison;
`by_source=True` adds source-specific metrics when adjusted inputs contain
`mpd_source`. Constant or singleton series have undefined correlation and OLS
metrics.

Both functions inner-join on `origin` and `destination` only: unmatched pairs
are excluded, missing keys match, and duplicate keys may expand the result.
Source labels are carried from the adjusted table but are not join keys.
Overall validation removes non-finite compared values by default; its default
`drop_zeros=True` retains strictly positive flows, also excluding negatives.
Pair-level validation retains zero, negative and missing flows.

## Residual and spatial diagnostics

Use `validate_flow_residuals()` to inspect signed and absolute errors,
percentage errors, improvement flags, standard-deviation thresholds and the
worst remaining OD pairs. `signed_residual_reduction` is adjusted minus raw;
`abs_residual_reduction` is positive when absolute benchmark error decreases.

`validate_flow_residual_structure()` adds correlations, origin- or
destination-level aggregation, global Moran's I, and optional Local Moran/LISA:

```python
import pandas as pd

from debiaspy import validate_flow_residuals, validate_flow_residual_structure

adjusted = pd.DataFrame(
    {
        "origin": ["A", "B", "C"],
        "destination": ["X"] * 3,
        "flow": [10, 10, 10],
        "flow_adj": [12, 10, 8],
    }
)
benchmark = adjusted[["origin", "destination"]].assign(flow=10)
neighbors = pd.DataFrame({"area": ["A", "B", "C"], "neighbor": ["B", "C", "A"]})
residuals = validate_flow_residuals(adjusted, benchmark)
structure = validate_flow_residual_structure(
    adjusted,
    benchmark,
    area_neighbors=neighbors,
    local_moran=True,
    local_moran_seed=123,
)
```

`comparison` selects the residual series; signs remain reference minus
baseline. Flow correlations always use benchmark flows. `spatial_role` selects
origins or destinations and `residual_aggregation` selects mean or sum.
Area-level `mean_residual`, `sum_residual` and `mean_abs_residual` describe the
already aggregated `selected_residual`.

Neighbour links are directed, retain duplicates and self-links, and can have
positive finite weights. Global Moran includes all finite residual areas in
its denominator, including islands. Local Moran uses population variance and
weighted lag sums; it distinguishes `no neighbours`, `undefined`, significant
quadrants and `not significant`. Seeded conditional permutations are
reproducible. Optional covariate and geometry tables provide correlations and
map-ready data. `make_plots=True` returns Matplotlib figures, with a coordinate
map when both `x_col` and `y_col` are supplied.

## Validation plots

`validate_flow_plot_metrics()`, `validate_flow_plot_residuals()`,
`validate_flow_plot_scatter()`, `validate_flow_plot_residual_bands()`,
`validate_flow_plot_distribution()`,
`validate_flow_plot_distribution_pairwise()`,
`validate_flow_plot_structure()` and `validate_flow_plot_lisa_map()` draw
those validation results. Each function returns a Matplotlib figure and
applies a paper style only while that figure is created.

```python
from debiaspy import validate_flow_plot_residuals

figure = validate_flow_plot_residuals(residuals)
figure.savefig("residuals.png")
```

`y_transform="pseudo_log"` uses Matplotlib's `asinh` scale. Pass
`"identity"` to keep the residual units. `validate_flow_plot_lisa_map()`
needs the optional GeoPandas extra (`uv sync --extra plot`) and boundary
polygons supplied by the caller.

## Comparing several adjustment methods

The functions ending in `_methods()` apply an existing validator to each named
set of adjusted results. They return a dictionary keyed by method name and do
not introduce different metric calculations.

Use `validate_flow_prepare_outputs()` to attach the original MPD flows before
comparing results. This small example uses illustrative adjusted estimates:

```python
import pandas as pd

from debiaspy import (
    validate_flow_margins,
    validate_flow_overall_methods,
    validate_flow_prepare_outputs,
    validate_flow_residual_methods,
)

mpd = pd.DataFrame(
    {
        "origin": ["A", "A", "B", "B"],
        "destination": ["X", "Y", "X", "Y"],
        "flow": [100, 50, 25, 75],
    }
)
benchmark = mpd.assign(flow=[90, 65, 35, 70])
keys = mpd[["origin", "destination"]]
adjusted_outputs = {
    "method_a": keys.assign(flow_adj=[92, 62, 33, 72]),
    "method_b": keys.assign(flow_adj=[96, 58, 30, 78]),
}
prepared = validate_flow_prepare_outputs(adjusted_outputs, mpd)
overall = validate_flow_overall_methods(prepared, benchmark)
method_a_metrics = overall["method_a"]["summary"]

# Compare total outflows from each origin rather than individual OD flows.
margins = validate_flow_margins(prepared, benchmark, role="origin")
origin_residuals = validate_flow_residual_methods(
    margins["adjusted_outputs"], margins["benchmark"]
)
```

Preparation preserves an existing adjusted-table `flow` column as
`adjusted_input_flow`, then attaches the original MPD values as `flow`.
`validate_flow_prepare_output()` prepares just one table. Margin construction
also supports `role="destination"` for total inflows.

`validate_flow_overall_methods()` defaults to all three comparisons,
`drop_zeros=False` and `return_joined=False`. These differ from the single-method
`validate_flow_overall()` defaults; pass explicit options to change them.
`validate_flow_distribution_methods()` and
`validate_flow_residual_structure_methods()` provide the equivalent
distributional and spatial diagnostics. The latter accepts `methods` to select
methods in a specified order. Other validator options are passed through.
Method names and dictionary order are retained; errors identify the failing
method. No additional dependencies are needed.

## Flow-distribution validation

`validate_flow_distribution()` compares each origin's allocation across
destinations using destination shares, rather than individual flow magnitudes:

```python
import pandas as pd

from debiaspy import validate_flow_distribution

adjusted = pd.DataFrame(
    {"origin": ["A", "A"], "destination": ["X", "Y"], "flow_adj": [30, 70]}
)
benchmark = pd.DataFrame(
    {"origin": ["A", "A"], "destination": ["X", "Y"], "flow": [50, 50]}
)
result = validate_flow_distribution(adjusted, benchmark, return_od_level=True)
summary = result["summary"]
origins = result["origin_level"]
contributions = result["od_level"]
```

The default reports `KL(benchmark || adjusted)` and symmetric Jensen–Shannon
divergence, using natural logarithms. `comparisons="all"` also compares raw
flows against the benchmark and adjusted flows; include a raw `flow` column
in the adjusted table for these comparisons. Output comparison names and order
match the overall validation API.

The union of observed OD pairs defines the support. Missing flows become zero,
then `epsilon=1e-8` is added before computing shares within each origin.
Duplicate keys expand the join; they are not aggregated, and source labels are
ignored. Origins with zero reference totals retain their detail rows but have
missing origin-level divergences. `weight_by="benchmark_origin_total"` adds
weighted means using benchmark totals for every comparison.
`return_origin_level=False` omits origin details; `return_od_level=True`
includes shares and contributions.

## Loading example data

With the optional `debiaspydata` companion installed, prepare aligned LAD
travel-to-work inputs with:

```python
from debiaspy import debiaspy_example_data

example = debiaspy_example_data(n_areas=25, geography="lad", complete_grid=True)
flows = example["mpd_od"]
benchmark = example["benchmark_od"]
coverage = example["coverage"]
```

Use `geography="msoa"` for MSOA data and `n_areas=None` to retain all
overlapping areas. Full MSOA grids can be large; begin with a small subset.
The dictionary also contains `active_users`, `population`, `covariates`,
`distance`, `od_audit` and `metadata`, plus geography-specific OD aliases.
Explicit `mpd_path` and `census_path` CSV paths can replace the packaged flows.

As in the R example loader, `coverage` is derived from the selected flows
before grid completion: `population` is Census origin outflow and `user_count`
is MPD origin outflow. These are travel-to-work teaching inputs, not resident
population and total active-user counts. Origins without positive totals in
both sources are excluded. Missing OD pairs can then be filled with zero and
identified by the returned row-status columns.

Packaged covariates and centroid distances are used where available. Otherwise
the loader returns flow-derived covariates and an empty distance table.

## Development checks

Run the test suite:

```bash
uv run pytest
```

Run linting:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and
[docs/development/workflow.md](docs/development/workflow.md) for the contributor
workflow. The shared [testing guide](tests/README.md) explains how to add
meaningful tests with new or changed functions.

## Module structure

The source files are organised around the main package tasks: measuring bias,
adjusting flows, validating outputs, plotting diagnostics and loading example
data. `measure_bias.py`, `adjust_inverse_penetration.py`,
`adjust_selection_rate.py`, `adjust_selection_rate2.py`, `adjust_raking_ratio.py`,
`example_data.py`,
`validate_flows.py`, `validate_flow_methods.py` and their shared private
comparison/distribution helpers are implemented. Most other modules remain
placeholders. The module layout includes:

- `adjust_all_methods.py`
- `adjust_coefficient.py`
- `adjust_inverse_penetration.py`
- `adjust_multilevel_bayes.py`
- `adjust_raking_ratio.py`
- `adjust_selection_rate.py`
- `adjust_selection_rate2.py`
- `data_simulated.py`
- `distribution_metrics.py`
- `example_data.py`
- `flow_comparisons.py`
- `globals.py`
- `measure_bias.py`
- `plot_validation.py`
- `validate_flow_methods.py`
- `validate_flows.py`

This flat layout keeps the package easy to inspect during the first stage of
development. It can be reorganised later if the Python implementation needs a
larger internal structure.

## Planned tutorials

Tutorial placeholders are stored in `docs/tutorials`. The sequence is organised
around the package workflow:

- `t02-why-this-matters.qmd`
- `t03-getting-set-up.qmd`
- `t04-measuring-coverage-bias.qmd`
- `t05-identifying-and-explaining-bias.qmd`
- `t06-adjusting-biases.qmd`
- `t07-validation.qmd`
- `t08-visualising-flows.qmd`
- `t09-advanced-bayesian-adjustment.qmd`

## Tutorial website

The tutorial placeholders are configured as a Quarto website. To preview the
site locally:

```bash
quarto preview
```

To render the static site:

```bash
quarto render
```

The rendered site is written to `_site/`, which is ignored by git.

## Acknowledging contributors

We use the [All Contributors Bot](https://allcontributors.org/) to recognise
everyone’s work—code, docs, ideas, design and more.

After your PR is merged, comment on an issue or PR:

```text
@all-contributors please add @your-username for code, doc, etc.
```

Replace `@your-username` and the contribution types as appropriate. See the
[emoji key](https://allcontributors.org/en/reference/emoji-key/) for available
contribution types.

Thank you for helping us build open, collaborative and impactful projects with
DEBIAS.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://c-cabrera.com/"><img src="https://avatars.githubusercontent.com/u/33100192?v=4?s=100" width="100px;" alt="Carmen Cabrera"/><br /><sub><b>Carmen Cabrera</b></sub></a><br /><a href="https://github.com/de-bias/debiaspy/commits?author=carmen-cabrera" title="Documentation">📖</a> <a href="https://github.com/de-bias/debiaspy/commits?author=carmen-cabrera" title="Code">💻</a> <a href="https://github.com/de-bias/debiaspy/issues?q=author%3Acarmen-cabrera" title="Bug reports">🐛</a> <a href="#content-carmen-cabrera" title="Content">🖋</a> <a href="#design-carmen-cabrera" title="Design">🎨</a> <a href="#example-carmen-cabrera" title="Examples">💡</a> <a href="#ideas-carmen-cabrera" title="Ideas, Planning, & Feedback">🤔</a> <a href="#infra-carmen-cabrera" title="Infrastructure (Hosting, Build-Tools, etc)">🚇</a> <a href="#maintenance-carmen-cabrera" title="Maintenance">🚧</a> <a href="#platform-carmen-cabrera" title="Packaging/porting to new platform">📦</a> <a href="#projectManagement-carmen-cabrera" title="Project Management">📆</a> <a href="#research-carmen-cabrera" title="Research">🔬</a> <a href="https://github.com/de-bias/debiaspy/pulls?q=is%3Apr+reviewed-by%3Acarmen-cabrera" title="Reviewed Pull Requests">👀</a> <a href="#tool-carmen-cabrera" title="Tools">🔧</a> <a href="https://github.com/de-bias/debiaspy/commits?author=carmen-cabrera" title="Tests">⚠️</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://franciscorowe.com"><img src="https://avatars.githubusercontent.com/u/28450210?v=4?s=100" width="100px;" alt="Francisco Rowe"/><br /><sub><b>Francisco Rowe</b></sub></a><br /><a href="https://github.com/de-bias/debiaspy/commits?author=fcorowe" title="Documentation">📖</a> <a href="https://github.com/de-bias/debiaspy/commits?author=fcorowe" title="Code">💻</a> <a href="https://github.com/de-bias/debiaspy/issues?q=author%3Afcorowe" title="Bug reports">🐛</a> <a href="#content-fcorowe" title="Content">🖋</a> <a href="#design-fcorowe" title="Design">🎨</a> <a href="#example-fcorowe" title="Examples">💡</a> <a href="#ideas-fcorowe" title="Ideas, Planning, & Feedback">🤔</a> <a href="#infra-fcorowe" title="Infrastructure (Hosting, Build-Tools, etc)">🚇</a> <a href="#maintenance-fcorowe" title="Maintenance">🚧</a> <a href="#platform-fcorowe" title="Packaging/porting to new platform">📦</a> <a href="#projectManagement-fcorowe" title="Project Management">📆</a> <a href="#research-fcorowe" title="Research">🔬</a> <a href="https://github.com/de-bias/debiaspy/pulls?q=is%3Apr+reviewed-by%3Afcorowe" title="Reviewed Pull Requests">👀</a> <a href="#tool-fcorowe" title="Tools">🔧</a> <a href="https://github.com/de-bias/debiaspy/commits?author=fcorowe" title="Tests">⚠️</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the
[all-contributors](https://github.com/all-contributors/all-contributors)
specification. Contributions of any kind are welcome.
