"""Validation plots for adjusted, raw and benchmark origin-destination flows.

Each public function returns a Matplotlib figure. Paper styling is applied
while the figure is created and the process-wide Matplotlib settings are then
restored. ``y_transform="pseudo_log"`` uses Matplotlib's native ``asinh``
scale (``linear_width=1``), which is the agreed difference from R's
``scales::transform_pseudo_log()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from debiaspy.flow_comparisons import (
    _SERIES_COLUMNS,
    _flow_comparison_spec,
    _normalise_flow_comparisons,
)

_DEFAULT_ERROR_MEASURES = ("mae", "rmse", "mape")
_RAW_BASELINE_ID = "raw_mpd_baseline"
_RAW_BASELINE_LABEL = "Unadjusted raw MPD"
_BENCHMARK_DISPLAY_LABEL = "Adjusted methods and raw MPD vs benchmark"
_PAPER_RC = {
    "font.size": 10,
    "legend.fontsize": "small",
    "xtick.labelsize": "small",
    "ytick.labelsize": "small",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.default": "regular",
    "axes.linewidth": 0.75,
    "axes.labelpad": 2.0,
    "xtick.major.pad": 2.3,
    "ytick.major.pad": 2.3,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.75,
    "ytick.minor.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": False,
    "savefig.facecolor": "white",
}
_CATEGORICAL = (
    "#ffd700",
    "#ffb14e",
    "#fa8775",
    "#ea5f94",
    "#cd34b5",
    "#9d02d7",
    "#0000ff",
)
_MATRIX_PALETTE = ("#fff7bc", *_CATEGORICAL)
_LISA_COLOURS = {
    "high-high": "#fa8775",
    "low-low": "#0000ff",
    "high-low": "#ffb14e",
    "low-high": "#9d02d7",
    "not significant": "#D1D5DB",
    "no neighbours": "#F3F4F6",
    "undefined": "#6B7280",
}
_LISA_LEVELS = tuple(_LISA_COLOURS)
_LISA_LABELS = {
    "high-high": "High-high",
    "low-low": "Low-low",
    "high-low": "High-low",
    "low-high": "Low-high",
    "not significant": "Not significant",
    "no neighbours": "No neighbours",
    "undefined": "Undefined",
}
_METRIC_LABELS = {
    "mean_error": "Mean error",
    "mae": "Mean absolute\nerror",
    "rmse": "Root mean squared\nerror",
    "median_absolute_error": "Median absolute error",
    "mape": "Mean absolute percentage\nerror",
    "pearson_r": "Pearson r",
    "spearman_rho": "Spearman rho",
    "r_squared": "R-squared",
}
_METRIC_ALIASES = {
    **{name: name for name in _METRIC_LABELS},
    **{label: name for name, label in _METRIC_LABELS.items()},
    "Mean absolute error": "mae",
    "Root mean squared error": "rmse",
    "Mean absolute percentage error": "mape",
    "MAE": "mae",
    "RMSE": "rmse",
    "MAPE": "mape",
}
_STRUCTURE_LABELS = {
    "pearson_residual_benchmark_flow": "Residual-flow\ncorrelation (r)",
    "moran_i": "Spatial autocorrelation\n(Moran's I)",
    "pearson_residual_covariate": "Residual-covariate\ncorrelation (r)",
}
_STRUCTURE_ORDER = (
    "moran_i",
    "pearson_residual_benchmark_flow",
    "pearson_residual_covariate",
)
_DISTRIBUTION_LABELS = {
    "benchmark": "Benchmark",
    "adjusted_mpd": "Adjusted",
    "raw_mpd": "Raw MPD",
}
_SD_BANDS = (
    "Less than 2 SD",
    "2 to 3 SD",
    "3 to 4 SD",
    "Greater than 4 SD",
)

__all__ = [
    "validate_flow_plot_distribution",
    "validate_flow_plot_distribution_pairwise",
    "validate_flow_plot_lisa_map",
    "validate_flow_plot_metrics",
    "validate_flow_plot_residual_bands",
    "validate_flow_plot_residuals",
    "validate_flow_plot_scatter",
    "validate_flow_plot_structure",
]


def validate_flow_plot_metrics(
    metrics: Any,
    error_measures: Sequence[str] = _DEFAULT_ERROR_MEASURES,
    metric_cols: Sequence[str] | None = None,
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_family_col: str | None = None,
    method_labels: Mapping[str, str] | None = None,
    palette: Sequence[str] | None = None,
    relative_error_breaks: Sequence[float] = tuple(range(0, 101, 10)),
    sort: str = "none",
    sort_metric: str | None = None,
) -> Figure:
    """Plot overall validation metrics as a method-by-metric matrix.

    Cell colour is the within-metric relative error. Cell text keeps the
    original metric value. ``metrics`` may be one ``validate_flow_overall()``
    result, a method-keyed mapping of results, or a table with ``method``,
    ``comparison`` and the selected metric columns.

    Returns
    -------
    matplotlib.figure.Figure
        The plotted matrix. ``figure.debiaspy_plot_data`` holds the plotted
        table for tests and is not a stable public field.
    """
    _require_relative_breaks(relative_error_breaks)
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    if metric_cols is not None and error_measures is not _DEFAULT_ERROR_MEASURES:
        raise ValueError("Use only one of `error_measures` or `metric_cols`.")
    selected_measures = _normalise_measures(
        metric_cols if metric_cols is not None else error_measures
    )
    selected = _normalise_flow_comparisons(comparisons)
    table = _as_metric_table(metrics, method_col)
    if "comparison" not in table.columns:
        table["comparison"] = "adjusted_vs_benchmark"
    table = _filter_methods(table, methods, method_col, method_labels, "metrics")
    table = table.loc[table["comparison"].isin(selected)].copy()
    if table.empty:
        raise ValueError("`metrics` does not contain the requested comparison(s).")
    _require_columns(table, [method_col, *selected_measures], "metrics")
    if method_family_col is not None:
        _require_columns(table, [method_family_col], "metrics")

    rows = []
    for measure in selected_measures:
        for record in table.itertuples(index=False):
            item = record._asdict()
            comparison = item["comparison"]
            label = _display_method(item[method_col], method_labels, comparison)
            family = label
            if method_family_col is not None and comparison != "raw_vs_benchmark":
                family = str(item[method_family_col])
            rows.append(
                {
                    "method": label[0],
                    "method_label": label[1],
                    "method_family": family,
                    "metric": measure,
                    "metric_label": _METRIC_LABELS.get(measure, measure),
                    "comparison": comparison,
                    "comparison_label": _flow_comparison_spec(comparison)[
                        "comparison_label"
                    ],
                    "value": _finite_float(item[measure]),
                }
            )
    plot_data = _collapse_baseline(pd.DataFrame(rows))
    plot_data = _add_comparison_display(plot_data, selected)
    plot_data = _within_metric_relative(plot_data)
    sort_name = _resolve_sort_metric(sort_metric, selected_measures)
    order = _method_levels(
        plot_data.loc[plot_data["metric"].eq(sort_name)],
        "value",
        sort,
        "y",
    )
    breaks = _require_relative_breaks(relative_error_breaks)
    band_labels = _range_labels(breaks)
    plot_data["relative_error_band"] = _relative_bands(
        plot_data["relative_error"], breaks, band_labels
    )
    plot_data["value_label"] = [_metric_label(value) for value in plot_data["value"]]
    colours = _expand_palette(
        list(_MATRIX_PALETTE if palette is None else palette), len(band_labels)
    )
    colour_of = dict(zip(band_labels, colours, strict=True))
    figure = _matrix_figure(
        plot_data,
        order,
        [_METRIC_LABELS.get(measure, measure) for measure in selected_measures],
        "metric_label",
        "relative_error_band",
        colour_of,
        "Relative error\nscore (%)",
        "value_label",
    )
    _attach(figure, plot_data)
    return figure


def validate_flow_plot_residuals(
    residuals: Any,
    residual: str = "signed",
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    palette: Sequence[str] | None = None,
    show_points: bool = True,
    show_counts: bool = True,
    point_alpha: float = 0.25,
    point_size: float = 0.6,
    jitter_width: float = 0.12,
    violin_alpha: float = 0.5,
    max_points: float | None = 5000,
    y_transform: str = "pseudo_log",
    sort: str = "none",
    sort_metric: str = "median_absolute_residual",
) -> Figure:
    """Plot residual distributions as violins.

    ``y_transform="pseudo_log"`` selects Matplotlib's ``asinh`` scale.
    ``"identity"`` leaves the residual units unchanged. Positive values mean
    the second named series is larger than the first.

    Returns
    -------
    matplotlib.figure.Figure
    """
    residual = _match_option(residual, ("signed", "absolute", "percent"), "residual")
    y_transform = _match_option(y_transform, ("pseudo_log", "identity"), "y_transform")
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    sort_metric = _match_option(
        sort_metric,
        (
            "median_absolute_residual",
            "mean_absolute_residual",
            "mean_residual",
        ),
        "sort_metric",
    )
    _require_bool(show_points, "show_points")
    _require_bool(show_counts, "show_counts")
    long = _residual_frame(
        residuals, comparisons, methods, method_col, method_labels, residual
    )
    sort_column = {
        "median_absolute_residual": "abs_difference",
        "mean_absolute_residual": "abs_difference",
        "mean_residual": "value",
    }[sort_metric]
    summary = "median" if sort_metric == "median_absolute_residual" else "mean"
    order = _method_levels(long, sort_column, sort, "x", summary=summary)
    finite = long.loc[np.isfinite(long["value"])].copy()
    points = _thin_groups(
        finite, max_points, ["comparison_display_label", "method_label"]
    )
    colours = _colour_map(order, palette)
    with mpl.rc_context(_PAPER_RC):
        groups = list(finite["comparison_display_label"].drop_duplicates())
        if not groups:
            groups = list(long["comparison_display_label"].drop_duplicates()) or [""]
        figure, axes = plt.subplots(
            1,
            len(groups),
            figsize=(3.2 * len(groups) + 0.8, 4.2),
            squeeze=False,
            layout="constrained",
        )
        for axis, group in zip(axes.flat, groups, strict=True):
            subset = finite.loc[finite["comparison_display_label"].eq(group)]
            datasets = []
            positions = []
            for position, label in enumerate(order):
                values = subset.loc[subset["method_label"].eq(label), "value"]
                values = values.to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                if len(values) >= 2:
                    datasets.append(values)
                    positions.append(position)
            if datasets:
                violins = axis.violinplot(
                    datasets,
                    positions=positions,
                    widths=0.7,
                    showmedians=False,
                    showextrema=False,
                    bw_method=0.35,
                )
                for body, position in zip(violins["bodies"], positions, strict=True):
                    body.set_facecolor(colours[order[position]])
                    body.set_alpha(violin_alpha)
                    body.set_edgecolor("white")
            if show_points and not points.empty:
                drawn = points.loc[points["comparison_display_label"].eq(group)]
                for label, part in drawn.groupby("method_label", sort=False):
                    if label not in order:
                        continue
                    jitter = _jitter(len(part), jitter_width)
                    axis.scatter(
                        order.index(label) + jitter,
                        part["value"],
                        s=36 * point_size,
                        c=colours[label],
                        alpha=point_alpha,
                        linewidths=0,
                        zorder=3,
                    )
            if show_counts:
                counts = subset.groupby("method_label", sort=False).size()
                top = float(np.nanmax(subset["value"])) if len(subset) else 0.0
                for label, count in counts.items():
                    if label in order:
                        axis.text(
                            order.index(label),
                            top,
                            str(int(count)),
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )
            _apply_y_scale(axis, y_transform)
            if len(subset):
                low = float(np.nanmin(subset["value"]))
                high = float(np.nanmax(subset["value"]))
                pad = max((high - low) * 0.2, 1.0)
                axis.set_ylim(low - pad, high + pad)
            axis.set_xticks(range(len(order)), order, rotation=45, ha="right")
            axis.set_ylabel(_residual_axis_label(residual))
            axis.set_title(str(group))
            axis.yaxis.grid(True, color="#E5E7EB", linewidth=0.35)
            axis.set_axisbelow(True)
    _attach(figure, long)
    return figure


def validate_flow_plot_scatter(
    residuals: Any,
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    facet_ncol: int | None = None,
    difference_limits: Sequence[float] | None = None,
    difference_quantile: float = 0.95,
    white_band: float = 0.22,
    point_alpha: float = 0.45,
    point_size: float = 1.1,
    point_outline: bool = True,
    point_outline_colour: str = "#6B7280",
    point_stroke: float = 0.12,
    sort: str = "none",
    sort_metric: str = "median_absolute_residual",
) -> Figure:
    """Plot raw, adjusted and benchmark flows, coloured by signed difference.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    sort_metric = _match_option(
        sort_metric,
        (
            "median_absolute_residual",
            "mean_absolute_residual",
            "mean_residual",
        ),
        "sort_metric",
    )
    if facet_ncol is not None:
        facet_ncol = _whole_number(facet_ncol, "facet_ncol")
    _require_unit_interval(white_band, "white_band", closed=False)
    _require_bool(point_outline, "point_outline")
    long = _residual_frame(
        residuals, comparisons, methods, method_col, method_labels, "signed"
    )
    finite = long.loc[np.isfinite(long["difference"])].copy()
    if difference_limits is None:
        limits = _symmetric_limits(finite["difference"], difference_quantile)
    else:
        limits = _difference_limits(difference_limits)
    panels = list(
        finite.groupby(["comparison_display_label", "method_label"], sort=False).groups
    )
    if not panels:
        panels = [("No finite flows", "")]
    ncol = facet_ncol or min(3, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    cmap = _diverging_cmap(white_band)
    with mpl.rc_context(_PAPER_RC):
        figure, axes = plt.subplots(
            nrow,
            ncol,
            figsize=(3.4 * ncol, 3.2 * nrow),
            squeeze=False,
            layout="constrained",
        )
        for axis, key in zip(axes.flat, panels, strict=False):
            if key == ("No finite flows", ""):
                axis.set_axis_off()
                continue
            comparison_label, method_label = key
            part = finite.loc[
                finite["comparison_display_label"].eq(comparison_label)
                & finite["method_label"].eq(method_label)
            ]
            axis.scatter(
                part["x_flow"],
                part["y_flow"],
                c=part["difference"],
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
                s=point_size**2 * 12,
                alpha=point_alpha,
                edgecolors=point_outline_colour if point_outline else "none",
                linewidths=point_stroke if point_outline else 0,
            )
            axis.set_xlabel(str(part["x_series"].iloc[0]))
            axis.set_ylabel(str(part["y_series"].iloc[0]))
            axis.set_title(f"{method_label}\n{comparison_label}")
        for axis in axes.flat[len(panels) :]:
            axis.set_axis_off()
        figure.colorbar(
            plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(*limits)),
            ax=axes.flat[: len(panels)],
            label="Signed difference",
        )
    finite = finite.copy()
    finite["difference_limit_low"] = limits[0]
    finite["difference_limit_high"] = limits[1]
    _attach(figure, finite if len(finite) else long)
    return figure


def validate_flow_plot_residual_bands(
    residuals: Any,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    band_method: str = "sd",
    sd_reference: str = "selected",
    quantile_reference: str = "selected",
    quantile_probs: Sequence[float] = (0.5, 0.75, 0.9, 0.95),
    palette: Sequence[str] | None = None,
    label_min_share: float = 8,
    orientation: str = "horizontal",
    sort: str = "none",
    sort_metric: str = "severe_share",
) -> Figure:
    """Plot the share of origin-destination pairs in residual-severity bands.

    Returns
    -------
    matplotlib.figure.Figure
    """
    band_method = _match_option(band_method, ("sd", "quantile"), "band_method")
    sd_reference = _match_option(
        sd_reference, ("selected", "adjusted", "pooled"), "sd_reference"
    )
    quantile_reference = _match_option(
        quantile_reference, ("selected", "adjusted", "pooled"), "quantile_reference"
    )
    orientation = _match_option(orientation, ("horizontal", "vertical"), "orientation")
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    sort_metric = _match_option(
        sort_metric, ("severe_share", "mean_band_score"), "sort_metric"
    )
    _require_non_negative(label_min_share, "label_min_share")
    selected = _normalise_flow_comparisons(comparisons)
    source = _as_residual_table(residuals, method_col)
    source = _filter_methods(source, methods, method_col, method_labels, "residuals")
    _require_columns(
        source,
        [method_col, "origin", "destination", "mpd_flow", "adj_flow", "benchmark_flow"],
        "residuals",
    )
    reference = _band_reference(source, selected, method_col, method_labels)
    band_levels, scored = _assign_severity(
        reference,
        source,
        band_method,
        sd_reference,
        quantile_reference,
        quantile_probs,
    )
    scored = scored.loc[
        np.isfinite(scored["residual"]) & scored["residual_band"].notna()
    ]
    scored = _add_comparison_display(scored, selected)
    if scored.empty:
        raise ValueError(
            "`residuals` must contain at least one finite residual for the bands."
        )
    shares = _band_shares(scored, band_levels)
    score_column = (
        "severe_share" if sort_metric == "severe_share" else "mean_band_score"
    )
    order = _method_levels(
        shares, score_column, sort, "y" if orientation == "horizontal" else "x"
    )
    colours = _expand_palette(
        list(_CATEGORICAL if palette is None else palette), len(band_levels)
    )
    colour_of = dict(zip(band_levels, colours, strict=True))
    with mpl.rc_context(_PAPER_RC):
        groups = list(shares["comparison_display_label"].drop_duplicates())
        figure, axes = plt.subplots(
            len(groups),
            1,
            figsize=(7.2, 2.4 + 0.45 * max(len(order), 1) * len(groups)),
            squeeze=False,
            layout="constrained",
        )
        for axis, group in zip(axes.flat, groups, strict=True):
            part = shares.loc[shares["comparison_display_label"].eq(group)]
            _stacked_bands(
                axis, part, order, band_levels, colour_of, orientation, label_min_share
            )
            axis.set_title(str(group))
        handles = [
            Patch(facecolor=colour_of[level], label=level) for level in band_levels
        ]
        figure.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _attach(figure, shares)
    return figure


def validate_flow_plot_distribution(
    distribution_results: Any,
    metric: str = "jsd",
    value: str = "mean",
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    sort: str = "none",
) -> Figure:
    """Plot KL or Jensen-Shannon summaries by method and comparison.

    Returns
    -------
    matplotlib.figure.Figure
    """
    metric = _match_option(metric, ("jsd", "kl"), "metric")
    value = _match_option(value, ("mean", "weighted_mean", "median"), "value")
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    selected = _normalise_flow_comparisons(comparisons)
    summary = _as_summary_table(
        distribution_results, method_col, "distribution_results"
    )
    value_col = f"{metric}_{value}"
    _require_columns(
        summary, [method_col, "comparison", value_col], "distribution_results"
    )
    summary = _filter_methods(
        summary, methods, method_col, method_labels, "distribution_results"
    )
    summary = summary.loc[summary["comparison"].isin(selected)].copy()
    if summary.empty:
        raise ValueError(
            "`distribution_results` does not contain the requested comparison(s)."
        )
    rows = []
    for record in summary.itertuples(index=False):
        item = record._asdict()
        method_id, label = _display_method(
            item[method_col], method_labels, item["comparison"]
        )
        rows.append(
            {
                "method": method_id,
                "method_label": label,
                "comparison": item["comparison"],
                "comparison_label": _flow_comparison_spec(item["comparison"])[
                    "comparison_label"
                ],
                "metric": metric,
                "value": value,
                "divergence": _finite_float(item[value_col]),
            }
        )
    plot_data = _collapse_baseline(pd.DataFrame(rows))
    plot_data = _add_comparison_display(plot_data, selected)
    order = _method_levels(plot_data, "divergence", sort, "y")
    columns = list(plot_data["comparison_display_label"].drop_duplicates())
    low, high = "#fff7bc", "#0000ff"
    figure = _matrix_figure(
        plot_data.assign(fill=plot_data["divergence"]),
        order,
        columns,
        "comparison_display_label",
        "fill",
        {},
        metric.upper(),
        "divergence",
        continuous=(low, high),
    )
    _attach(figure, plot_data)
    return figure


def validate_flow_plot_distribution_pairwise(
    distribution_results: Any,
    metric: str = "jsd",
    value: str = "mean",
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    plot_type: str = "comparison",
    sort: str = "none",
    mirror_jsd: bool = True,
) -> Figure:
    """Plot pairwise distributional divergences as bars or a heatmap.

    Jensen-Shannon values are mirrored when ``mirror_jsd`` is true. KL stays
    directional.

    Returns
    -------
    matplotlib.figure.Figure
    """
    metric = _match_option(metric, ("jsd", "kl"), "metric")
    value = _match_option(value, ("mean", "weighted_mean", "median"), "value")
    plot_type = _match_option(plot_type, ("comparison", "heatmap"), "plot_type")
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    _require_bool(mirror_jsd, "mirror_jsd")
    selected = _normalise_flow_comparisons(comparisons)
    summary = _as_summary_table(
        distribution_results, method_col, "distribution_results"
    )
    value_col = f"{metric}_{value}"
    _require_columns(
        summary,
        [method_col, "reference_distribution", "comparison_distribution", value_col],
        "distribution_results",
    )
    if "comparison" not in summary.columns:
        raise ValueError("`distribution_results` must contain: comparison.")
    summary = _filter_methods(
        summary, methods, method_col, method_labels, "distribution_results"
    )
    summary = summary.loc[summary["comparison"].isin(selected)].copy()
    if summary.empty:
        raise ValueError(
            "`distribution_results` does not contain the requested comparison(s)."
        )
    rows = []
    for record in summary.itertuples(index=False):
        item = record._asdict()
        method_id, label = _display_method(
            item[method_col], method_labels, item["comparison"]
        )
        rows.append(
            {
                "method": method_id,
                "method_label": label,
                "comparison": item["comparison"],
                "reference_distribution": item["reference_distribution"],
                "comparison_distribution": item["comparison_distribution"],
                "divergence": _finite_float(item[value_col]),
                "mirrored": False,
            }
        )
    plot_data = _collapse_baseline(pd.DataFrame(rows))
    if plot_type == "heatmap" and mirror_jsd and metric == "jsd":
        plot_data = _mirror_jsd(plot_data)
    order = _method_levels(plot_data, "divergence", sort, "y")
    if plot_type == "comparison":
        figure = _pairwise_bars(plot_data, order, metric)
    else:
        figure = _pairwise_heatmap(plot_data, metric)
    _attach(figure, plot_data)
    return figure


def validate_flow_plot_structure(
    structure_results: Any,
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    palette: Sequence[str] | None = None,
    near_zero_band: float | None = 0.1,
    show_value_labels: bool = True,
    value_digits: int = 2,
    sort: str = "none",
    sort_metric: str | None = None,
) -> Figure:
    """Plot residual-flow correlation, Moran's I and covariate correlation.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    if near_zero_band is not None:
        _require_non_negative(near_zero_band, "near_zero_band")
    _require_bool(show_value_labels, "show_value_labels")
    value_digits = _whole_number(value_digits, "value_digits", positive=False)
    selected = _normalise_flow_comparisons(comparisons)
    summary = _as_summary_table(structure_results, method_col, "structure_results")
    summary = _ensure_comparison(summary)
    summary = _filter_methods(
        summary, methods, method_col, method_labels, "structure_results"
    )
    summary = summary.loc[summary["comparison"].isin(selected)].copy()
    if summary.empty:
        raise ValueError(
            "`structure_results` does not contain the requested comparison(s)."
        )
    _require_columns(summary, [method_col, *_STRUCTURE_ORDER], "structure_results")
    rows = []
    for record in summary.itertuples(index=False):
        item = record._asdict()
        method_id, label = _display_method(
            item[method_col], method_labels, item["comparison"]
        )
        for metric in _STRUCTURE_ORDER:
            rows.append(
                {
                    "method": method_id,
                    "method_label": label,
                    "comparison": item["comparison"],
                    "comparison_label": _flow_comparison_spec(item["comparison"])[
                        "comparison_label"
                    ],
                    "metric": metric,
                    "metric_label": _STRUCTURE_LABELS[metric],
                    "value": _finite_float(item[metric]),
                }
            )
    plot_data = _collapse_baseline(pd.DataFrame(rows))
    sort_name = _resolve_sort_metric(sort_metric, list(_STRUCTURE_ORDER))
    order = _method_levels(
        plot_data.loc[plot_data["metric"].eq(sort_name)], "value", sort, "y"
    )
    colours = _colour_map(order, palette)
    metrics = [_STRUCTURE_LABELS[metric] for metric in _STRUCTURE_ORDER]
    with mpl.rc_context(_PAPER_RC):
        figure, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(3.3 * len(metrics), 1.2 + 0.45 * max(len(order), 1)),
            squeeze=False,
            layout="constrained",
        )
        for axis, metric, title in zip(
            axes.flat, _STRUCTURE_ORDER, metrics, strict=True
        ):
            part = plot_data.loc[plot_data["metric"].eq(metric)]
            finite = part.loc[np.isfinite(part["value"]), "value"]
            limit = (
                0.25
                if finite.empty
                else max(float(np.max(np.abs(finite))) * 1.15, 0.25)
            )
            limit = min(limit, 1.0)
            if near_zero_band not in (None, 0):
                axis.axvspan(-near_zero_band, near_zero_band, color="#E5E7EB", zorder=0)
            for label in order:
                values = part.loc[part["method_label"].eq(label), "value"]
                if values.empty or not np.isfinite(values.iloc[0]):
                    continue
                value = float(values.iloc[0])
                axis.scatter([value], [label], color=colours[label], zorder=3)
                if show_value_labels:
                    axis.text(
                        value,
                        label,
                        f"{value:.{value_digits}f}",
                        va="bottom",
                        ha="center",
                        fontsize=8,
                    )
            axis.set_xlim(-limit, limit)
            axis.axvline(0, color="#4B5563", linewidth=0.6, linestyle="--")
            axis.set_title(title)
            axis.set_xlabel("Diagnostic")
        if near_zero_band not in (None, 0):
            figure.supxlabel(
                "Shaded area: near-zero reference band "
                f"(absolute diagnostic value <= {near_zero_band:.2f})."
            )
    _attach(figure, plot_data)
    return figure


def validate_flow_plot_lisa_map(
    structure_results: Any,
    boundaries: Any,
    boundary_area_col: str = "area",
    area_col: str = "area",
    comparisons: str | Sequence[str] = "adjusted_vs_benchmark",
    methods: Sequence[str] | None = None,
    method_col: str = "method",
    method_labels: Mapping[str, str] | None = None,
    cluster_col: str = "lisa_cluster",
    p_value_col: str = "p_value",
    p_value_threshold: float | None = 0.05,
    palette: Mapping[str, str] | Sequence[str] | None = None,
    missing_fill: str = "#F3F4F6",
    boundary_colour: str | None = None,
    boundary_linewidth: float = 0,
    outline_boundaries: Any | None = None,
    outline_colour: str = "white",
    outline_linewidth: float = 0.45,
    sort: str = "none",
    sort_metric: str = "significant_area_share",
) -> Figure:
    """Map Local Moran cluster classes on user-supplied boundaries.

    GeoPandas is imported only when this function is called.

    Returns
    -------
    matplotlib.figure.Figure
    """
    geopandas = _load_geopandas()
    sort = _match_option(sort, ("none", "ascending", "descending"), "sort")
    sort_metric = _match_option(
        sort_metric,
        ("significant_area_share", "mean_abs_local_moran", "mean_local_moran"),
        "sort_metric",
    )
    if p_value_threshold is not None:
        _require_probability(p_value_threshold, "p_value_threshold")
    selected = _normalise_flow_comparisons(comparisons)
    map_data = _as_map_table(structure_results, method_col)
    _require_columns(map_data, [area_col, method_col, cluster_col], "structure_results")
    map_data = _ensure_comparison(map_data)
    map_data = _filter_methods(
        map_data, methods, method_col, method_labels, "structure_results"
    )
    map_data = map_data.loc[map_data["comparison"].isin(selected)].copy()
    if map_data.empty:
        raise ValueError(
            "`structure_results` does not contain the requested comparison(s)."
        )
    boundaries = _require_geodata(boundaries, geopandas, "boundaries")
    if boundary_area_col not in boundaries.columns:
        raise ValueError("`boundary_area_col` must name a column in `boundaries`.")
    if outline_boundaries is not None:
        outline_boundaries = _require_geodata(
            outline_boundaries, geopandas, "outline_boundaries"
        )
    if p_value_threshold is not None:
        if p_value_col not in map_data.columns:
            raise ValueError("`p_value_col` must name a column in `structure_results`.")
        if not pd.api.types.is_numeric_dtype(map_data[p_value_col]):
            raise ValueError("`p_value_col` must identify a numeric p-value column.")
    rows = []
    for record in map_data.itertuples(index=False):
        item = record._asdict()
        method_id, label = _display_method(
            item[method_col], method_labels, item["comparison"]
        )
        cluster = item[cluster_col]
        cluster_text = "undefined" if pd.isna(cluster) else str(cluster)
        if p_value_threshold is not None and cluster_text not in {
            "no neighbours",
            "undefined",
        }:
            p_value = item.get(p_value_col, np.nan)
            if not (np.isfinite(p_value) and p_value <= p_value_threshold):
                cluster_text = "not significant"
        rows.append(
            {
                area_col: item[area_col],
                "method": method_id,
                "method_label": label,
                "comparison": item["comparison"],
                "comparison_label": _flow_comparison_spec(item["comparison"])[
                    "comparison_label"
                ],
                "lisa_cluster": cluster_text,
                "local_moran_i": _finite_float(item.get("local_moran_i", np.nan)),
                "significant": cluster_text
                not in {"not significant", "no neighbours", "undefined"},
            }
        )
    plotted = _collapse_baseline(pd.DataFrame(rows))
    joined = boundaries.merge(
        plotted,
        left_on=boundary_area_col,
        right_on=area_col,
        how="inner",
    )
    if joined.empty:
        raise ValueError(
            "`boundaries` and `structure_results` do not share any area identifiers."
        )
    if outline_boundaries is not None:
        boundary_crs = boundaries.crs
        outline_crs = outline_boundaries.crs
        if (
            boundary_crs is not None
            and outline_crs is not None
            and boundary_crs != outline_crs
        ):
            outline_boundaries = outline_boundaries.to_crs(boundary_crs)
    sort_frame = plotted.groupby("method_label", sort=False).agg(
        significant_area_share=("significant", "mean"),
        mean_abs_local_moran=(
            "local_moran_i",
            lambda values: np.nanmean(np.abs(values)),
        ),
        mean_local_moran=("local_moran_i", "mean"),
    )
    order = _method_levels(sort_frame.reset_index(), sort_metric, sort, "x")
    present = [
        level for level in _LISA_LEVELS if level in set(plotted["lisa_cluster"])
    ] or ["undefined"]
    colour_of = dict(_LISA_COLOURS)
    if palette is not None:
        if isinstance(palette, Mapping):
            colour_of.update(palette)
        else:
            for level, colour in zip(present, palette, strict=False):
                colour_of[level] = colour
    panels = list(dict.fromkeys(order))
    with mpl.rc_context(_PAPER_RC):
        figure, axes = plt.subplots(
            1,
            len(panels),
            figsize=(3.6 * len(panels), 4.2),
            squeeze=False,
            layout="constrained",
        )
        edge = "none" if boundary_colour is None else boundary_colour
        for axis, label in zip(axes.flat, panels, strict=True):
            boundaries.plot(
                ax=axis,
                color=missing_fill,
                edgecolor=edge,
                linewidth=boundary_linewidth,
            )
            part = joined.loc[joined["method_label"].eq(label)]
            if not part.empty:
                part.plot(
                    ax=axis,
                    color=part["lisa_cluster"].map(colour_of).fillna(missing_fill),
                    edgecolor=edge,
                    linewidth=boundary_linewidth,
                )
            if outline_boundaries is not None:
                outline_boundaries.boundary.plot(
                    ax=axis, color=outline_colour, linewidth=outline_linewidth
                )
            axis.set_axis_off()
            axis.set_title(label)
        handles = [
            Patch(
                facecolor=colour_of[level],
                edgecolor="#A7ADB7",
                label=_LISA_LABELS[level],
            )
            for level in present
        ]
        figure.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)))
    _attach(figure, plotted)
    return figure


def _attach(figure: Figure, data: pd.DataFrame) -> None:
    figure.debiaspy_plot_data = data.reset_index(drop=True).copy()


def _matrix_figure(
    plot_data: pd.DataFrame,
    row_order: list[str],
    column_order: list[str],
    column_name: str,
    fill_name: str,
    colour_of: Mapping[str, str],
    legend_title: str,
    text_name: str,
    continuous: tuple[str, str] | None = None,
) -> Figure:
    groups = list(plot_data["comparison_display_label"].drop_duplicates()) or [""]
    with mpl.rc_context(_PAPER_RC):
        figure, axes = plt.subplots(
            len(groups),
            1,
            figsize=(
                1.7 * max(len(column_order), 1) + 3.2,
                0.85 * max(len(row_order), 1) * max(len(groups), 1) + 1.4,
            ),
            squeeze=False,
        )
        finite_grid = (
            plot_data["divergence"] if "divergence" in plot_data.columns else None
        )
        if finite_grid is not None:
            finite_grid = finite_grid.to_numpy(dtype=float)
            finite_grid = finite_grid[np.isfinite(finite_grid)]
        shared_limits = None
        if finite_grid is not None and len(finite_grid):
            shared_limits = (float(finite_grid.min()), float(finite_grid.max()))
        image = None
        for axis, group in zip(axes.flat, groups, strict=True):
            part = plot_data
            if group != "":
                part = plot_data.loc[plot_data["comparison_display_label"].eq(group)]
            grid = np.full((len(row_order), len(column_order)), np.nan)
            labels = np.full((len(row_order), len(column_order)), "", dtype=object)
            bands = np.full((len(row_order), len(column_order)), None, dtype=object)
            for record in part.itertuples(index=False):
                item = record._asdict()
                if (
                    item["method_label"] not in row_order
                    or item[column_name] not in column_order
                ):
                    continue
                row = row_order.index(item["method_label"])
                column = column_order.index(item[column_name])
                grid[row, column] = item.get(
                    "divergence", item.get("relative_error", np.nan)
                )
                labels[row, column] = item.get(text_name, item.get("value_label", ""))
                bands[row, column] = item.get(fill_name)
            if continuous is None:
                for row in range(len(row_order)):
                    for column in range(len(column_order)):
                        band = bands[row, column]
                        if band not in colour_of:
                            continue
                        axis.add_patch(
                            Rectangle(
                                (column - 0.5, row - 0.5),
                                1,
                                1,
                                facecolor=colour_of[band],
                                edgecolor="white",
                                linewidth=0.6,
                            )
                        )
                        axis.text(
                            column,
                            row,
                            labels[row, column],
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if _dark_text(colour_of[band]) else "#1f2933",
                            fontweight="bold",
                        )
            else:
                image = axis.imshow(
                    grid,
                    cmap=LinearSegmentedColormap.from_list("divergence", continuous),
                    aspect="auto",
                    interpolation="nearest",
                    vmin=None if shared_limits is None else shared_limits[0],
                    vmax=None if shared_limits is None else shared_limits[1],
                )
                for row in range(len(row_order)):
                    for column in range(len(column_order)):
                        if not np.isfinite(grid[row, column]):
                            continue
                        axis.text(
                            column,
                            row,
                            f"{grid[row, column]:.3f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                        )
            axis.set_xticks(range(len(column_order)), column_order)
            axis.set_yticks(range(len(row_order)), row_order)
            axis.set_xlim(-0.5, len(column_order) - 0.5)
            axis.set_ylim(-0.5, len(row_order) - 0.5)
            if group:
                axis.set_title(str(group))
            for spine in axis.spines.values():
                spine.set_visible(False)
        if continuous is None:
            handles = [
                Patch(facecolor=colour, edgecolor="#A7ADB7", label=label)
                for label, colour in colour_of.items()
            ]
            figure.legend(
                handles=handles,
                title=legend_title,
                loc="center left",
                bbox_to_anchor=(0.82, 0.5),
                frameon=False,
            )
            figure.subplots_adjust(left=0.22, right=0.8, hspace=0.55, bottom=0.16)
        elif image is not None:
            figure.colorbar(image, ax=axes.ravel().tolist(), label=legend_title)
            figure.subplots_adjust(left=0.22, right=0.86, hspace=0.45)
    return figure


def _pairwise_bars(plot_data: pd.DataFrame, order: list[str], metric: str) -> Figure:
    with mpl.rc_context(_PAPER_RC):
        figure, axis = plt.subplots(
            figsize=(6.5, 0.5 * max(len(order), 1) + 1.4), layout="constrained"
        )
        positions = np.arange(len(order))
        values = [
            plot_data.loc[plot_data["method_label"].eq(label), "divergence"].mean(
                skipna=True
            )
            for label in order
        ]
        axis.barh(
            positions,
            [0 if not np.isfinite(value) else value for value in values],
            color="#0000ff",
        )
        axis.set_yticks(positions, order)
        axis.set_xlabel(metric.upper())
        axis.invert_yaxis()
    return figure


def _pairwise_heatmap(plot_data: pd.DataFrame, metric: str) -> Figure:
    references = list(dict.fromkeys(plot_data["reference_distribution"]))
    comparisons = list(dict.fromkeys(plot_data["comparison_distribution"]))
    labels = sorted(
        set(references) | set(comparisons),
        key=lambda item: (
            list(_DISTRIBUTION_LABELS).index(item)
            if item in _DISTRIBUTION_LABELS
            else 99
        ),
    )
    methods = list(plot_data["method_label"].drop_duplicates())
    with mpl.rc_context(_PAPER_RC):
        figure, axes = plt.subplots(
            1,
            len(methods),
            figsize=(3.2 * len(methods), 3.4),
            squeeze=False,
            layout="constrained",
        )
        for axis, method in zip(axes.flat, methods, strict=True):
            part = plot_data.loc[plot_data["method_label"].eq(method)]
            grid = np.full((len(labels), len(labels)), np.nan)
            for record in part.itertuples(index=False):
                item = record._asdict()
                if item["reference_distribution"] not in labels:
                    continue
                if item["comparison_distribution"] not in labels:
                    continue
                row = labels.index(item["reference_distribution"])
                column = labels.index(item["comparison_distribution"])
                grid[row, column] = item["divergence"]
            axis.imshow(
                grid,
                cmap=LinearSegmentedColormap.from_list("jsd", ["#fff7bc", "#0000ff"]),
                aspect="equal",
            )
            shown = [_DISTRIBUTION_LABELS.get(label, label) for label in labels]
            axis.set_xticks(range(len(labels)), shown, rotation=35, ha="right")
            axis.set_yticks(range(len(labels)), shown)
            axis.set_title(method)
            axis.set_xlabel("Comparison")
            axis.set_ylabel("Reference")
        figure.suptitle(metric.upper())
    return figure


def _stacked_bands(
    axis, part, order, band_levels, colour_of, orientation, label_min_share
):
    starts = {label: 0.0 for label in order}
    for level in band_levels:
        widths = []
        for label in order:
            share = part.loc[
                part["method_label"].eq(label) & part["residual_band"].eq(level),
                "share",
            ]
            widths.append(float(share.iloc[0]) if len(share) else 0.0)
        if orientation == "horizontal":
            axis.barh(
                order,
                widths,
                left=[starts[label] for label in order],
                color=colour_of[level],
                edgecolor="white",
                height=0.8,
            )
        else:
            axis.bar(
                order,
                widths,
                bottom=[starts[label] for label in order],
                color=colour_of[level],
                edgecolor="white",
                width=0.8,
            )
        for label, width in zip(order, widths, strict=True):
            if width >= label_min_share:
                position = starts[label] + width / 2
                if orientation == "horizontal":
                    axis.text(
                        position,
                        label,
                        f"{width:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
                else:
                    axis.text(
                        label,
                        position,
                        f"{width:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
            starts[label] += width
    if orientation == "horizontal":
        axis.set_xlabel("Share (%)")
        axis.set_xlim(0, 100)
    else:
        axis.set_ylabel("Share (%)")
        axis.set_ylim(0, 100)
        axis.tick_params(axis="x", rotation=45)


def _residual_axis_label(residual: str) -> str:
    return {
        "signed": "Signed residual",
        "absolute": "Absolute residual",
        "percent": "Percent residual",
    }[residual]


def _apply_y_scale(axis, y_transform: str) -> None:
    if y_transform == "pseudo_log":
        axis.set_yscale("asinh", linear_width=1)
        # Keep the asinh positions, but label the residual values themselves.
        # The default asinh locator prints powers of ten, which is misleading
        # for residuals that are still near the linear part of the scale.
        axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6))
        axis.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    else:
        axis.set_yscale("linear")


def _residual_frame(
    residuals, comparisons, methods, method_col, method_labels, residual
):
    selected = _normalise_flow_comparisons(comparisons)
    table = _as_residual_table(residuals, method_col)
    table = _filter_methods(table, methods, method_col, method_labels, "residuals")
    _require_columns(
        table, [method_col, "mpd_flow", "adj_flow", "benchmark_flow"], "residuals"
    )
    frames = [
        _one_comparison(table, comparison, method_col, method_labels)
        for comparison in selected
    ]
    long = _collapse_baseline(pd.concat(frames, ignore_index=True))
    long = _add_comparison_display(long, selected)
    value_column = {
        "signed": "difference",
        "absolute": "abs_difference",
        "percent": "pct_difference",
    }[residual]
    long["residual_type"] = residual
    long["value"] = long[value_column]
    return long


def _one_comparison(table, comparison, method_col, method_labels):
    spec = _flow_comparison_spec(comparison)
    data = table
    if comparison == "raw_vs_benchmark":
        keys = (
            ["origin", "destination"]
            if {"origin", "destination"}.issubset(table.columns)
            else ["mpd_flow", "benchmark_flow"]
        )
        data = table.drop_duplicates(keys, keep="first")
    x_name = _SERIES_COLUMNS[spec["x_series"]]
    y_name = _SERIES_COLUMNS[spec["y_series"]]
    x_flow = data[x_name].to_numpy(dtype=float)
    y_flow = data[y_name].to_numpy(dtype=float)
    difference = y_flow - x_flow
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = np.where(x_flow == 0, np.nan, 100 * difference / x_flow)
    if comparison == "raw_vs_benchmark":
        method = np.repeat(_RAW_BASELINE_ID, len(data))
        label = np.repeat(_RAW_BASELINE_LABEL, len(data))
    else:
        pairs = [
            _display_method(value, method_labels, comparison)
            for value in data[method_col]
        ]
        method = [item[0] for item in pairs]
        label = [item[1] for item in pairs]
    return pd.DataFrame(
        {
            "method": method,
            "method_label": label,
            "comparison": comparison,
            "comparison_label": spec["comparison_label"],
            "x_series": spec["x_series"],
            "y_series": spec["y_series"],
            "x_flow": x_flow,
            "y_flow": y_flow,
            "difference": difference,
            "abs_difference": np.abs(difference),
            "pct_difference": percent,
        }
    )


def _band_reference(source, comparisons, method_col, method_labels):
    frames = []
    for comparison in comparisons:
        spec = _flow_comparison_spec(comparison)
        data = source
        if comparison == "raw_vs_benchmark":
            data = source.drop_duplicates(["origin", "destination"], keep="first")
            label = _RAW_BASELINE_LABEL
            method = _RAW_BASELINE_ID
            residual = data["benchmark_flow"].to_numpy(dtype=float) - data[
                "mpd_flow"
            ].to_numpy(dtype=float)
            frames.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "method_label": label,
                        "comparison": comparison,
                        "comparison_label": spec["comparison_label"],
                        "residual": residual,
                    }
                )
            )
            continue
        x_name = _SERIES_COLUMNS[spec["x_series"]]
        y_name = _SERIES_COLUMNS[spec["y_series"]]
        residual = data[y_name].to_numpy(dtype=float) - data[x_name].to_numpy(
            dtype=float
        )
        labels = [
            _display_method(value, method_labels, comparison)
            for value in data[method_col]
        ]
        frames.append(
            pd.DataFrame(
                {
                    "method": [item[0] for item in labels],
                    "method_label": [item[1] for item in labels],
                    "comparison": comparison,
                    "comparison_label": spec["comparison_label"],
                    "residual": residual,
                }
            )
        )
    return _collapse_baseline(pd.concat(frames, ignore_index=True))


def _assign_severity(
    reference, source, band_method, sd_reference, quantile_reference, quantile_probs
):
    adjusted = source["benchmark_flow"].to_numpy(dtype=float) - source[
        "adj_flow"
    ].to_numpy(dtype=float)
    raw = source["benchmark_flow"].to_numpy(dtype=float) - source["mpd_flow"].to_numpy(
        dtype=float
    )
    adjustment = source["adj_flow"].to_numpy(dtype=float) - source["mpd_flow"].to_numpy(
        dtype=float
    )
    pools = {
        "selected": reference["residual"].to_numpy(dtype=float),
        "adjusted": adjusted,
        "pooled": np.concatenate([adjusted, raw, adjustment]),
    }
    scored = reference.copy()
    if band_method == "sd":
        deviation = _sample_sd(pools[sd_reference])
        if not np.isfinite(deviation) or deviation <= 0:
            deviation = 1.0
        score = np.abs(scored["residual"].to_numpy(dtype=float)) / deviation
        scored["residual_band"] = np.select(
            [score > 4, score > 3, score > 2],
            ["Greater than 4 SD", "3 to 4 SD", "2 to 3 SD"],
            default="Less than 2 SD",
        )
        scored.loc[~np.isfinite(score), "residual_band"] = pd.NA
        return list(_SD_BANDS), scored
    values = pools[quantile_reference]
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError(
            "`residuals` must contain at least one finite residual for quantile bands."
        )
    probs = _require_probs(quantile_probs)
    breaks = np.quantile(np.abs(values), probs)
    keep = np.concatenate([[True], np.diff(breaks) > 0])
    breaks = breaks[keep]
    probs = probs[keep]
    labels = _quantile_labels(probs)
    if len(breaks) == 0:
        scored["residual_band"] = "All residuals"
        return ["All residuals"], scored
    bands = pd.cut(
        np.abs(scored["residual"]),
        bins=np.concatenate([[-np.inf], breaks, [np.inf]]),
        labels=labels,
        include_lowest=True,
        right=True,
    )
    scored["residual_band"] = bands.astype(str)
    scored.loc[bands.isna(), "residual_band"] = pd.NA
    return labels, scored


def _band_shares(scored: pd.DataFrame, band_levels: list[str]) -> pd.DataFrame:
    counts = (
        scored.groupby(
            [
                "comparison_display",
                "comparison_display_label",
                "method_label",
                "residual_band",
            ],
            dropna=False,
            sort=False,
        )
        .size()
        .rename("n")
        .reset_index()
    )
    totals = counts.groupby(
        ["comparison_display", "comparison_display_label", "method_label"], sort=False
    )["n"].transform("sum")
    counts["share"] = 100 * counts["n"] / totals
    grid_rows = []
    methods = scored[
        ["comparison_display", "comparison_display_label", "method_label"]
    ].drop_duplicates()
    for record in methods.itertuples(index=False):
        for level in band_levels:
            grid_rows.append(
                {
                    "comparison_display": record.comparison_display,
                    "comparison_display_label": record.comparison_display_label,
                    "method_label": record.method_label,
                    "residual_band": level,
                }
            )
    grid = pd.DataFrame(grid_rows).merge(
        counts,
        how="left",
        on=[
            "comparison_display",
            "comparison_display_label",
            "method_label",
            "residual_band",
        ],
    )
    grid["n"] = grid["n"].fillna(0)
    grid["share"] = grid["share"].fillna(0)
    severe = band_levels[-1]
    scores = []
    for (display, label), part in grid.groupby(
        ["comparison_display_label", "method_label"], sort=False
    ):
        severe_share = float(part.loc[part["residual_band"].eq(severe), "share"].sum())
        mean_score = float(
            sum((index + 1) * share for index, share in enumerate(part["share"])) / 100
        )
        scores.append(
            {
                "comparison_display_label": display,
                "method_label": label,
                "severe_share": severe_share,
                "mean_band_score": mean_score,
            }
        )
    return grid.merge(
        pd.DataFrame(scores),
        on=["comparison_display_label", "method_label"],
        how="left",
    )


def _as_metric_table(metrics: Any, method_col: str) -> pd.DataFrame:
    if isinstance(metrics, pd.DataFrame):
        table = metrics.copy()
    elif isinstance(metrics, Mapping) and isinstance(
        metrics.get("summary"), pd.DataFrame
    ):
        table = metrics["summary"].copy()
    elif isinstance(metrics, Mapping) and {"mae", "rmse", "mape"}.issubset(metrics):
        table = pd.DataFrame([_scalar_items(metrics)])
    elif isinstance(metrics, Mapping):
        rows = []
        for name, item in metrics.items():
            if isinstance(item, Mapping) and isinstance(
                item.get("summary"), pd.DataFrame
            ):
                part = item["summary"].copy()
            elif isinstance(item, Mapping) and {"mae", "rmse", "mape"}.issubset(item):
                part = pd.DataFrame([_scalar_items(item)])
            else:
                raise ValueError(
                    "`metrics` must be a DataFrame, one overall result, "
                    "or a named mapping of validate_flow_overall() results."
                )
            if method_col not in part.columns or part[method_col].isna().all():
                part[method_col] = name
            rows.append(part)
        if not rows:
            raise ValueError(
                "`metrics` must be a DataFrame, one validate_flow_overall() result, "
                "or a named mapping of validate_flow_overall() results."
            )
        table = pd.concat(rows, ignore_index=True)
    else:
        raise ValueError(
            "`metrics` must be a DataFrame, one validate_flow_overall() result, "
            "or a named mapping of validate_flow_overall() results."
        )
    if method_col not in table.columns:
        table[method_col] = "method"
    return table


def _as_residual_table(residuals: Any, method_col: str) -> pd.DataFrame:
    if isinstance(residuals, pd.DataFrame):
        table = residuals.copy()
    elif isinstance(residuals, Mapping) and isinstance(
        residuals.get("data"), pd.DataFrame
    ):
        table = residuals["data"].copy()
    elif isinstance(residuals, Mapping):
        rows = []
        for name, item in residuals.items():
            if not isinstance(item, Mapping) or not isinstance(
                item.get("data"), pd.DataFrame
            ):
                raise ValueError(
                    "`residuals` must be a DataFrame, one residual result, "
                    "or a named mapping of validate_flow_residuals() results."
                )
            part = item["data"].copy()
            if method_col not in part.columns or part[method_col].isna().all():
                part[method_col] = name
            rows.append(part)
        if not rows:
            raise ValueError(
                "`residuals` must be a DataFrame, one residual result, "
                "or a named mapping of validate_flow_residuals() results."
            )
        table = pd.concat(rows, ignore_index=True)
    else:
        raise ValueError(
            "`residuals` must be a DataFrame, one validate_flow_residuals() result, "
            "or a named mapping of validate_flow_residuals() results."
        )
    if method_col not in table.columns:
        table[method_col] = "method"
    return table


def _as_summary_table(results: Any, method_col: str, arg: str) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        table = results.copy()
    elif isinstance(results, Mapping) and isinstance(
        results.get("summary"), pd.DataFrame
    ):
        table = results["summary"].copy()
    elif isinstance(results, Mapping):
        rows = []
        for name, item in results.items():
            if not isinstance(item, Mapping) or not isinstance(
                item.get("summary"), pd.DataFrame
            ):
                raise ValueError(
                    f"`{arg}` must be a DataFrame, one validation result, "
                    "or a named mapping of results."
                )
            part = item["summary"].copy()
            if method_col not in part.columns or part[method_col].isna().all():
                part[method_col] = name
            rows.append(part)
        if not rows:
            raise ValueError(
                f"`{arg}` must be a DataFrame, one validation result, "
                "or a named mapping of results."
            )
        table = pd.concat(rows, ignore_index=True)
    else:
        raise ValueError(
            f"`{arg}` must be a DataFrame, one validation result, "
            "or a named mapping of results."
        )
    if method_col not in table.columns:
        table[method_col] = "method"
    return table


def _as_map_table(results: Any, method_col: str) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        table = results.copy()
    elif isinstance(results, Mapping) and isinstance(
        results.get("map_data"), pd.DataFrame
    ):
        table = results["map_data"].copy()
    elif isinstance(results, Mapping):
        rows = []
        names = list(results)
        for index, item in enumerate(results.values()):
            if not isinstance(item, Mapping) or not isinstance(
                item.get("map_data"), pd.DataFrame
            ):
                raise ValueError(
                    "`structure_results` must be a DataFrame, one "
                    "residual-structure result, or a named mapping of results."
                )
            part = item["map_data"].copy()
            if method_col not in part.columns or part[method_col].isna().all():
                part[method_col] = names[index]
            rows.append(part)
        if not rows:
            raise ValueError(
                "`structure_results` must be a DataFrame, one "
                "residual-structure result, or a named mapping of results."
            )
        table = pd.concat(rows, ignore_index=True)
    else:
        raise ValueError(
            "`structure_results` must be a DataFrame, one "
            "validate_flow_residual_structure() result, or a named mapping of results."
        )
    if method_col not in table.columns:
        table[method_col] = "method"
    return table


def _ensure_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    if "comparison" in summary.columns:
        return summary
    residual_type = (
        summary["residual_type"].astype(str)
        if "residual_type" in summary.columns
        else pd.Series("adjusted", index=summary.index)
    )
    summary["comparison"] = np.select(
        [residual_type.eq("mpd"), residual_type.eq("adjustment")],
        ["raw_vs_benchmark", "raw_vs_adjusted"],
        default="adjusted_vs_benchmark",
    )
    return summary


def _filter_methods(data, methods, method_col, method_labels, arg):
    if methods is None:
        return data.copy()
    _require_columns(data, [method_col], arg)
    labels = [
        _display_method(value, method_labels, "adjusted_vs_benchmark")[1]
        for value in data[method_col]
    ]
    keep = data[method_col].astype(str).isin(list(methods)) | pd.Series(
        labels, index=data.index
    ).isin(list(methods))
    out = data.loc[keep].copy()
    if out.empty:
        raise ValueError(
            f"`methods` did not match any method identifiers or labels in `{arg}`."
        )
    return out


def _display_method(method, method_labels, comparison) -> tuple[str, str]:
    if comparison == "raw_vs_benchmark":
        return _RAW_BASELINE_ID, _RAW_BASELINE_LABEL
    text = "method" if pd.isna(method) else str(method)
    if method_labels is not None and text in method_labels:
        return text, str(method_labels[text])
    return text, text


def _collapse_baseline(data: pd.DataFrame) -> pd.DataFrame:
    if "comparison" not in data.columns or "method_label" not in data.columns:
        return data.copy()
    normalised = data["method_label"].map(_normalise_text)
    baseline = normalised.eq(_normalise_text(_RAW_BASELINE_LABEL))
    drop = baseline & data["comparison"].ne("raw_vs_benchmark")
    kept = data.loc[~drop].copy()
    if "metric" in kept.columns:
        keys = ["comparison", "method_label", "metric"]
    elif "comparison_distribution" in kept.columns:
        keys = [
            "comparison",
            "method_label",
            "reference_distribution",
            "comparison_distribution",
        ]
    else:
        return kept
    return kept.drop_duplicates(keys, keep="first")


def _add_comparison_display(data: pd.DataFrame, comparisons: list[str]) -> pd.DataFrame:
    data = data.copy()
    data["comparison_display"] = data["comparison"].astype(str)
    data["comparison_display_label"] = data["comparison_label"].astype(str)
    if {"adjusted_vs_benchmark", "raw_vs_benchmark"}.issubset(comparisons):
        benchmark_rows = data["comparison"].isin(
            ["adjusted_vs_benchmark", "raw_vs_benchmark"]
        )
        data.loc[benchmark_rows, "comparison_display"] = "benchmark_comparison"
        data.loc[benchmark_rows, "comparison_display_label"] = _BENCHMARK_DISPLAY_LABEL
    return data


def _method_levels(data, value_col, sort, axis, summary="mean") -> list[str]:
    labels = list(dict.fromkeys(data["method_label"].astype(str))) if len(data) else []
    baseline = [label for label in labels if _is_baseline(label)]
    others = [label for label in labels if label not in baseline]
    if sort != "none" and value_col in data.columns:
        working = data.loc[~data["method_label"].map(_is_baseline)].copy()
        if summary == "median":
            scores = working.groupby("method_label", sort=False)[value_col].median()
        else:
            scores = working.groupby("method_label", sort=False)[value_col].mean()
        ranked = scores.reset_index()
        ranked["missing"] = ~np.isfinite(ranked[value_col].to_numpy(dtype=float))
        ranked = ranked.sort_values(
            ["missing", value_col, "method_label"],
            ascending=[True, sort == "ascending", True],
        )
        others = [label for label in ranked["method_label"] if label in others]
    ordered = [*others, *baseline]
    if axis == "y":
        ordered = list(reversed(ordered))
    return ordered


def _within_metric_relative(plot_data: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, metric_data in plot_data.groupby("metric", sort=False):
        metric_data = metric_data.copy()
        finite = metric_data.loc[np.isfinite(metric_data["value"]), "value"]
        if finite.empty:
            metric_data["relative_error"] = np.nan
        else:
            low, high = float(finite.min()), float(finite.max())
            span = high - low
            if np.isfinite(span) and span > 0:
                metric_data["relative_error"] = (metric_data["value"] - low) / span
            else:
                metric_data["relative_error"] = 0.0
            metric_data.loc[~np.isfinite(metric_data["value"]), "relative_error"] = (
                np.nan
            )
        frames.append(metric_data)
    return pd.concat(frames, ignore_index=True)


def _relative_bands(relative, breaks, labels):
    # ``relative`` is a 0–1 within-metric score. R multiplies by 100 before
    # cutting it into the percentage breaks.
    score = (pd.Series(relative, dtype=float) * 100).clip(breaks[0], breaks[-1])
    bands = pd.cut(score, bins=breaks, labels=labels, include_lowest=True, right=True)
    return bands.astype(object).where(bands.notna(), None)


def _mirror_jsd(plot_data: pd.DataFrame) -> pd.DataFrame:
    extra = plot_data.loc[~plot_data["mirrored"]].copy()
    extra["reference_distribution"], extra["comparison_distribution"] = (
        extra["comparison_distribution"],
        extra["reference_distribution"],
    )
    extra["mirrored"] = True
    combined = pd.concat([plot_data, extra], ignore_index=True)
    return combined.drop_duplicates(
        ["method_label", "reference_distribution", "comparison_distribution"],
        keep="first",
    )


def _thin_groups(data: pd.DataFrame, max_points, columns: list[str]) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    parts = []
    for _, group in data.groupby(columns, sort=False, dropna=False):
        parts.append(_thin_points(group, max_points))
    return pd.concat(parts, ignore_index=True) if parts else data.iloc[0:0].copy()


def _thin_points(data: pd.DataFrame, max_points) -> pd.DataFrame:
    if max_points is None or not np.isfinite(max_points):
        return data.copy()
    limit = int(max_points)
    if limit <= 0:
        return data.iloc[0:0].copy()
    if len(data) <= limit:
        return data.copy()
    indexes = np.unique(np.round(np.linspace(0, len(data) - 1, limit)).astype(int))
    return data.iloc[indexes].copy()


def _sample_sd(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < 2:
        return np.nan
    return float(np.std(finite, ddof=1))


def _symmetric_limits(values: pd.Series, quantile: float) -> tuple[float, float]:
    _require_unit_interval(quantile, "difference_quantile", closed=True)
    finite = np.abs(values.to_numpy(dtype=float))
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return (-1.0, 1.0)
    limit = float(np.quantile(finite, quantile))
    if not np.isfinite(limit) or limit == 0:
        limit = float(np.max(finite)) if len(finite) else 1.0
    if limit == 0:
        limit = 1.0
    return (-limit, limit)


def _difference_limits(limits) -> tuple[float, float]:
    values = np.asarray(list(limits), dtype=float)
    if (
        values.shape != (2,)
        or not np.all(np.isfinite(values))
        or values[0] >= values[1]
    ):
        raise ValueError(
            "`difference_limits` must be a finite numeric vector of length 2 "
            "with the lower limit first."
        )
    return float(values[0]), float(values[1])


def _require_relative_breaks(breaks) -> np.ndarray:
    try:
        values = np.asarray(list(breaks), dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "`relative_error_breaks` must increase and cover 0 to 100."
        ) from error
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.all(np.isfinite(values))
        or np.any(np.diff(values) <= 0)
        or float(np.min(values)) > 0
        or float(np.max(values)) < 100
    ):
        raise ValueError("`relative_error_breaks` must increase and cover 0 to 100.")
    return values


def _range_labels(breaks: np.ndarray) -> list[str]:
    lower = breaks[:-1].astype(float).copy()
    upper = breaks[1:].astype(float).copy()
    if np.all(np.abs(breaks - np.round(breaks)) < np.sqrt(np.finfo(float).eps)):
        lower = np.round(lower).astype(int)
        upper = np.round(upper).astype(int)
        lower = lower.copy()
        lower[1:] = lower[1:] + 1
    return [f"{left}-{right}" for left, right in zip(lower, upper, strict=True)]


def _require_probs(probs) -> np.ndarray:
    try:
        values = np.asarray(list(probs), dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "`quantile_probs` must be strictly increasing and inside (0, 1)."
        ) from error
    if (
        values.ndim != 1
        or len(values) == 0
        or not np.all(np.isfinite(values))
        or np.any(values <= 0)
        or np.any(values >= 1)
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError(
            "`quantile_probs` must be strictly increasing and inside (0, 1)."
        )
    return values


def _quantile_labels(probs: np.ndarray) -> list[str]:
    names = [f"P{int(round(prob * 100))}" for prob in probs]
    labels = [f"<= {names[0]}"]
    labels.extend(
        f"{left} to {right}" for left, right in zip(names, names[1:], strict=False)
    )
    labels.append(f"> {names[-1]}")
    return labels


def _normalise_measures(measures) -> list[str]:
    if (
        isinstance(measures, str)
        or not isinstance(measures, Sequence)
        or len(measures) == 0
    ):
        raise ValueError("`error_measures` must be a non-empty character vector.")
    if not all(isinstance(item, str) and item for item in measures):
        raise ValueError("`error_measures` must be a non-empty character vector.")
    return [_METRIC_ALIASES.get(item, item) for item in measures]


def _resolve_sort_metric(sort_metric, available: Sequence[str]) -> str:
    if sort_metric is None:
        return available[0]
    if not isinstance(sort_metric, str):
        raise ValueError("`sort_metric` must be a single character value.")
    resolved = _METRIC_ALIASES.get(sort_metric, sort_metric)
    if resolved not in available:
        raise ValueError(f"`sort_metric` must be one of: {', '.join(available)}.")
    return resolved


def _metric_label(value: float) -> str:
    if not np.isfinite(value):
        return ""
    absolute = abs(value)
    if absolute >= 1e6:
        return f"{value / 1e6:.1f}m"
    if absolute >= 1e3:
        return f"{value / 1e3:.1f}k"
    if absolute >= 100:
        return f"{value:.0f}"
    if absolute >= 10:
        return f"{value:.1f}"
    if absolute >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _expand_palette(palette: list[str], count: int) -> list[str]:
    if count <= 0 or len(palette) == 0:
        raise ValueError("`palette` must contain at least one colour.")
    if len(palette) == 1:
        return palette * count
    if len(palette) == count:
        return list(palette)
    cmap = LinearSegmentedColormap.from_list("validation", palette, N=count)
    return [to_hex(cmap(index / max(count - 1, 1))) for index in range(count)]


def _colour_map(labels: list[str], palette: Sequence[str] | None) -> dict[str, str]:
    colours = _expand_palette(
        list(_CATEGORICAL if palette is None else palette), max(len(labels), 1)
    )
    return {label: colours[index % len(colours)] for index, label in enumerate(labels)}


def _diverging_cmap(white_band: float):
    half = white_band / 2
    left = 0.5 - half
    right = 0.5 + half
    return LinearSegmentedColormap.from_list(
        "signed-difference",
        [
            (0.0, "#0000ff"),
            (max(left, 0.0), "#dbe7ff"),
            (0.5, "#ffffff"),
            (min(right, 1.0), "#ffd7d1"),
            (1.0, "#fa8775"),
        ],
    )


def _dark_text(colour: str) -> bool:
    text = to_hex(colour).removeprefix("#")
    channels = [int(text[index : index + 2], 16) for index in (0, 2, 4)]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return luminance < 140


def _jitter(count: int, width: float) -> np.ndarray:
    if count == 0:
        return np.array([])
    rng = np.random.default_rng(0)
    return rng.uniform(-width, width, count)


def _load_geopandas():
    try:
        import geopandas as geopandas
    except ImportError as error:
        raise ImportError(
            "This plotting function requires GeoPandas. Install the plot extra "
            "with `uv sync --extra plot` or `pip install 'debiaspy[plot]'`."
        ) from error
    return geopandas


def _require_geodata(value, geopandas, name: str):
    if value is None or not isinstance(value, geopandas.GeoDataFrame):
        raise ValueError(f"`{name}` must be a GeoDataFrame with a geometry column.")
    if "geometry" not in value.columns:
        raise ValueError(f"`{name}` must be a GeoDataFrame with a geometry column.")
    return value


def _scalar_items(result: Mapping[str, Any]) -> dict[str, Any]:
    row = {}
    for key, value in result.items():
        if isinstance(value, (pd.DataFrame, Mapping, list, tuple)):
            continue
        if value is None or np.isscalar(value):
            row[key] = value
    return row


def _finite_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number


def _require_columns(data: pd.DataFrame, columns: Sequence[str], arg: str) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"`{arg}` must contain: {', '.join(missing)}.")


def _match_option(value, choices: Sequence[str], name: str) -> str:
    if value not in choices:
        raise ValueError(f"`{name}` must be one of: {', '.join(choices)}.")
    return value


def _require_bool(value, name: str) -> None:
    if not isinstance(value, (bool, np.bool_)) or bool(pd.isna(value)):
        raise ValueError(f"`{name}` must be `TRUE` or `FALSE`.")


def _whole_number(value, name: str, positive: bool = True) -> int:
    if isinstance(value, bool) or not isinstance(
        value, (int, np.integer, float, np.floating)
    ):
        raise ValueError(_whole_number_message(name, positive))
    if not np.isfinite(value) or float(value) != int(value):
        raise ValueError(_whole_number_message(name, positive))
    number = int(value)
    if positive and number < 1:
        raise ValueError(_whole_number_message(name, positive))
    if not positive and number < 0:
        raise ValueError(_whole_number_message(name, positive))
    return number


def _whole_number_message(name: str, positive: bool) -> str:
    if name == "facet_ncol":
        return "`facet_ncol` must be `None` or a positive whole number."
    if name == "value_digits":
        return "`value_digits` must be a single non-negative whole number."
    article = "positive" if positive else "non-negative"
    return f"`{name}` must be a single {article} whole number."


def _require_non_negative(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, np.integer, float, np.floating)
    ):
        raise ValueError(f"`{name}` must be a single non-negative finite number.")
    if not np.isfinite(value) or float(value) < 0:
        raise ValueError(f"`{name}` must be a single non-negative finite number.")
    return float(value)


def _require_unit_interval(value, name: str, closed: bool) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, np.integer, float, np.floating)
    ):
        raise ValueError(_interval_message(name, closed))
    if (
        not np.isfinite(value)
        or float(value) < 0
        or float(value) > 1
        or (not closed and float(value) >= 1)
    ):
        raise ValueError(_interval_message(name, closed))
    return float(value)


def _interval_message(name: str, closed: bool) -> str:
    if name == "white_band":
        return "`white_band` must be a single finite number in the interval [0, 1)."
    if closed:
        return f"`{name}` must be a single finite number in the interval [0, 1]."
    return f"`{name}` must be a single finite number in the interval [0, 1)."


def _require_probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, np.integer, float, np.floating)
    ):
        raise ValueError(f"`{name}` must be a number between 0 and 1, or `None`.")
    if not np.isfinite(value) or float(value) < 0 or float(value) > 1:
        raise ValueError(f"`{name}` must be a number between 0 and 1, or `None`.")
    return float(value)


def _normalise_text(value: object) -> str:
    return " ".join(str(value).split())


def _is_baseline(label: object) -> bool:
    return _normalise_text(label) == _normalise_text(_RAW_BASELINE_LABEL)
