"""Behaviour of the validation plotting functions."""

import inspect

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from debiaspy import (
    validate_flow_distribution,
    validate_flow_overall,
    validate_flow_plot_distribution,
    validate_flow_plot_distribution_pairwise,
    validate_flow_plot_metrics,
    validate_flow_plot_residual_bands,
    validate_flow_plot_residuals,
    validate_flow_plot_scatter,
    validate_flow_plot_structure,
    validate_flow_residual_structure,
    validate_flow_residuals,
)

MPL_SNAPSHOT = None


def setup_module():
    global MPL_SNAPSHOT
    MPL_SNAPSHOT = mpl.rcParams.copy()


def teardown_module():
    mpl.rcParams.update(MPL_SNAPSHOT)


def _flows():
    benchmark = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "B", "C", "C"],
            "destination": ["B", "C", "A", "C", "A", "B"],
            "flow": [80, 45, 30, 70, 55, 35],
        }
    )
    method_a = pd.DataFrame(
        {
            "origin": benchmark["origin"],
            "destination": benchmark["destination"],
            "flow": [100, 35, 20, 90, 60, 25],
            "flow_adj": [88, 42, 26, 76, 56, 31],
        }
    )
    method_b = method_a.copy()
    method_b["flow_adj"] = [94, 39, 22, 83, 58, 28]
    return benchmark, method_a, method_b


def _results():
    benchmark, method_a, method_b = _flows()
    residuals = {
        "method_a": validate_flow_residuals(
            method_a, benchmark, method_name="method_a"
        ),
        "method_b": validate_flow_residuals(
            method_b, benchmark, method_name="method_b"
        ),
    }
    overall = {
        "method_a": validate_flow_overall(
            method_a,
            benchmark,
            method_name="method_a",
            comparisons="all",
            return_joined=False,
        ),
        "method_b": validate_flow_overall(
            method_b,
            benchmark,
            method_name="method_b",
            comparisons="all",
            return_joined=False,
        ),
    }
    distributions = {
        "method_a": validate_flow_distribution(
            method_a,
            benchmark,
            comparisons="all",
            weight_by="benchmark_origin_total",
            method_name="method_a",
        ),
        "method_b": validate_flow_distribution(
            method_b,
            benchmark,
            comparisons="all",
            weight_by="benchmark_origin_total",
            method_name="method_b",
        ),
    }
    neighbors = pd.DataFrame(
        {"area": ["A", "B", "B", "C"], "neighbor": ["B", "A", "C", "B"]}
    )
    structure = {
        "method_a": validate_flow_residual_structure(
            method_a,
            benchmark,
            method_name="method_a",
            area_neighbors=neighbors,
            local_moran=False,
        ),
        "method_b": validate_flow_residual_structure(
            method_b,
            benchmark,
            method_name="method_b",
            area_neighbors=neighbors,
            local_moran=False,
        ),
    }
    return residuals, overall, distributions, structure


def _assert_paper_style(figure: Figure):
    assert figure.axes
    assert figure.axes[0].spines["bottom"].get_linewidth() == pytest.approx(0.75)
    assert mpl.rcParams["axes.linewidth"] == pytest.approx(
        MPL_SNAPSHOT["axes.linewidth"]
    )
    assert mpl.rcParams["font.size"] == MPL_SNAPSHOT["font.size"]


def test_metric_plot_uses_overall_results_and_restores_style():
    _, overall, _, _ = _results()
    original = overall["method_a"]["summary"].copy()
    figure = validate_flow_plot_metrics(overall, comparisons="all")
    assert isinstance(figure, Figure)
    _assert_paper_style(figure)
    plotted = figure.debiaspy_plot_data
    assert set(plotted["metric"]) == {"mae", "rmse", "mape"}
    assert set(plotted["method_label"]) >= {
        "method_a",
        "method_b",
        "Unadjusted raw MPD",
    }
    raw = plotted.loc[plotted["comparison"].eq("raw_vs_benchmark")]
    assert set(raw["method_label"]) == {"Unadjusted raw MPD"}
    pd.testing.assert_frame_equal(overall["method_a"]["summary"], original)
    plt_close(figure)


def test_metric_aliases_breaks_and_exclusive_arguments():
    _, overall, _, _ = _results()
    labelled = validate_flow_plot_metrics(
        overall,
        error_measures=("MAE", "Root mean squared error"),
        methods=("method_a",),
        comparisons="adjusted_vs_benchmark",
    )
    assert set(labelled.debiaspy_plot_data["metric"]) == {"mae", "rmse"}
    custom = validate_flow_plot_metrics(
        overall,
        comparisons="adjusted_vs_benchmark",
        relative_error_breaks=(0, 50, 100),
    )
    assert set(custom.debiaspy_plot_data["relative_error_band"].dropna()) <= {
        "0-50",
        "51-100",
    }
    full = validate_flow_plot_metrics(overall, comparisons="all")
    worst = full.debiaspy_plot_data
    worst = worst.loc[
        worst["method_label"].eq("Unadjusted raw MPD") & worst["metric"].eq("mae"),
        "relative_error_band",
    ].iloc[0]
    assert worst == "91-100"
    with pytest.raises(
        ValueError, match="Use only one of `error_measures` or `metric_cols`"
    ):
        validate_flow_plot_metrics(
            overall, error_measures=("mae",), metric_cols=("rmse",)
        )
    with pytest.raises(ValueError, match="relative_error_breaks"):
        validate_flow_plot_metrics(overall, relative_error_breaks=(0, 100, 50))
    plt_close(labelled)
    plt_close(custom)
    plt_close(full)


def test_residual_signs_asinh_scale_and_identity():
    residuals, _, _, _ = _results()
    figure = validate_flow_plot_residuals(residuals)
    plotted = figure.debiaspy_plot_data
    method_a = plotted.loc[plotted["method_label"].eq("method_a"), "difference"]
    expected = np.array(
        [80 - 88, 45 - 42, 30 - 26, 70 - 76, 55 - 56, 35 - 31], dtype=float
    )
    assert np.allclose(np.sort(method_a), np.sort(expected))
    assert figure.axes[0].get_yscale() == "asinh"
    identity = validate_flow_plot_residuals(residuals, y_transform="identity")
    assert identity.axes[0].get_yscale() == "linear"
    _assert_paper_style(figure)
    before = residuals["method_a"]["data"].copy()
    validate_flow_plot_residuals(residuals, max_points=1)
    pd.testing.assert_frame_equal(residuals["method_a"]["data"], before)
    plt_close(figure)
    plt_close(identity)


def test_scatter_records_signed_difference_and_limits():
    residuals, _, _, _ = _results()
    figure = validate_flow_plot_scatter(
        residuals, difference_limits=(-20, 20), white_band=0.1, facet_ncol=2
    )
    plotted = figure.debiaspy_plot_data
    assert np.allclose(
        plotted["difference"], plotted["y_flow"] - plotted["x_flow"], equal_nan=True
    )
    assert set(plotted["difference_limit_low"]) == {-20}
    with pytest.raises(ValueError, match="facet_ncol"):
        validate_flow_plot_scatter(residuals, facet_ncol=0)
    with pytest.raises(ValueError, match="white_band"):
        validate_flow_plot_scatter(residuals, white_band=1)
    plt_close(figure)


def test_residual_bands_cover_every_method_and_sum_to_100():
    residuals, _, _, _ = _results()
    figure = validate_flow_plot_residual_bands(residuals, orientation="horizontal")
    shares = figure.debiaspy_plot_data
    totals = shares.groupby("method_label")["share"].sum()
    assert np.allclose(totals, 100)
    assert "Less than 2 SD" in set(shares["residual_band"])
    quantiles = validate_flow_plot_residual_bands(residuals, band_method="quantile")
    assert any(
        str(label).startswith("<=")
        for label in quantiles.debiaspy_plot_data["residual_band"]
    )
    with pytest.raises(ValueError, match="quantile_probs"):
        validate_flow_plot_residual_bands(
            residuals, band_method="quantile", quantile_probs=(0.9, 0.1)
        )
    plt_close(figure)
    plt_close(quantiles)


def test_distribution_and_pairwise_plots_use_summary_values():
    _, _, distributions, _ = _results()
    figure = validate_flow_plot_distribution(
        distributions, metric="jsd", value="mean", comparisons="all"
    )
    plotted = figure.debiaspy_plot_data
    summary = distributions["method_a"]["summary"]
    expected = float(
        summary.loc[summary["comparison"].eq("adjusted_vs_benchmark"), "jsd_mean"].iloc[
            0
        ]
    )
    actual = plotted.loc[
        plotted["method_label"].eq("method_a")
        & plotted["comparison"].eq("adjusted_vs_benchmark"),
        "divergence",
    ].iloc[0]
    assert actual == pytest.approx(expected)
    pairwise = validate_flow_plot_distribution_pairwise(
        distributions, plot_type="heatmap", comparisons="all", mirror_jsd=True
    )
    heatmap = pairwise.debiaspy_plot_data
    mirrored = heatmap.loc[heatmap["mirrored"]]
    assert not mirrored.empty
    directional = validate_flow_plot_distribution_pairwise(
        distributions,
        metric="kl",
        plot_type="heatmap",
        comparisons="all",
        mirror_jsd=True,
    )
    assert not directional.debiaspy_plot_data["mirrored"].any()
    only_adjusted = {
        name: {
            "summary": result["summary"]
            .loc[result["summary"]["comparison"].eq("adjusted_vs_benchmark")]
            .copy()
        }
        for name, result in distributions.items()
    }
    with pytest.raises(ValueError, match="requested comparison"):
        validate_flow_plot_distribution(only_adjusted, comparisons="raw_vs_adjusted")
    plt_close(figure)
    plt_close(pairwise)
    plt_close(directional)


def test_structure_plot_labels_diagnostics_and_rejects_bad_options():
    _, _, _, structure = _results()
    figure = validate_flow_plot_structure(structure, value_digits=2, near_zero_band=0.1)
    plotted = figure.debiaspy_plot_data
    assert set(plotted["metric"]) == {
        "pearson_residual_benchmark_flow",
        "moran_i",
        "pearson_residual_covariate",
    }
    summary = structure["method_a"]["summary"].iloc[0]
    value = plotted.loc[
        plotted["method_label"].eq("method_a") & plotted["metric"].eq("moran_i"),
        "value",
    ].iloc[0]
    assert value == pytest.approx(summary["moran_i"])
    texts = [text.get_text() for axis in figure.axes for text in axis.texts]
    assert any(text == f"{summary['moran_i']:.2f}" for text in texts)
    hidden = validate_flow_plot_structure(
        structure, show_value_labels=False, near_zero_band=None
    )
    assert len(hidden.axes[0].texts) == 0
    with pytest.raises(ValueError, match="near_zero_band"):
        validate_flow_plot_structure(structure, near_zero_band=-0.1)
    with pytest.raises(ValueError, match="show_value_labels"):
        validate_flow_plot_structure(structure, show_value_labels="yes")
    with pytest.raises(ValueError, match="value_digits"):
        validate_flow_plot_structure(structure, value_digits=1.5)
    plt_close(figure)
    plt_close(hidden)


def test_unknown_options_missing_methods_and_signature_defaults():
    residuals, overall, _, _ = _results()
    signature = inspect.signature(validate_flow_plot_residuals)
    assert signature.parameters["y_transform"].default == "pseudo_log"
    assert signature.parameters["residual"].default == "signed"
    assert inspect.signature(validate_flow_plot_metrics).parameters[
        "error_measures"
    ].default == ("mae", "rmse", "mape")
    with pytest.raises(ValueError, match="y_transform"):
        validate_flow_plot_residuals(residuals, y_transform="log")
    with pytest.raises(ValueError, match="methods"):
        validate_flow_plot_metrics(overall, methods=("missing-method",))
    with pytest.raises(ValueError, match="comparisons"):
        validate_flow_plot_residuals(residuals, comparisons="not_a_comparison")


def plt_close(figure: Figure) -> None:
    plt.close(figure)
