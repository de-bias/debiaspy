"""LISA map plots. GeoPandas is an optional extra."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure
from shapely.geometry import box

from debiaspy import validate_flow_plot_lisa_map, validate_flow_residual_structure

geopandas = pytest.importorskip("geopandas")


def _flows():
    benchmark = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "B", "C", "C"],
            "destination": ["B", "C", "A", "C", "A", "B"],
            "flow": [80, 45, 30, 70, 55, 35],
        }
    )
    adjusted = pd.DataFrame(
        {
            "origin": benchmark["origin"],
            "destination": benchmark["destination"],
            "flow": [100, 35, 20, 90, 60, 25],
            "flow_adj": [88, 42, 26, 76, 56, 31],
        }
    )
    return adjusted, benchmark


def _boundaries():
    frame = geopandas.GeoDataFrame(
        {
            "area": ["A", "B", "C", "D"],
            "geometry": [
                box(0, 0, 1, 1),
                box(1, 0, 2, 1),
                box(2, 0, 3, 1),
                box(3, 0, 4, 1),
            ],
        },
        crs="EPSG:4326",
    )
    return frame


def _structure():
    adjusted, benchmark = _flows()
    neighbors = pd.DataFrame(
        {"area": ["A", "B", "B", "C"], "neighbor": ["B", "A", "C", "B"]}
    )
    return validate_flow_residual_structure(
        adjusted,
        benchmark,
        method_name="method_a",
        area_neighbors=neighbors,
        local_moran=True,
        local_moran_nsim=19,
        local_moran_seed=123,
        local_moran_p_adjust="none",
    )


def test_geopandas_is_not_imported_by_the_plot_module():
    import debiaspy.plot_validation as plots

    assert "geopandas" not in plots.__dict__


def test_lisa_map_draws_clusters_and_keeps_unmatched_boundaries():
    result = _structure()
    boundaries = _boundaries()
    figure = validate_flow_plot_lisa_map(result, boundaries)
    assert isinstance(figure, Figure)
    plotted = figure.debiaspy_plot_data
    assert set(plotted["area"]) == {"A", "B", "C"}
    assert "D" not in set(plotted["area"])
    assert set(plotted["lisa_cluster"]).issubset(
        {
            "high-high",
            "low-low",
            "high-low",
            "low-high",
            "not significant",
            "no neighbours",
            "undefined",
        }
    )
    base_colour = figure.axes[0].collections[0].get_facecolors()[0]
    assert base_colour[0] == pytest.approx(0xF3 / 255, abs=0.02)
    assert len(figure.axes[0].collections) >= 2
    plt.close(figure)


def test_lisa_threshold_and_missing_join_and_reprojection():
    result = _structure()
    boundaries = _boundaries()
    masked = validate_flow_plot_lisa_map(result, boundaries, p_value_threshold=0)
    clusters = set(masked.debiaspy_plot_data["lisa_cluster"])
    assert clusters <= {"not significant", "no neighbours", "undefined"}
    with pytest.raises(ValueError, match="do not share any area"):
        validate_flow_plot_lisa_map(
            result, boundaries.assign(area=["W", "X", "Y", "Z"])
        )
    with pytest.raises(ValueError, match="GeoDataFrame"):
        validate_flow_plot_lisa_map(result, boundaries.drop(columns="geometry"))
    outline = geopandas.GeoDataFrame(
        {"geometry": [box(-1000, -1000, 1000, 1000)]}, crs="EPSG:3857"
    )
    figure = validate_flow_plot_lisa_map(result, boundaries, outline_boundaries=outline)
    left, right = figure.axes[0].get_xlim()
    assert right - left < 20
    plt.close(masked)
    plt.close(figure)
