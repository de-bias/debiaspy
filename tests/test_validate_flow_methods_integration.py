"""Exercise multi-method workflows with the real single-output validators."""

from numbers import Real

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import debiaspy

WRAPPERS = [
    (
        "validate_flow_overall_methods",
        "validate_flow_overall",
        {"comparisons": "all", "drop_zeros": False, "return_joined": False},
        {"comparisons": "raw_vs_benchmark", "return_joined": True},
    ),
    (
        "validate_flow_residual_methods",
        "validate_flow_residuals",
        {"top_n": 10},
        {"top_n": 2},
    ),
    (
        "validate_flow_distribution_methods",
        "validate_flow_distribution",
        {
            "comparisons": "all",
            "weight_by": "benchmark_origin_total",
            "return_origin_level": True,
            "return_od_level": False,
        },
        {"weight_by": "none", "epsilon": 1e-6, "return_od_level": True},
    ),
    (
        "validate_flow_residual_structure_methods",
        "validate_flow_residual_structure",
        {"comparison": "adjusted_vs_benchmark"},
        {
            "comparison": "raw_vs_adjusted",
            "spatial_role": "destination",
            "residual_aggregation": "sum",
        },
    ),
]


@pytest.fixture
def inputs():
    raw = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "B"],
            "destination": ["X", "Y", "X", "Y"],
            "flow": [0, 10, 20, 30],
        }
    )
    benchmark = raw.assign(flow=[0, 12, 18, 35])
    # Start without raw flows, as when reading adjusted estimates from a file.
    keys = raw[["origin", "destination"]]
    outputs = {
        "method_b": keys.assign(flow_adj=[2, 8, 21, 40]),
        "method_a": keys.assign(flow_adj=[0, 11, 19, 33]),
    }
    return raw, benchmark, outputs


def _assert_result_equal(actual, expected):
    if isinstance(expected, pd.DataFrame):
        assert_frame_equal(actual, expected)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_result_equal(actual[key], expected[key])
    elif isinstance(expected, Real):
        assert actual == pytest.approx(expected, nan_ok=True)
    else:
        assert actual == expected


@pytest.mark.parametrize("wrapper,core,defaults,overrides", WRAPPERS)
@pytest.mark.parametrize("variant", ["default", "custom_columns", "missing_values"])
def test_prepared_methods_match_real_individual_calls(
    inputs, wrapper, core, defaults, overrides, variant
):
    raw, benchmark, outputs = inputs
    prepared = debiaspy.validate_flow_prepare_outputs(outputs, raw)
    options = {}
    if variant == "custom_columns":
        prepared = {
            method: table.rename(columns={"flow": "raw", "flow_adj": "corrected"})
            for method, table in prepared.items()
        }
        benchmark = benchmark.rename(columns={"flow": "bench"})
        options = {
            **overrides,
            "flow_col_mpd": "raw",
            "flow_col_adj": "corrected",
            "flow_col_bench": "bench",
        }
    elif variant == "missing_values":
        prepared["method_b"].loc[1, "flow_adj"] = float("nan")
    originals = {key: table.copy(deep=True) for key, table in prepared.items()}
    benchmark_original = benchmark.copy(deep=True)

    actual = getattr(debiaspy, wrapper)(prepared, benchmark, **options)

    assert list(actual) == ["method_b", "method_a"]
    for method, table in prepared.items():
        expected = getattr(debiaspy, core)(
            table, benchmark, method_name=method, **{**defaults, **options}
        )
        _assert_result_equal(actual[method], expected)
        assert_frame_equal(table, originals[method])
    assert_frame_equal(benchmark, benchmark_original)


def test_overall_wrapper_defaults_keep_zeros_and_calculate_expected_errors(inputs):
    raw, benchmark, outputs = inputs
    prepared = debiaspy.validate_flow_prepare_outputs(outputs, raw)
    results = debiaspy.validate_flow_overall_methods(prepared, benchmark)
    for method, expected_mae in [("method_b", 3.5), ("method_a", 1.0)]:
        result = results[method]
        assert "data" not in result
        row = result["summary"].set_index("comparison").loc["adjusted_vs_benchmark"]
        assert row["n"] == 4
        assert row["mae"] == expected_mae
        assert row["method"] == method


@pytest.mark.parametrize("role", ["origin", "destination"])
def test_preparation_margins_and_real_validation_form_a_complete_workflow(inputs, role):
    raw, benchmark, outputs = inputs
    prepared = debiaspy.validate_flow_prepare_outputs(outputs, raw)
    margins = debiaspy.validate_flow_margins(prepared, benchmark, role=role)
    results = debiaspy.validate_flow_residual_methods(
        margins["adjusted_outputs"], margins["benchmark"]
    )
    # method_a totals: origins [11, 52] vs [12, 53], destinations [19, 44]
    # vs [18, 47]. Residuals are benchmark minus adjusted.
    expected = [1, 1] if role == "origin" else [-1, 3]
    assert results["method_a"]["data"]["residual_adj_benchmark"].tolist() == expected
    overall = debiaspy.validate_flow_overall_methods(
        margins["adjusted_outputs"], margins["benchmark"]
    )
    for method in prepared:
        row = (
            overall[method]["summary"]
            .set_index("comparison")
            .loc["adjusted_vs_benchmark"]
        )
        assert row["n"] == 2


def test_structure_selection_runs_real_seeded_spatial_and_covariate_diagnostics(inputs):
    raw, benchmark, outputs = inputs
    prepared = debiaspy.validate_flow_prepare_outputs(outputs, raw)
    prepared = {
        method: table.assign(origin=list("ABCD")) for method, table in prepared.items()
    }
    benchmark = benchmark.assign(origin=list("ABCD"))
    options = {
        "area_neighbors": pd.DataFrame(
            {"area": list("ABCD"), "neighbor": list("BCDA")}
        ),
        "local_moran": True,
        "local_moran_nsim": 19,
        "local_moran_seed": 123,
        "covariate_df": pd.DataFrame(
            {"area": list("ABCD"), "income": [10, 20, 30, 40]}
        ),
        "covariate_col": "income",
    }
    first = debiaspy.validate_flow_residual_structure_methods(
        prepared, benchmark, methods=["method_a"], **options
    )
    second = debiaspy.validate_flow_residual_structure_methods(
        prepared, benchmark, methods=["method_a"], **options
    )
    assert list(first) == ["method_a"]
    _assert_result_equal(first, second)
    expected = debiaspy.validate_flow_residual_structure(
        prepared["method_a"], benchmark, method_name="method_a", **options
    )
    _assert_result_equal(first["method_a"], expected)
    assert first["method_a"]["local_moran"]["p_value"].notna().all()
    assert first["method_a"]["covariate_correlation"].loc[0, "n"] == 4


@pytest.mark.parametrize("wrapper,core,defaults,overrides", WRAPPERS)
def test_real_validator_errors_identify_the_failing_method(
    inputs, wrapper, core, defaults, overrides
):
    raw, benchmark, outputs = inputs
    prepared = debiaspy.validate_flow_prepare_outputs(outputs, raw)
    prepared["method_a"] = prepared["method_a"].drop(columns="flow_adj")
    with pytest.raises(ValueError, match="method_a.*flow_adj") as caught:
        getattr(debiaspy, wrapper)(prepared, benchmark)
    assert isinstance(caught.value.__cause__, ValueError)
