import debiaspy


def test_package_imports() -> None:
    assert debiaspy.__version__ == "0.0.0"
    assert callable(debiaspy.adjust_raking_ratio)
    assert callable(debiaspy.measure_bias)
    assert callable(debiaspy.measure_bias_distribution)
    assert callable(debiaspy.validate_bias_residual_structure)
    assert callable(debiaspy.debiaspy_example_data)
    assert "debiaspy_example_data" in debiaspy.__all__
