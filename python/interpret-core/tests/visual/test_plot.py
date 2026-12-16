# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

from interpret.visual.plot import plot_line
from interpret.visual.plot import plot_density


def test_plot_line_bounds_smoke():
    data_dict = {
        "names": ["a", "b", "c"],
        "scores": [1, 2, 3],
        "upper_bounds": [1.5, 2.5, 3.5],
        "lower_bounds": [0.5, 1.5, 2.5],
    }
    figure = plot_line(data_dict)
    assert figure.data[0].name == "Lower Bound"


def test_plot_density_large_numbers():
    """
    Test that density plots handle large numbers correctly using the new number formatting
    """
    data_dict = {
        "scores": [1.0, 1.0],
        "names": [9e13, 1e14, 1e15],  # 1e15 value will trigger new formatting
    }

    figure = plot_density(data_dict)

    # The x-axis tick text should show ranges using our new formatting
    assert "90T - 100T" in figure.layout.xaxis.ticktext[0]
    assert "100T - 1.00e+15" in figure.layout.xaxis.ticktext[1]


def test_plot_horizontal_bar_multiclass_range_is_scalar_and_stacks_sides():
    from interpret.visual.plot import plot_horizontal_bar

    # contributions [1, 2, -3] per row: relative stacking spans -3..3
    data_dict = {
        "names": ["f1", "f2", "f3"],
        "scores": [[1.0, 2.0, -3.0], [0.5, -1.0, 0.25]],
        "meta": {"label_names": ["c0", "c1", "c2"]},
        "extra": {"scores": [[0.1, 0.2, 0.3]], "names": ["Intercept"]},
    }
    figure = plot_horizontal_bar(data_dict, multiclass=True)
    assert figure.layout.xaxis.range == (-3.0, 3.0)
    assert figure.layout.barmode == "relative"
