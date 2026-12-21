# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

from unittest.mock import patch

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from interpret.visual.plot import plot_bar, plot_density, plot_line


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


def test_plot_bar_multiclass_without_upper_bounds():
    scores = np.array(
        [[0.1, -0.2, 0.1], [-0.3, 0.4, -0.1], [0.2, -0.2, 0.0]], dtype=np.float64
    )
    data_dict = {
        "names": ["cat_a", "cat_b", "cat_c"],
        "scores": scores,
        "upper_bounds": None,
        "lower_bounds": None,
        "meta": {"label_names": ["class_0", "class_1", "class_2"]},
    }
    figure = plot_bar(data_dict, title="Categorical term")
    assert len(figure.data) == 3
    for i, trace in enumerate(figure.data):
        assert trace.name == f"class_{i}"
        assert np.allclose(trace.y, scores[:, i])
        assert trace.error_y.array is None

    # When upper_bounds is present, error bars are still attached per class.
    data_with_bounds = {**data_dict, "upper_bounds": scores + 0.05}
    figure_with_bounds = plot_bar(data_with_bounds, title="Categorical term")
    for trace in figure_with_bounds.data:
        assert trace.error_y.visible is True
        assert np.allclose(trace.error_y.array, 0.05)


def test_ebm_explain_global_without_standard_deviations():
    ebm = ExplainableBoostingClassifier()
    ebm.n_features_in_ = 1
    ebm.classes_ = np.array(["a", "b", "c"])
    ebm.feature_names_in_ = ["color"]
    ebm.feature_types_in_ = ["nominal"]
    ebm.term_names_ = ["color"]
    ebm.term_features_ = [(0,)]
    ebm.bins_ = [[{"red": 1, "blue": 2}]]
    # Bins include missing (0), two categories (1, 2), and unseen (3)
    ebm.term_scores_ = [
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.2, -0.1, -0.1],
                [-0.2, 0.1, 0.1],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    ]
    ebm.bin_weights_ = [np.array([0.0, 10.0, 15.0, 0.0], dtype=np.float64)]
    ebm.histogram_weights_ = [np.array([0.0, 10.0, 15.0, 0.0], dtype=np.float64)]
    ebm.standard_deviations_ = None
    ebm.intercept_ = np.zeros(3, dtype=np.float64)

    with patch(
        "interpret.glassbox._ebm.Native.get_native_singleton", return_value=None
    ):
        explanation = ebm.explain_global()

    term_data = explanation.data(0)
    assert term_data["upper_bounds"] is None
    assert term_data["lower_bounds"] is None
    figure = explanation.visualize(0)
    assert len(figure.data) == 4  # 3 class bar traces + 1 density trace
