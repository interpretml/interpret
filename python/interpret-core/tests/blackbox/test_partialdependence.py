# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import numpy as np
import pandas as pd
import pytest
from interpret.blackbox import PartialDependence
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def test_partial_dependence_with_string_categories():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame(
        {
            "age": rng.choice(["20-29", "30-39", "40-49"], n),
            "size": rng.normal(size=n),
        }
    )
    y = ((X["age"] == "30-39") ^ (X["size"] > 0)).astype(int)
    model = make_pipeline(
        ColumnTransformer(
            [("onehot", OneHotEncoder(), ["age"])], remainder="passthrough"
        ),
        LogisticRegression(),
    ).fit(X, y)

    explanation = PartialDependence(model, X).explain_global()

    age = explanation.data(0)
    assert list(age["names"]) == ["20-29", "30-39", "40-49"]
    expected = [
        model.predict_proba(X.assign(age=value))[:, 1].mean() for value in age["names"]
    ]
    np.testing.assert_allclose(age["scores"], expected)

    size = explanation.data(1)
    assert np.asarray(size["names"]).dtype == np.float64
    expected = [
        model.predict_proba(X.assign(size=value))[:, 1].mean()
        for value in size["names"]
    ]
    np.testing.assert_allclose(size["scores"], expected)


def test_partial_dependence_with_missing_continuous_value():
    X = np.arange(100, dtype=float).reshape(50, 2)
    X[0, 0] = np.nan

    def predict(data):
        return np.nan_to_num(data).sum(axis=1)

    explainer = PartialDependence(predict, X)
    explanation = explainer.explain_global()
    feature = explanation.data(0)

    observed = X[1:, 0]
    grid = np.linspace(2, 98, 10)
    counts, edges = np.histogram(observed, bins="doane")
    np.testing.assert_allclose(feature["names"], grid)
    np.testing.assert_array_equal(feature["density"]["scores"], counts)
    np.testing.assert_allclose(feature["density"]["names"], edges)
    np.testing.assert_array_equal(feature["values"], X[:, 0])
    np.testing.assert_array_equal(explainer.unique_val_counts_, [49, 50])
    # All rows still contribute to predictions, including the row with a NaN.
    np.testing.assert_allclose(feature["scores"], grid + X[:, 1].mean())


def test_partial_dependence_counts_only_observed_grid_points():
    X = np.tile([1.0, 2.0, np.nan], 4).reshape(-1, 1)
    explainer = PartialDependence(lambda a: np.nan_to_num(a[:, 0]), X, num_points=2)
    feature = explainer.explain_global().data(0)

    np.testing.assert_array_equal(feature["names"], [1, 2])
    np.testing.assert_array_equal(feature["density"]["names"], [1, 2])
    np.testing.assert_array_equal(feature["density"]["scores"], [4, 4])


@pytest.mark.parametrize(
    ("values", "feature_type"),
    [([np.nan] * 12, "continuous"), (["a", "b", np.nan] * 4, "nominal")],
)
def test_partial_dependence_rejects_unsupported_missing_values(values, feature_type):
    X = np.array(values, dtype=object).reshape(-1, 1)
    with pytest.raises(ValueError, match="missing"):
        PartialDependence(lambda a: np.zeros(len(a)), X, feature_types=[feature_type])
