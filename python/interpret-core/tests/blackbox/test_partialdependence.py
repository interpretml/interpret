# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import numpy as np
import pandas as pd
from interpret.blackbox import PartialDependence
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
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
    # The default ICE draw stays at 10 when the dataset is larger.
    assert age["background_scores"].shape[0] == 10
    assert size["background_scores"].shape[0] == 10


def _ice_curves(model, X, feature_idx, grid):
    curves = []
    for row_idx in range(X.shape[0]):
        varied = np.repeat(X[row_idx : row_idx + 1], len(grid), axis=0)
        varied[:, feature_idx] = grid
        curves.append(model.predict(varied))
    return np.vstack(curves)


def test_partial_dependence_with_fewer_rows_than_ice_samples():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 2))
    y = X[:, 0] * 2.0 - X[:, 1]
    model = LinearRegression().fit(X, y)

    explanation = PartialDependence(
        model, X, feature_types=["continuous", "continuous"]
    ).explain_global()

    for feature_idx in range(X.shape[1]):
        data = explanation.data(feature_idx)
        grid = np.asarray(data["names"])
        curves = _ice_curves(model, X, feature_idx, grid)
        # The plotted average uses every row. Only the background lines are limited.
        np.testing.assert_allclose(data["scores"], curves.mean(axis=0))
        background = np.asarray(data["background_scores"])
        assert background.shape == curves.shape
        for line in background:
            assert any(np.allclose(line, curve) for curve in curves)


def test_partial_dependence_with_one_row():
    X = np.array([[1.5, -0.25]])
    y = np.array([3.0])
    model = LinearRegression().fit(X, y)

    explanation = PartialDependence(
        model, X, feature_types=["continuous", "continuous"]
    ).explain_global()

    background = explanation.data(0)["background_scores"]
    assert background.shape[0] == 1
