# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import numpy as np
import pandas as pd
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


def test_partial_dependence_invalid_params():
    # num_points=0 silently produced an explanation with empty scores, and a
    # negative or NaN std_coef silently produced inverted or NaN bounds.
    import pytest
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(0)
    X = rng.random((50, 2)) * 10
    y = X[:, 0] * 2 + X[:, 1]
    model = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)

    for kwargs in [
        {"num_points": 0},
        {"num_points": -3},
        {"num_points": 2.5},
        {"std_coef": -1.0},
        {"std_coef": float("nan")},
        {"std_coef": float("inf")},
    ]:
        with pytest.raises(ValueError, match="num_points|std_coef"):
            PartialDependence(model, X, **kwargs)
