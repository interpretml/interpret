# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import importlib
import sys

import numpy as np
import pytest
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)
from sklearn.exceptions import NotFittedError


def _continuous_data_with_missing(n_samples, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = np.nan_to_num(X[:, 0] * X[:, 1]) + np.nan_to_num(X[:, 2])
    return X, y


@pytest.mark.parametrize("classification", [False, True])
def test_to_hist_gradient_boosting(classification):
    X, y = _continuous_data_with_missing(300, 0)
    ebm_class = (
        ExplainableBoostingClassifier
        if classification
        else ExplainableBoostingRegressor
    )
    ebm = ebm_class(max_bins=32, max_interaction_bins=8, interactions=[(0, 1)])
    ebm.fit(X, np.where(y > 0, "yes", "no") if classification else y)
    if classification:
        # fit sorts the labels, so this checks that the EBM's class order is kept
        ebm.reorder_classes(["yes", "no"])
    model = ebm.to_hist_gradient_boosting()

    X_test, _ = _continuous_data_with_missing(200, 1)
    # values on the main and pair cuts and infinities test the bin edges
    main_cuts = ebm.bins_[0][0]
    pair_cuts = ebm.bins_[1][1]
    X_test[: len(main_cuts), 0] = main_cuts
    X_test[: len(pair_cuts), 1] = pair_cuts
    X_test[-2:, 2] = [-np.inf, np.inf]

    if classification:
        np.testing.assert_allclose(
            model.decision_function(X_test),
            ebm.decision_function(X_test),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_array_equal(model.predict(X_test), ebm.predict(X_test))
    else:
        np.testing.assert_allclose(
            model.predict(X_test), ebm.predict(X_test), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("interactions", [0, [(0, 1)]])
def test_to_hist_gradient_boosting_shap(interactions):
    shap = pytest.importorskip("shap")

    X, y = _continuous_data_with_missing(300, 0)
    # a correlated pair leaves whole regions of the pair tensor empty
    X[:, 1] = X[:, 0] + 0.1 * X[:, 1]
    ebm = ExplainableBoostingRegressor(
        max_bins=32, max_interaction_bins=8, interactions=interactions
    )
    # tiny weights test the count scaling, and a power of two keeps it exact
    ebm.fit(X, y, sample_weight=np.full(len(y), 2.0**-10))
    X_test, _ = _continuous_data_with_missing(100, 1)

    explainer = shap.TreeExplainer(ebm.to_hist_gradient_boosting())
    shap_values = explainer.shap_values(X_test)

    # local accuracy
    np.testing.assert_allclose(
        shap_values.sum(axis=1) + explainer.expected_value, ebm.predict(X_test)
    )
    if interactions == 0:
        # an additive model's SHAP values are its centered term contributions
        np.testing.assert_allclose(shap_values, ebm.eval_terms(X_test), atol=1e-12)


def test_to_hist_gradient_boosting_unsupported():
    X, y = _continuous_data_with_missing(100, 0)

    ebm = ExplainableBoostingClassifier(interactions=0)
    ebm.fit(X, np.digitize(y, [-0.5, 0.5]))
    with pytest.raises(NotImplementedError, match="link"):
        ebm.to_hist_gradient_boosting()

    ebm = ExplainableBoostingRegressor(
        feature_types=["nominal", "continuous", "continuous"], interactions=0
    )
    ebm.fit(X, y)
    with pytest.raises(NotImplementedError, match="continuous"):
        ebm.to_hist_gradient_boosting()


def test_to_hist_gradient_boosting_not_fitted():
    with pytest.raises(NotFittedError):
        ExplainableBoostingRegressor().to_hist_gradient_boosting()


def test_to_hist_gradient_boosting_without_sklearn(monkeypatch):
    module = "interpret.glassbox._ebm_core._hist_gradient_boosting"
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", None)
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(ImportError, match="scikit-learn is required"):
        importlib.import_module(module)
