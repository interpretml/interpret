# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

from itertools import count

import numpy as np

try:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )
except ImportError as e:
    msg = (
        "scikit-learn is required for to_hist_gradient_boosting. "
        "Install it with: pip install scikit-learn"
    )
    raise ImportError(msg) from e
from sklearn.ensemble._hist_gradient_boosting.common import (
    PREDICTOR_RECORD_DTYPE,
    X_BITSET_INNER_DTYPE,
)
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor


def _make_nodes(scores, weights, features, cuts):
    """Encode one term as a binary tree in the HistGradientBoosting node format.

    The tree splits on the missing bin and the bin cuts of each feature in turn,
    so it has one leaf per tensor cell. Leaf counts follow the bin weights.
    """
    # Move the missing bin from the front to the back of each dimension and drop
    # the unseen bin, which numeric data cannot reach. NaN then goes right at
    # every split, and the last split on each feature (x <= inf) separates the
    # numbers from NaN.
    order = np.ix_(*(np.r_[1 : n - 1, 0] for n in scores.shape))
    scores = scores[order]
    weights = weights[order]
    # EBM bins include their lower cut, so x < cut goes left.
    thresholds = [np.append(np.nextafter(c, -np.inf), np.inf) for c in cuts]

    # Counts are uint32 and TreeSHAP divides by them. Scale the weights by a
    # power of two, which keeps the ratios of integer weights exact, and give
    # empty cells a count of 1 so that no count is zero.
    scale = 2.0 ** np.floor(np.log2(2**31 / weights.sum()))

    nodes = np.zeros(2 * scores.size - 1, PREDICTOR_RECORD_DTYPE)
    ids = count()

    def grow(scores, weights, thresh, dim, depth):
        if len(scores) == 1:
            # one bin left on this feature, so continue with the next feature
            scores, weights, dim = scores[0], weights[0], dim + 1
            if dim < len(features):
                thresh = thresholds[dim]

        idx = next(ids)
        node = nodes[idx]
        node["depth"] = depth
        if dim == len(features):
            node["value"] = scores
            node["count"] = max(round(weights * scale), 1)
            node["is_leaf"] = True
        else:
            mid = len(scores) // 2
            left = grow(scores[:mid], weights[:mid], thresh[: mid - 1], dim, depth + 1)
            right = grow(scores[mid:], weights[mid:], thresh[mid:], dim, depth + 1)
            node["feature_idx"] = features[dim]
            node["num_threshold"] = thresh[mid - 1]
            node["left"] = left
            node["right"] = right
            node["count"] = nodes[left]["count"] + nodes[right]["count"]
        return idx

    grow(scores, weights, thresholds[0], 0, 0)
    return nodes


def to_hist_gradient_boosting(ebm):
    if any(t != "continuous" for t in ebm.feature_types_in_):
        msg = "Only EBMs with continuous features can be converted for now."
        raise NotImplementedError(msg)

    if ebm.link_ == "identity":
        model = HistGradientBoostingRegressor(max_iter=1)
        y = [0.0, 0.0]
    elif ebm.link_ == "logit":
        model = HistGradientBoostingClassifier(max_iter=1)
        y = ebm.classes_
    else:
        msg = f"EBMs with the {ebm.link_!r} link cannot be converted for now."
        raise NotImplementedError(msg)

    # Fitting on a placeholder dataset sets up the estimator state that predict
    # needs. Its trees and baseline are then replaced with the EBM terms.
    model.fit(np.zeros((len(y), len(ebm.feature_names_in_))), y)

    no_categories = np.empty((0, 8), X_BITSET_INNER_DTYPE)
    predictors = []
    for features, scores, weights in zip(
        ebm.term_features_, ebm.term_scores_, ebm.bin_weights_, strict=True
    ):
        # pairs and higher order terms can use coarser bins than mains
        cuts = [
            ebm.bins_[i][min(len(ebm.bins_[i]), len(features)) - 1] for i in features
        ]
        nodes = _make_nodes(scores, weights, features, cuts)
        predictors.append([TreePredictor(nodes, no_categories, no_categories)])

    model._predictors = predictors
    model._baseline_prediction = np.full_like(
        model._baseline_prediction, ebm.intercept_
    )
    if ebm.link_ == "logit":
        # fit sorted the labels, but reorder_classes may have changed the EBM's order
        model.classes_ = ebm.classes_
    return model
