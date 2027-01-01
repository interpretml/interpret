# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import numpy as np

from ..core.base import GlobalExplainer, BaseExplanation
from ..utils._clean_x import preclean_X
from ..utils._explanation import gen_global_selector, gen_name_from_class
from ..utils._unify_data import unify_data
from ..utils._unify_predict import determine_classes, unify_predict_fn


def _unique_grid_points(values):
    unique_points = np.unique(values)
    unique_points.sort()
    return unique_points


def _percentile_grid_points(values, num_points=10):
    percentiles = np.linspace(0, 100, num=num_points)
    return np.percentile(values, percentiles)


# def _equal_spaced_grid_points(values, num_points=10):
#     grid_points = np.linspace(min(values), max(values), num=num_points)
#     return grid_points


def _gen_pdp(
    X,
    predict_fn,
    col_idx,
    feature_type,
    num_points=10,
    std_coef=1.0,
    num_ice_samples=10,
):
    X_col = X[:, col_idx]
    if feature_type == "continuous":
        # X can be an object array if other features are categorical strings
        X_col = X_col.astype(np.float64)
        # Only the grid and density use observed values. Predict on every row.
        observed = X_col[~np.isnan(X_col)]
        if observed.size == 0:
            msg = f"Feature {col_idx} contains only missing values"
            raise ValueError(msg)
    else:
        observed = X_col

    num_uniq_vals = len(np.unique(observed))
    if feature_type in ("nominal", "ordinal") or num_uniq_vals <= num_points:
        grid_points = _unique_grid_points(observed)
        values, counts = np.unique(observed, return_counts=True)
    else:
        grid_points = _percentile_grid_points(observed, num_points=num_points)
        counts, values = np.histogram(observed, bins="doane")

    X_mut = X.copy()
    ice_lines = np.zeros((X.shape[0], grid_points.shape[0]))
    for idx, grid_point in enumerate(grid_points):
        X_mut[:, col_idx] = grid_point
        ice_lines[:, idx] = predict_fn(X_mut)
    mean = np.mean(ice_lines, axis=0)
    std = np.std(ice_lines, axis=0)

    ice_lines = ice_lines[
        np.random.choice(ice_lines.shape[0], num_ice_samples, replace=False), :
    ]

    return {
        "type": "univariate",
        "names": grid_points,
        "scores": mean,
        # TODO: can we get rid of this column of X?
        "values": X_col,
        "density": {"names": values, "scores": counts},
        # NOTE: We can take either bounds or background values, picked one.
        "upper_bounds": mean + std * std_coef,
        "lower_bounds": mean - std * std_coef,
        "background_scores": ice_lines,
    }, num_uniq_vals


class PartialDependence(GlobalExplainer):
    """Partial dependence plots as defined in Friedman's paper on
    "Greedy function approximation: a gradient boosting machine".

    Friedman, Jerome H. "Greedy function approximation: a gradient boosting machine."
    Annals of statistics (2001): 1189-1232.
    """

    def __init__(
        self,
        model,
        data,
        feature_names=None,
        feature_types=None,
        num_points=10,
        std_coef=1.0,
    ):
        """Initializes class.

        Args:
            model: model or prediction function of model (predict_proba for classification or predict for regression)
            data: Data used to initialize PartialDependence. Continuous features
                may contain missing values if the model accepts them. Only observed
                values are used to compute grid points and density.
            feature_names: List of feature names.
            feature_types: List of feature types.
            num_points: Number of grid points for the x axis.
            std_coef: Co-efficient for standard deviation.
        """

        data, n_samples = preclean_X(data, feature_names, feature_types)

        predict_fn, n_classes, _ = determine_classes(model, data, n_samples)
        if n_classes >= 3:
            msg = "Multiclass partial dependence is not supported. Only binary classification and regression models are accepted."
            raise ValueError(msg)
        predict_fn = unify_predict_fn(predict_fn, data, 1 if n_classes == 2 else -1)

        data, self.feature_names_in_, self.feature_types_in_ = unify_data(
            data, n_samples, feature_names, feature_types, missing_data_allowed=True
        )

        # Check before the float conversion so a category named "nan" is not
        # mistaken for a missing value. unify_data uses NaN even in object arrays.
        for col_idx, feature_type in enumerate(self.feature_types_in_):
            if feature_type != "continuous":
                col = data[:, col_idx]
                if np.not_equal(col, col).any():
                    msg = "Only continuous features can contain missing values"
                    raise ValueError(msg)

        # Fortran ordered float data is faster since we go by columns, so use that
        try:
            data = data.astype(np.float64, order="F", copy=False)
        except ValueError:
            # nominal features can hold strings, which cannot be converted to floats
            data = np.asfortranarray(data)

        pdps = []
        unique_val_counts = np.zeros(len(self.feature_names_in_), dtype=np.int64)
        for col_idx, _feature in enumerate(self.feature_names_in_):
            feature_type = self.feature_types_in_[col_idx]
            pdp, unique_val_counts[col_idx] = _gen_pdp(
                data,
                predict_fn,
                col_idx,
                feature_type,
                num_points=num_points,
                std_coef=std_coef,
            )
            pdps.append(pdp)

        # TODO: we can probably extract the data in pdps_ to be less opaque
        # to this class and construct the JSONable data later
        self.pdps_ = pdps
        self.unique_val_counts_ = unique_val_counts

    def explain_global(self, name=None):
        """Provides approximate global explanation for blackbox model.

        Args:
            name: User-defined explanation name.

        Returns:
            An explanation object, visualizes dependence plots.
        """
        if name is None:
            name = gen_name_from_class(self)

        data_dicts = []
        feature_list = []
        density_list = []
        for col_idx, _feature in enumerate(self.feature_names_in_):
            pdp = self.pdps_[col_idx]
            feature_dict = {
                "feature_values": pdp["values"],
                "scores": pdp["scores"],
                "upper_bounds": pdp["upper_bounds"],
                "lower_bounds": pdp["lower_bounds"],
            }
            feature_list.append(feature_dict)
            density_list.append(pdp["density"])
            data_dicts.append(pdp)

        internal_obj = {
            "overall": None,
            "specific": data_dicts,
            "mli": [
                {"explanation_type": "pdp", "value": {"feature_list": feature_list}},
                {"explanation_type": "density", "value": {"density": density_list}},
            ],
        }

        selector = gen_global_selector(
            len(self.feature_names_in_),
            self.feature_names_in_,
            self.feature_types_in_,
            self.unique_val_counts_,
            None,
        )

        return PDPExplanation(
            "global",
            internal_obj,
            feature_names=self.feature_names_in_,
            feature_types=self.feature_types_in_,
            name=name,
            selector=selector,
        )


class PDPExplanation(BaseExplanation):
    """Visualizes explanation as a partial dependence plot."""

    explanation_type = None

    def __init__(
        self,
        explanation_type,
        internal_obj,
        feature_names=None,
        feature_types=None,
        name=None,
        selector=None,
    ):
        """Initializes class.

        Args:
            explanation_type:  Type of explanation.
            internal_obj: A jsonable object that backs the explanation.
            feature_names: List of feature names.
            feature_types: List of feature types.
            name: User-defined name of explanation.
            selector: A dict with "columns" and "data" keys whose entries correspond to explanation entries.
        """
        self.explanation_type = explanation_type
        self._internal_obj = internal_obj
        self.feature_names = feature_names
        self.feature_types = feature_types
        self.name = name
        self.selector = selector

    def data(self, key=None):
        """Provides specific explanation data.

        Args:
            key: A number/string that references a specific data item.
        Returns:
            A serializable dictionary.
        """
        if key is None:
            return self._internal_obj["overall"]
        return self._internal_obj["specific"][key]

    def visualize(self, key=None):
        """Provides interactive visualizations.

        Args:
            key: Either a scalar or list
                that indexes the internal object for sub-plotting.
                If an overall visualization is requested, pass None.

        Returns:
            A Plotly figure.
        """
        from ..visual.plot import plot_bar, plot_line

        data_dict = self.data(key)
        if data_dict is None:
            return None

        feature_type = self.feature_types[key]
        feature_name = self.feature_names[key]
        if feature_type == "continuous":
            figure = plot_line(data_dict, title=feature_name)
        elif feature_type in ("nominal", "ordinal"):
            figure = plot_bar(data_dict, title=feature_name)
        else:
            msg = f"Feature type '{feature_type}' is not supported for visualization. Expected 'continuous', 'nominal', or 'ordinal'."
            raise ValueError(msg)

        figure["layout"]["yaxis1"].update(title="Average Response")
        return figure
