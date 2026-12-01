from __future__ import annotations

from dataclasses import replace
from itertools import combinations_with_replacement
from math import comb
from typing import Any, Sequence

import numpy as np

from pythonore.payoff_ir.exec_numpy import NumpyExecutionEnv, execute_numpy
from pythonore.payoff_ir.ir import PayoffModuleIR


def _path_vector(value: Any, n_paths: int, name: str) -> np.ndarray:
    try:
        values = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"AMC {name} must be numeric") from exc
    if values.ndim == 0:
        return np.full(n_paths, float(values), dtype=float)
    if values.shape != (n_paths,):
        raise ValueError(f"AMC {name} must be scalar or have shape ({n_paths},)")
    return values


def _polynomial_powers(n_features: int, order: int) -> np.ndarray:
    if n_features == 0:
        return np.empty((1, 0), dtype=np.int64)
    powers: list[tuple[int, ...]] = [(0,) * n_features]
    for degree in range(1, order + 1):
        for indexes in combinations_with_replacement(range(n_features), degree):
            exponent = [0] * n_features
            for index in indexes:
                exponent[index] += 1
            powers.append(tuple(exponent))
    return np.asarray(powers, dtype=np.int64).reshape((-1, n_features))


def _design_matrix(features: np.ndarray, powers: np.ndarray) -> np.ndarray:
    if features.shape[1] == 0:
        return np.ones((features.shape[0], 1), dtype=float)
    return np.column_stack(
        [np.prod(np.power(features, exponent), axis=1) for exponent in powers]
    )


class LSMCContinuation:
    """Polynomial least-squares estimator for AMC continuation surfaces.

    ``__call__`` preserves the payoff-IR callback API, fitting and predicting
    on its supplied paths. ``fit_predict`` accepts disjoint training and
    prediction paths for out-of-sample portfolio AMC. In either case, the
    caller constructs the realized target and controls any backward date order.
    """

    def __init__(
        self,
        regression_order: int = 2,
        *,
        ridge: float = 0.0,
        max_basis_terms: int = 512,
        min_training_paths: int = 2,
    ) -> None:
        if regression_order < 0:
            raise ValueError("regression_order must be non-negative")
        if ridge < 0.0 or not np.isfinite(ridge):
            raise ValueError("ridge must be finite and non-negative")
        if max_basis_terms < 1:
            raise ValueError("max_basis_terms must be positive")
        if min_training_paths < 2:
            raise ValueError("min_training_paths must be at least two")
        self.regression_order = int(regression_order)
        self.ridge = float(ridge)
        self.max_basis_terms = int(max_basis_terms)
        self.min_training_paths = int(min_training_paths)
        self._fit_diagnostics: list[dict[str, Any]] = []

    @property
    def diagnostics(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self._fit_diagnostics)

    def __call__(
        self,
        label: str,
        value: Any,
        features: Sequence[Any],
        when: Any,
        n_paths: int,
    ) -> np.ndarray:
        n_paths = int(n_paths)
        if n_paths <= 0:
            raise ValueError("n_paths must be positive")
        return self.fit_predict(
            label,
            value,
            features,
            features,
            when,
            n_training_paths=n_paths,
            n_prediction_paths=n_paths,
        )

    def fit_predict(
        self,
        label: str,
        value: Any,
        training_features: Sequence[Any],
        prediction_features: Sequence[Any],
        when: Any,
        *,
        n_training_paths: int,
        n_prediction_paths: int,
    ) -> np.ndarray:
        """Fit on training paths and evaluate the surface on separate paths."""
        n_training_paths = int(n_training_paths)
        n_prediction_paths = int(n_prediction_paths)
        if n_training_paths <= 0 or n_prediction_paths <= 0:
            raise ValueError("training and prediction path counts must be positive")
        targets = _path_vector(value, n_training_paths, "continuation target")
        train_columns = [
            _path_vector(feature, n_training_paths, f"training feature {index}")
            for index, feature in enumerate(training_features)
        ]
        prediction_columns = [
            _path_vector(feature, n_prediction_paths, f"prediction feature {index}")
            for index, feature in enumerate(prediction_features)
        ]
        if len(train_columns) != len(prediction_columns):
            raise ValueError("training and prediction features must have matching dimensions")
        train_matrix = (
            np.column_stack(train_columns)
            if train_columns
            else np.empty((n_training_paths, 0), dtype=float)
        )
        prediction_matrix = (
            np.column_stack(prediction_columns)
            if prediction_columns
            else np.empty((n_prediction_paths, 0), dtype=float)
        )
        valid = np.isfinite(targets)
        if train_matrix.shape[1]:
            valid &= np.all(np.isfinite(train_matrix), axis=1)
        valid_count = int(np.count_nonzero(valid))

        if valid_count < self.min_training_paths:
            finite_targets = targets[valid]
            fallback_value = float(np.mean(finite_targets)) if finite_targets.size else 0.0
            fallback = np.full(n_prediction_paths, fallback_value, dtype=float)
            diagnostics = {
                "label": str(label),
                "when": repr(when),
                "path_count": n_prediction_paths,
                "prediction_path_count": n_prediction_paths,
                "training_path_count": valid_count,
                "feature_count": int(train_matrix.shape[1]),
                "regression_order": 0,
                "basis_terms": 0,
                "rank": 0,
                "rmse": None,
                "fallback": "too_few_finite_training_paths",
            }
            self._fit_diagnostics.append(diagnostics)
            return fallback

        x_train = train_matrix[valid]
        y_train = targets[valid]
        feature_count = train_matrix.shape[1]
        means = np.mean(x_train, axis=0) if feature_count else np.empty(0)
        scales = np.std(x_train, axis=0) if feature_count else np.empty(0)
        scales = np.where(scales > 1.0e-12, scales, 1.0)
        train_scaled = (train_matrix - means) / scales if feature_count else train_matrix
        prediction_scaled = (
            (prediction_matrix - means) / scales if feature_count else prediction_matrix
        )
        x_train_scaled = train_scaled[valid]

        used_order = self.regression_order
        while used_order > 0 and (
            comb(feature_count + used_order, used_order) > self.max_basis_terms
            or comb(feature_count + used_order, used_order) > valid_count
        ):
            used_order -= 1
        powers = _polynomial_powers(feature_count, used_order)
        design_train = _design_matrix(x_train_scaled, powers)
        design_prediction = _design_matrix(prediction_scaled, powers)

        if self.ridge > 0.0 and design_train.shape[1] > 1:
            gram = design_train.T @ design_train
            penalty = np.eye(gram.shape[0], dtype=float) * self.ridge
            penalty[0, 0] = 0.0
            coefficients = np.linalg.solve(
                gram + penalty, design_train.T @ y_train
            )
            rank = int(np.linalg.matrix_rank(design_train))
        else:
            coefficients, _, rank, _ = np.linalg.lstsq(
                design_train, y_train, rcond=None
            )
            rank = int(rank)

        fitted_train = design_train @ coefficients
        predictions = design_prediction @ coefficients
        invalid_features = (
            ~np.all(np.isfinite(prediction_matrix), axis=1)
            if feature_count
            else np.zeros(n_prediction_paths, dtype=bool)
        )
        predictions[invalid_features] = float(np.mean(y_train))
        rmse = float(np.sqrt(np.mean(np.square(y_train - fitted_train))))
        self._fit_diagnostics.append(
            {
                "label": str(label),
                "when": repr(when),
                "path_count": n_prediction_paths,
                "prediction_path_count": n_prediction_paths,
                "training_path_count": valid_count,
                "feature_count": int(feature_count),
                "regression_order": int(used_order),
                "basis_terms": int(design_train.shape[1]),
                "rank": rank,
                "rmse": rmse,
                "fallback": None,
            }
        )
        return predictions


def execute_amc(
    module: PayoffModuleIR,
    env: NumpyExecutionEnv,
    *,
    continuation: Any = None,
    regression_order: int = 2,
    ridge: float = 0.0,
):
    """Execute payoff IR with a generic LSMC continuation hook.

    An explicit callback wins, followed by ``env.continuation``. If neither is
    supplied, continuation nodes use :class:`LSMCContinuation`. The payoff IR
    still defines the product and its continuation targets/features; this
    function supplies the generic regression step for any such product.
    """
    callback = continuation if continuation is not None else env.continuation
    if callback is None:
        callback = LSMCContinuation(regression_order, ridge=ridge)

    amc_env = replace(env, continuation=callback)
    result = execute_numpy(module, amc_env)
    metadata = {**result.metadata, "backend": "numpy_amc"}
    if isinstance(callback, LSMCContinuation):
        metadata["amc_continuation_engine"] = "least_squares_monte_carlo"
        metadata["amc_regression_fits"] = list(callback.diagnostics)
        metadata["amc_regression_settings"] = {
            "regression_order": callback.regression_order,
            "ridge": callback.ridge,
            "max_basis_terms": callback.max_basis_terms,
            "min_training_paths": callback.min_training_paths,
        }
    else:
        metadata["amc_continuation_engine"] = "custom_callback"
    return replace(result, metadata=metadata)


__all__ = ["LSMCContinuation", "execute_amc"]
