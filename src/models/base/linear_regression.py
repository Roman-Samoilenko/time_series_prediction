import logging

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

log = logging.getLogger("uvicorn.error")


class MyLinearRegression(BaseEstimator, RegressorMixin):
    _estimator_type = "regressor"

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MyLinearRegression':
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        X = np.column_stack([np.ones(X.shape[0]), X])

        n_features = X.shape[1]
        lambda_matrix = self.alpha * np.eye(n_features)
        lambda_matrix[0, 0] = 0.0

        XtX = X.T @ X
        Xty = X.T @ y

        self.coef_ = np.linalg.solve(XtX + lambda_matrix, Xty)
        self.intercept_ = self.coef_[0]
        self.coef_ = self.coef_[1:]

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def score(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray = None
    ) -> float:
        from sklearn.metrics import r2_score

        y_pred = self.predict(X)
        return r2_score(y, y_pred, sample_weight=sample_weight)

    def get_params(self, deep: bool = True) -> dict:
        return {"alpha": self.alpha}

    def set_params(self, **params) -> 'MyLinearRegression':
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def __sklearn_tags__(self):
        tags = (
            super().__sklearn_tags__() if hasattr(super(), "__sklearn_tags__") else None
        )
        if tags is None:
            from sklearn.utils._tags import _DEFAULT_TAGS
            tags = _DEFAULT_TAGS.copy()
        tags.estimator_type = "regressor"
        return tags