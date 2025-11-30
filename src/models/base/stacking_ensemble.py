import logging

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from .linear_regression import MyLinearRegression

log = logging.getLogger("uvicorn.error")


class TimeSeriesStacking:
    base_models = {
        "rf": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "gb": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        ),
        "svr": SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"),
        "knn": KNeighborsRegressor(n_neighbors=3, weights="distance"),
    }

    def __init__(self, meta_model_alpha: float = 1.0, n_splits: int = 3) -> None:
        self.meta_model_alpha = meta_model_alpha
        self.n_splits = n_splits
        self.meta_model = MyLinearRegression(alpha=meta_model_alpha)

    def _get_cv_predictions(
            self,
            X: np.ndarray,
            y: np.ndarray
    ) -> np.ndarray:
        n_samples = len(X)
        n_models = len(self.base_models)

        meta_features = np.zeros((n_samples, n_models))
        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        for train_idx, val_idx in tscv.split(X):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y[train_idx]

            for i, (name, model) in enumerate(self.base_models.items()):
                fold_model = clone(model)
                fold_model.fit(X_train_fold, y_train_fold)
                predictions = fold_model.predict(X_val_fold)
                meta_features[val_idx, i] = predictions

        return meta_features

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'TimeSeriesStacking':
        log.info(f"Получаем CV-предсказания базовых моделей ({self.n_splits} фолдов)")
        meta_features = self._get_cv_predictions(X, y)

        log.info("Обучаем мета-модель")
        self.meta_model.fit(meta_features, y)

        log.info("Переобучаем базовые модели на всех данных")
        for name, model in self.base_models.items():
            model.fit(X, y)

        log.info("Стекинг обучен")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_models = len(self.base_models)
        base_predictions = np.zeros((n_samples, n_models))

        for i, (name, model) in enumerate(self.base_models.items()):
            base_predictions[:, i] = model.predict(X)

        final_predictions = self.meta_model.predict(base_predictions)
        return final_predictions

    def get_meta_weights(self) -> dict[str, float]:
        weights = {
            name: float(coef)
            for name, coef in zip(self.base_models.keys(), self.meta_model.coef_, strict=False)
        }
        weights["intercept"] = float(self.meta_model.intercept_)
        return weights