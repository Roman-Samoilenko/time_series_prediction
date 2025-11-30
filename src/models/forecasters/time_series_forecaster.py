import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.models.base.stacking_ensemble import TimeSeriesStacking

log = logging.getLogger(__name__)


class TimeSeriesStackingForecaster:
    def __init__(
            self,
            meta_model_alpha: float = 1.0,
            models_dir: str = "trained_models"
    ) -> None:
        self.meta_model_alpha = meta_model_alpha
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)

        self.stacking_model = None
        self.scaler = StandardScaler()
        self.n_lags = None

        self.model_path = self.models_dir / "model_stacking.joblib"
        self.scaler_path = self.models_dir / "model_scaler.joblib"
        self.metadata_path = self.models_dir / "model_metadata.joblib"

    def create_features(
            self,
            time_series: np.ndarray,
            n_lags: int = 7
    ) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []

        for i in range(n_lags, len(time_series)):
            lags = time_series[i - n_lags : i]

            features = [
                *lags,
                np.mean(lags),
                np.std(lags),
                np.min(lags),
                np.max(lags),
                lags[-1] - lags[0],
                lags[-1] - lags[-min(3, len(lags))],
                np.percentile(lags, 25),
                np.percentile(lags, 75),
                np.sum(np.diff(lags) > 0),
                np.sum(np.diff(lags) < 0),
                ]

            X.append(features)
            y.append(time_series[i])

        return np.array(X), np.array(y)

    def fit(
            self,
            time_series: np.ndarray,
            n_lags: int = 7
    ) -> dict[str, any]:
        log.info(f"Начинаем обучение: {len(time_series)} наблюдений, n_lags={n_lags}")

        X, y = self.create_features(time_series, n_lags)
        X_scaled = self.scaler.fit_transform(X)
        log.info(f"Признаки масштабированы. Форма: {X_scaled.shape}")

        n_splits = min(5, max(2, len(X) // 15))

        self.stacking_model = TimeSeriesStacking(
            meta_model_alpha=self.meta_model_alpha,
            n_splits=n_splits
        )

        log.info(f"Обучаем стекинг с {n_splits} фолдами")
        self.stacking_model.fit(X_scaled, y)

        self.n_lags = n_lags

        try:
            weights = self.stacking_model.get_meta_weights()
            log.info(f"Веса мета-модели: {weights}")
        except Exception as e:
            log.warning(f"Не удалось получить веса: {e}")

        return {
            "base_models_trained": list(TimeSeriesStacking.base_models.keys()),
            "meta_model_alpha": self.meta_model_alpha,
            "training_samples": len(X),
            "n_lags": n_lags,
            "cv_splits": n_splits,
        }

    def predict(
            self,
            time_series: np.ndarray,
            horizon: int
    ) -> np.ndarray:
        log.info(f"Генерируем прогноз на {horizon} шагов вперед")

        current_sequence = time_series[-self.n_lags :].copy()
        predictions = []

        for step in range(horizon):
            lags = current_sequence

            features = [
                *lags,
                np.mean(lags),
                np.std(lags),
                np.min(lags),
                np.max(lags),
                lags[-1] - lags[0],
                lags[-1] - lags[-min(3, len(lags))],
                np.percentile(lags, 25),
                np.percentile(lags, 75),
                np.sum(np.diff(lags) > 0),
                np.sum(np.diff(lags) < 0),
                ]

            X_current = np.array(features).reshape(1, -1)
            X_current_scaled = self.scaler.transform(X_current)

            try:
                next_pred = self.stacking_model.predict(X_current_scaled)[0]
                next_pred = max(0, next_pred)
            except Exception as e:
                log.warning(f"Ошибка предсказания на шаге {step}: {e}")
                next_pred = np.mean(current_sequence)

            predictions.append(next_pred)

            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = next_pred

        log.info(f"Сгенерировано {len(predictions)} предсказаний")
        return np.array(predictions)

    def evaluate(
            self,
            time_series: np.ndarray,
            test_size: float = 0.2
    ) -> dict[str, any]:
        log.info(f"Оцениваем модель с test_size={test_size}")

        X, y = self.create_features(time_series, self.n_lags)

        split_idx = int(len(X) * (1 - test_size))
        X_test = X[split_idx:]
        y_test = y[split_idx:]

        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.stacking_model.predict(X_test_scaled)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        mape_mask = y_test != 0
        mape = (
            np.mean(np.abs((y_test[mape_mask] - y_pred[mape_mask]) / y_test[mape_mask]))
            * 100
            if mape_mask.any()
            else 0
        )

        metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
            "mape": float(mape),
            "test_samples": len(y_test),
        }

        log.info(
            f"Метрики: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.3f}, MAPE={mape:.1f}%"
        )

        return metrics

    def save_model(self) -> dict[str, str]:
        try:
            joblib.dump(self.stacking_model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            joblib.dump(
                {"n_lags": self.n_lags, "meta_model_alpha": self.meta_model_alpha},
                self.metadata_path,
            )

            log.info("Модель сохранена")

            return {
                "model_path": str(self.model_path),
                "scaler_path": str(self.scaler_path),
                "metadata_path": str(self.metadata_path),
            }
        except Exception as e:
            log.error(f"Ошибка сохранения модели: {e}")
            raise

    def load_model(self) -> dict[str, any]:
        try:
            self.stacking_model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            metadata = joblib.load(self.metadata_path)

            self.n_lags = metadata["n_lags"]
            self.meta_model_alpha = metadata["meta_model_alpha"]

            log.info(f"Модель загружена: {self.model_path}")

            return {"model_loaded": str(self.model_path), "n_lags": self.n_lags}
        except Exception as e:
            log.error(f"Ошибка загрузки модели: {e}")
            raise