import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from src.models.stacking_model import TimeSeriesStackingForecaster
from src.services.data_service import DataService

log = logging.getLogger("uvicorn.error")


class ForecastingService:
    def __init__(self, data_service: DataService, models_dir: str = "trained_models"):
        self.data_service = data_service
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        log.info(f"ForecastingService initialized with models_dir: {self.models_dir}")

    def _get_model_key(self, dimension_filters: dict) -> str:
        """Создает уникальный ключ для модели на основе фильтров"""
        filters_str = json.dumps(dimension_filters, sort_keys=True)
        key = hashlib.md5(filters_str.encode()).hexdigest()
        log.debug(f"Model key: {key} for filters: {dimension_filters}")
        return key

    def _model_exists(self, model_key: str) -> bool:
        """Проверяет, существует ли сохраненная модель"""
        model_path = self.models_dir / f"{model_key}_stacking.joblib"
        return model_path.exists()

    def create_forecast(
        self,
        dimension_filters: dict[str, str],
        forecast_horizon: int = 30,
        test_size: float = 0.2,
        meta_model_alpha: float = 1.0,  # Снижена регуляризация
        n_lags: int = 7,
        force_retrain: bool = False,
    ):
        """Создает прогноз для заданных фильтров"""
        log.info(f"Creating forecast with filters: {dimension_filters}")

        try:
            # Получение временного ряда
            time_series = self.data_service.get_time_series(dimension_filters)

            # Проверяем, что данные не все нулевые
            if time_series.sum() == 0:
                log.error("All data values are zero")
                raise ValueError("All data values are zero - cannot create forecast")

            # Увеличен минимум данных для лучшего качества
            min_required = n_lags + 20
            if len(time_series) < min_required:
                log.error(f"Not enough data: {len(time_series)} observations")
                raise ValueError(
                    f"Not enough data. Need at least {min_required} observations, got {len(time_series)}"
                )

            # Преобразуем в numpy array для модели
            time_series_array = time_series.values

            # Создание ключа модели
            model_key = self._get_model_key(dimension_filters)

            # Инициализация модели
            forecaster = TimeSeriesStackingForecaster(
                meta_model_alpha=meta_model_alpha, models_dir=str(self.models_dir)
            )

            # Попытка загрузить существующую модель
            model_loaded = False
            if not force_retrain and self._model_exists(model_key):
                try:
                    forecaster.load_model(model_key)
                    model_loaded = True
                    log.info(f"Loaded existing model: {model_key}")
                except Exception as e:
                    log.warning(f"Failed to load model: {e}. Training new model...")

            # Обучение новой модели, если не загружена
            if not model_loaded:
                training_info = forecaster.fit(time_series_array, n_lags=n_lags)

                # Сохранение модели
                try:
                    forecaster.save_model(model_key)
                    log.info(f"Model saved: {model_key}")
                except Exception as e:
                    log.error(f"Failed to save model: {e}")
            else:
                training_info = {
                    "status": "loaded_from_cache",
                    "training_samples": "N/A",
                    "n_lags": forecaster.n_lags,
                }

            # Оценка качества модели
            try:
                metrics = forecaster.evaluate(time_series_array, test_size=test_size)

                # Логируем предупреждение при плохом R²
                if metrics["r2"] < 0:
                    log.warning(
                        f"Negative R² detected: {metrics['r2']:.3f}. Model performs worse than baseline."
                    )
                elif metrics["r2"] < 0.3:
                    log.warning(
                        f"Low R² detected: {metrics['r2']:.3f}. Consider increasing data or adjusting parameters."
                    )

            except Exception as e:
                log.warning(f"Evaluation failed: {e}")
                metrics = {
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "mape": None,
                    "error": str(e),
                }

            # Создание прогноза
            predictions = forecaster.predict(
                time_series_array, horizon=forecast_horizon
            )

            # Генерация дат для прогноза
            last_date = time_series.index[-1]
            forecast_dates = [
                (last_date + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d")
                for i in range(forecast_horizon)
            ]

            # Подготовка исторических данных для графика (последние 60 точек)
            lookback = min(60, len(time_series))
            historical_dates = (
                time_series.index[-lookback:].strftime("%Y-%m-%d").tolist()
            )
            historical_values = time_series.values[-lookback:].tolist()

            result = {
                "model_key": model_key,
                "model_loaded": model_loaded,
                "training_info": training_info,
                "metrics": metrics,
                "forecast": {
                    "dates": forecast_dates,
                    "values": predictions.tolist(),
                    "horizon": forecast_horizon,
                },
                "historical": {"dates": historical_dates, "values": historical_values},
                "filters_applied": dimension_filters,
                "data_stats": {
                    "total_points": len(time_series),
                    "mean": float(time_series.mean()),
                    "std": float(time_series.std()),
                    "min": float(time_series.min()),
                    "max": float(time_series.max()),
                },
            }

            log.info(
                f"Forecast created. R²: {metrics.get('r2', 'N/A'):.3f}, MAE: {metrics.get('mae', 'N/A')}"
            )
            return result

        except Exception as e:
            log.error(f"Error creating forecast: {e}", exc_info=True)
            raise

    def retrain_model(
        self,
        dimension_filters: dict[str, str],
        meta_model_alpha: float = 1.0,  # Изменено с 5.0 на 1.0
        n_lags: int = 7,
    ):
        """Переобучает модель для заданных фильтров"""
        log.info(f"Retraining model for: {dimension_filters}")
        return self.create_forecast(
            dimension_filters=dimension_filters,
            meta_model_alpha=meta_model_alpha,
            n_lags=n_lags,
            force_retrain=True,
        )

    def delete_model(self, dimension_filters: dict[str, str]) -> dict:
        """Удаляет сохраненную модель"""
        model_key = self._get_model_key(dimension_filters)
        log.info(f"Deleting model: {model_key}")

        deleted_files = []
        for suffix in ["_stacking.joblib", "_scaler.joblib", "_metadata.joblib"]:
            file_path = self.models_dir / f"{model_key}{suffix}"
            if file_path.exists():
                try:
                    file_path.unlink()
                    deleted_files.append(str(file_path))
                except Exception as e:
                    log.error(f"Failed to delete {file_path}: {e}")

        result = {
            "model_key": model_key,
            "deleted_files": deleted_files,
            "status": "deleted" if deleted_files else "not_found",
        }

        log.info(f"Delete result: {result['status']}")
        return result

    def list_saved_models(self) -> list[dict]:
        """Возвращает список всех сохраненных моделей"""
        log.info("Listing saved models")
        models = []

        try:
            for model_file in self.models_dir.glob("*_stacking.joblib"):
                model_key = model_file.stem.replace("_stacking", "")
                metadata_file = self.models_dir / f"{model_key}_metadata.joblib"

                model_info = {
                    "model_key": model_key,
                    "model_file": str(model_file),
                    "size_mb": round(model_file.stat().st_size / (1024 * 1024), 2),
                }

                if metadata_file.exists():
                    try:
                        import joblib

                        metadata = joblib.load(metadata_file)
                        model_info.update(metadata)
                    except Exception as e:
                        log.warning(f"Failed to load metadata: {e}")

                models.append(model_info)

            log.info(f"Found {len(models)} saved models")
            return models

        except Exception as e:
            log.error(f"Error listing models: {e}")
            return []
