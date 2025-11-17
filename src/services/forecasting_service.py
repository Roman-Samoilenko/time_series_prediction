import logging
from pathlib import Path

import pandas as pd

from src.models.forecasters.time_series_forecaster import TimeSeriesStackingForecaster
from src.services.data_service import DataService

log = logging.getLogger("uvicorn.error")


class ForecastingService:
    def __init__(self, data_service: DataService, models_dir: str = "trained_models"):
        self.data_service = data_service
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)

    def _model_exists(self) -> bool:
        model_path = self.models_dir / "model_stacking.joblib"
        return model_path.exists()

    def create_forecast(
        self,
        dimension_filters: dict[str, str],
        forecast_horizon: int = 30,
        test_size: float = 0.2,
        meta_model_alpha: float = 1.0,
        n_lags: int = 7,
        force_retrain: bool = False,
    ):
        """Создает прогноз для заданных фильтров"""
        log.info(f"Creating forecast with filters: {dimension_filters}")

        try:
            # Получение временного ряда
            time_series = self.data_service.get_time_series(dimension_filters)

            # Преобразуем в numpy array для модели
            time_series_array = time_series.values

            # Инициализация модели
            forecaster = TimeSeriesStackingForecaster(
                meta_model_alpha=meta_model_alpha
            )

            # Попытка загрузить существующую модель
            model_loaded = False
            if not force_retrain and self._model_exists():
                try:
                    forecaster.load_model()
                    model_loaded = True
                    log.info(f"Loaded model")
                except Exception as e:
                    log.warning(f"Failed to load model: {e}. Training new model...")

            # Обучение новой модели, если не загружена
            if not model_loaded:
                training_info = forecaster.fit(time_series_array, n_lags=n_lags)
                try:
                    forecaster.save_model()
                except Exception as e:
                    log.error(f"Failed to save model: {e}")
            else:
                training_info = {
                    "status": "loaded_from_cache",
                    "training_samples": "N/A",
                    "n_lags": forecaster.n_lags,
                }

            try:
                metrics = forecaster.evaluate(time_series_array, test_size=test_size)
            except Exception as e:
                log.warning(f"Evaluation failed: {e}")
                metrics = {
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "mape": None,
                    "error": str(e),
                }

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
