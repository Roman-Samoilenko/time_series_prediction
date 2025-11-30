import logging
from pathlib import Path

import pandas as pd

from src.models.forecasters.time_series_forecaster import TimeSeriesStackingForecaster
from src.services.data_service import DataService

log = logging.getLogger(__name__)


class ForecastingService:
    def __init__(
        self,
        data_service: DataService,
        models_dir: str = "trained_models"
    ) -> None:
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
    ) -> dict[str, any]:
        log.info(f"Создание прогноза с фильтрами: {dimension_filters}")

        try:
            time_series = self.data_service.get_time_series(dimension_filters)
            time_series_array = time_series.values

            forecaster = TimeSeriesStackingForecaster(meta_model_alpha=meta_model_alpha)

            model_loaded = False
            if not force_retrain and self._model_exists():
                try:
                    forecaster.load_model()
                    model_loaded = True
                    log.info("Модель загружена из кэша")
                except Exception as e:
                    log.warning(f"Не удалось загрузить модель: {e}. Обучаем новую")

            if not model_loaded:
                training_info = forecaster.fit(time_series_array, n_lags=n_lags)
                try:
                    forecaster.save_model()
                except Exception as e:
                    log.error(f"Не удалось сохранить модель: {e}")
            else:
                training_info = {
                    "status": "loaded_from_cache",
                    "training_samples": "N/A",
                    "n_lags": forecaster.n_lags,
                }

            try:
                metrics = forecaster.evaluate(time_series_array, test_size=test_size)
            except Exception as e:
                log.warning(f"Оценка не удалась: {e}")
                metrics = {
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "mape": None,
                    "error": str(e),
                }

            predictions = forecaster.predict(time_series_array, horizon=forecast_horizon)

            last_date = time_series.index[-1]
            forecast_dates = [
                (last_date + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d")
                for i in range(forecast_horizon)
            ]

            lookback = min(60, len(time_series))
            historical_dates = time_series.index[-lookback:].strftime("%Y-%m-%d").tolist()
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
                "historical": {
                    "dates": historical_dates,
                    "values": historical_values
                },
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
                f"Прогноз создан. R2: {metrics.get('r2', 'N/A'):.3f}, MAE: {metrics.get('mae', 'N/A')}"
            )
            return result

        except Exception as e:
            log.error(f"Ошибка создания прогноза: {e}", exc_info=True)
            raise