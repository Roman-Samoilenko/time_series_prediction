import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .my_stacking import TimeSeriesStacking

log = logging.getLogger("uvicorn.error")


class TimeSeriesStackingForecaster:
    """
    Прогнозирование временных рядов с использованием ручного стекинга.

    Особенности:
    - Создает признаки из лагов временного ряда
    - Использует ручной стекинг с правильной кросс-валидацией
    - Масштабирует признаки для лучшей работы моделей
    - Поддерживает сохранение/загрузку моделей
    """

    def __init__(
            self,
            base_models: list[str] = None,  # Игнорируется, т.к. список моделей фиксирован в ManualTimeSeriesStacking
            meta_model_alpha: float = 1.0,
            models_dir: str = "trained_models"
    ):
        self.meta_model_alpha = meta_model_alpha
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)

        # Наш ручной стекинг вместо sklearn StackingRegressor
        self.stacking_model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.n_lags = None

    def create_features(self, time_series: np.ndarray, n_lags: int = 7):
        """
        Создает признаки из временного ряда.

        Из каждого окна размером n_lags мы создаем:
        - n_lags значений (лаги)
        - среднее значение окна
        - стандартное отклонение окна
        - тренд (разница между последним и первым значением)

        Параметры:
        -----------
        time_series : np.ndarray
            Исходный временной ряд
        n_lags : int
            Сколько предыдущих значений использовать

        Возвращает:
        -----------
        X : np.ndarray shape (n_samples, n_lags + 3)
            Матрица признаков
        y : np.ndarray shape (n_samples,)
            Целевая переменная (следующее значение после окна)
        """
        X, y = [], []

        for i in range(n_lags, len(time_series)):
            # Берем окно из n_lags предыдущих значений
            lags = time_series[i-n_lags:i]

            # Создаем признаки из этого окна
            features = list(lags)  # Сами лаги
            features.append(np.mean(lags))  # Среднее значение
            features.append(np.std(lags))   # Волатильность
            features.append(lags[-1] - lags[0])  # Тренд в окне

            X.append(features)
            y.append(time_series[i])  # Предсказываем следующее значение

        return np.array(X), np.array(y)

    def fit(self, time_series: np.ndarray, n_lags: int = 7):
        """
        Обучает модель стекинга на временном ряде.

        Шаги:
        1. Создаем признаки из лагов
        2. Масштабируем признаки
        3. Обучаем стекинг-модель с кросс-валидацией
        """
        log.info(f"Начинаем обучение: {len(time_series)} наблюдений, n_lags={n_lags}")

        # Создаем признаки из временного ряда
        X, y = self.create_features(time_series, n_lags)

        if len(X) < 20:
            log.error(f"Недостаточно данных: {len(X)} примеров")
            raise ValueError(f"Нужно минимум 20 примеров, получено {len(X)}")

        # Масштабируем признаки (приводим к одному масштабу)
        # Это важно для SVR и линейной регрессии
        X_scaled = self.scaler.fit_transform(X)
        log.info(f"Признаки масштабированы. Форма: {X_scaled.shape}")

        # Определяем количество фолдов для кросс-валидации
        # Чем больше данных, тем больше фолдов можем использовать
        n_splits = min(5, max(2, len(X) // 15))

        # Создаем и обучаем наш ручной стекинг
        self.stacking_model = TimeSeriesStacking(
            meta_model_alpha=self.meta_model_alpha,
            n_splits=n_splits
        )

        log.info(f"Обучаем стекинг с {n_splits} фолдами...")
        self.stacking_model.fit(X_scaled, y)

        self.is_fitted = True
        self.n_lags = n_lags

        log.info("✓ Обучение завершено успешно")

        # Получаем веса мета-модели (для отладки)
        try:
            weights = self.stacking_model.get_meta_weights()
            log.info(f"Веса мета-модели: {weights}")
        except Exception as e:
            log.warning(f"Не удалось получить веса: {e}")

        return {
            "base_models_trained": ["random_forest", "gradient_boosting", "svr"],
            "meta_model_alpha": self.meta_model_alpha,
            "training_samples": len(X),
            "n_lags": n_lags,
            "cv_splits": n_splits
        }

    def predict(self, time_series: np.ndarray, horizon: int):
        """
        Предсказывает будущие значения временного ряда.

        Процесс:
        1. Берем последние n_lags значений
        2. Делаем предсказание следующего значения
        3. Добавляем предсказание в конец окна
        4. Повторяем шаги 1-3 horizon раз

        Это называется "рекурсивное прогнозирование" - мы предсказываем
        будущее на основе наших же предсказаний.
        """
        if not self.is_fitted:
            log.error("Модель не обучена")
            raise ValueError("Модель должна быть обучена перед предсказанием")

        log.info(f"Генерируем прогноз на {horizon} шагов вперед...")

        # Берем последние n_lags значений как начальное окно
        current_sequence = time_series[-self.n_lags:].copy()
        predictions = []

        for step in range(horizon):
            # Создаем признаки из текущего окна
            features = list(current_sequence)
            features.append(np.mean(current_sequence))
            features.append(np.std(current_sequence))
            features.append(current_sequence[-1] - current_sequence[0])

            X_current = np.array(features).reshape(1, -1)
            X_current_scaled = self.scaler.transform(X_current)

            try:
                # Предсказываем следующее значение
                next_pred = self.stacking_model.predict(X_current_scaled)[0]
                next_pred = max(0, next_pred)  # Не даем уйти в отрицательные значения
            except Exception as e:
                log.warning(f"Ошибка предсказания на шаге {step}: {e}")
                next_pred = np.mean(current_sequence)  # Используем среднее как fallback

            predictions.append(next_pred)

            # Сдвигаем окно: убираем самое старое значение, добавляем новое предсказание
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = next_pred

        log.info(f"Сгенерировано {len(predictions)} предсказаний")
        return np.array(predictions)

    def evaluate(self, time_series: np.ndarray, test_size: float = 0.2):
        """
        Оценивает качество текущей обученной модели.

        Процесс:
        1. Делим данные на train и test (по времени!)
        2. Делаем предсказания на test
        3. Считаем метрики качества

        ВАЖНО: Мы НЕ переобучаем модель, а оцениваем ту, что уже обучена.
        """
        if not self.is_fitted:
            log.error("Модель должна быть обучена перед оценкой")
            raise ValueError("Модель должна быть обучена перед оценкой")

        log.info(f"Оцениваем модель с test_size={test_size}")

        # Создаем признаки
        X, y = self.create_features(time_series, self.n_lags)

        # Делим на train и test ПО ВРЕМЕНИ (без перемешивания!)
        split_idx = int(len(X) * (1 - test_size))

        if split_idx < 10 or len(X) - split_idx < 5:
            log.error(f"Недостаточно данных для оценки: train={split_idx}, test={len(X)-split_idx}")
            raise ValueError("Недостаточно данных для оценки")

        X_test = X[split_idx:]
        y_test = y[split_idx:]

        # Масштабируем тестовые данные используя УЖЕ ОБУЧЕННЫЙ scaler
        X_test_scaled = self.scaler.transform(X_test)

        # Делаем предсказания на УЖЕ ОБУЧЕННОЙ модели
        y_pred = self.stacking_model.predict(X_test_scaled)

        # Считаем метрики качества

        # MAE - средняя абсолютная ошибка (в единицах целевой переменной)
        mae = mean_absolute_error(y_test, y_pred)

        # RMSE - корень из средней квадратичной ошибки (штрафует большие ошибки сильнее)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        # R² - коэффициент детерминации (1.0 = идеально, 0.0 = как среднее, <0 = хуже среднего)
        r2 = r2_score(y_test, y_pred)

        # MAPE - средняя абсолютная процентная ошибка (в процентах)
        mape_mask = y_test != 0  # Избегаем деления на ноль
        mape = np.mean(np.abs((y_test[mape_mask] - y_pred[mape_mask]) / y_test[mape_mask])) * 100 if mape_mask.any() else 0

        metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
            "mape": float(mape),
            "test_samples": len(y_test)
        }

        log.info(f"Метрики: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.3f}, MAPE={mape:.1f}%")

        # Предупреждения при плохом качестве
        if r2 < 0:
            log.warning(f"⚠ Отрицательный R² ({r2:.3f}) - модель хуже среднего значения!")
        elif r2 < 0.3:
            log.warning(f"⚠ Низкий R² ({r2:.3f}) - модель работает плохо")

        return metrics

    def save_model(self, model_name: str):
        """Сохраняет обученную модель на диск."""
        if not self.is_fitted:
            log.error("Нельзя сохранить необученную модель")
            raise ValueError("Модель должна быть обучена перед сохранением")

        model_path = self.models_dir / f"{model_name}_stacking.joblib"
        scaler_path = self.models_dir / f"{model_name}_scaler.joblib"
        metadata_path = self.models_dir / f"{model_name}_metadata.joblib"

        try:
            joblib.dump(self.stacking_model, model_path)
            joblib.dump(self.scaler, scaler_path)
            joblib.dump({
                "n_lags": self.n_lags,
                "meta_model_alpha": self.meta_model_alpha
            }, metadata_path)

            log.info(f"✓ Модель сохранена: {model_path}")

            return {
                "model_path": str(model_path),
                "scaler_path": str(scaler_path),
                "metadata_path": str(metadata_path)
            }
        except Exception as e:
            log.error(f"Ошибка сохранения модели: {e}")
            raise

    def load_model(self, model_name: str):
        """Загружает сохраненную модель с диска."""
        model_path = self.models_dir / f"{model_name}_stacking.joblib"
        scaler_path = self.models_dir / f"{model_name}_scaler.joblib"
        metadata_path = self.models_dir / f"{model_name}_metadata.joblib"

        if not model_path.exists():
            log.error(f"Модель не найдена: {model_path}")
            raise FileNotFoundError(f"Модель не найдена: {model_path}")

        try:
            self.stacking_model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            metadata = joblib.load(metadata_path)

            self.n_lags = metadata["n_lags"]
            self.meta_model_alpha = metadata["meta_model_alpha"]
            self.is_fitted = True

            log.info(f"✓ Модель загружена: {model_path}")

            return {
                "model_loaded": str(model_path),
                "n_lags": self.n_lags
            }
        except Exception as e:
            log.error(f"Ошибка загрузки модели: {e}")
            raise