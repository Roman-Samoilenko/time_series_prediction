"""
Ручная реализация стекинга для временных рядов.

ЧТО ТАКОЕ СТЕКИНГ?
Стекинг - это когда несколько моделей работают вместе:
1. Базовые модели делают предсказания
2. Мета-модель учится комбинировать их предсказания в финальный ответ

ЗАЧЕМ НУЖНА КРОСС-ВАЛИДАЦИЯ?
Чтобы мета-модель училась на "честных" предсказаниях базовых моделей,
которые они не видели во время обучения. Иначе мета-модель переобучится.
"""
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neighbors import KNeighborsRegressor
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import SVR

from .linear_regression import MyLinearRegression


class TimeSeriesStacking:
    """
    Стекинг из 3 базовых моделей + линейная регрессия сверху.

    Алгоритм:
    1. Делим данные на K фолдов (для временных рядов)
    2. Для каждого фолда:
       - Обучаем базовые модели на train части
       - Делаем предсказания на validation части
    3. Собираем все validation предсказания - это входы для мета-модели
    4. Обучаем мета-модель на этих предсказаниях
    5. Переобучаем базовые модели на ВСЕХ данных
    """

    def __init__(self, meta_model_alpha: float = 1.0, n_splits: int = 3):
        """
        Параметры:
        -----------
        meta_model_alpha : float
            Параметр регуляризации для мета-модели (чем больше, тем проще модель)
        n_splits : int
            Количество фолдов для кросс-валидации (рекомендую 3-5)
        """
        self.meta_model_alpha = meta_model_alpha
        self.n_splits = n_splits

        self.base_models = {
            'rf': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'gb': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            ),
            'svr': SVR(
                kernel='rbf',
                C=10.0,
                epsilon=0.1,
                gamma='scale'
            ),
            'knn': KNeighborsRegressor(n_neighbors=3, weights='distance'),
        }

        # Мета-модель (она будет учиться комбинировать предсказания базовых моделей)
        self.meta_model = MyLinearRegression(alpha=meta_model_alpha)

        self.is_fitted = False

    def _get_cv_predictions(self, X, y):
        """
        Получаем предсказания базовых моделей с помощью кросс-валидации.

        Это ключевая функция стекинга!
        Мы НЕ просто обучаем модели и делаем предсказания.
        Мы делаем это "честно" - каждая модель предсказывает только те данные,
        которые она НЕ видела во время обучения.

        Возвращает:
        -----------
        meta_features : np.ndarray shape (n_samples, 3)
            Предсказания трех базовых моделей для каждого объекта
        """
        n_samples = len(X)
        n_models = len(self.base_models)

        # Здесь будем собирать предсказания всех базовых моделей
        # Размерность: (количество объектов, количество моделей)
        meta_features = np.zeros((n_samples, n_models))

        # TimeSeriesSplit - специальная валидация для временных рядов
        # Она НЕ перемешивает данные, а делит по порядку: train | validation | train | validation
        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        # Проходим по каждому фолду
        for train_idx, val_idx in tscv.split(X):
            # Разбиваем данные на train и validation
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y[train_idx]

            # Обучаем каждую базовую модель на train части
            # и делаем предсказания на validation части
            for i, (name, model) in enumerate(self.base_models.items()):
                # Создаем копию модели для этого фолда
                fold_model = model.__class__(**model.get_params())

                # Обучаем на train
                fold_model.fit(X_train_fold, y_train_fold)

                # Предсказываем на validation
                # ВАЖНО: модель предсказывает данные, которые она НЕ видела!
                predictions = fold_model.predict(X_val_fold)

                # Сохраняем предсказания
                meta_features[val_idx, i] = predictions

        return meta_features

    def fit(self, X, y):
        """
        Обучает стекинг-модель.

        Шаги:
        1. Получаем CV предсказания базовых моделей (это "честные" предсказания)
        2. Обучаем мета-модель на этих предсказаниях
        3. Переобучаем базовые модели на ВСЕХ данных (для финального использования)

        Параметры:
        -----------
        X : np.ndarray shape (n_samples, n_features)
            Признаки (например, лаги временного ряда)
        y : np.ndarray shape (n_samples,)
            Целевая переменная (значения, которые предсказываем)
        """

        # ШАГ 1: Получаем "честные" предсказания базовых моделей
        # через кросс-валидацию
        print(f"Шаг 1/3: Получаем CV-предсказания базовых моделей ({self.n_splits} фолдов)...")
        meta_features = self._get_cv_predictions(X, y)

        # ШАГ 2: Обучаем мета-модель на предсказаниях базовых моделей
        print("Шаг 2/3: Обучаем мета-модель...")
        self.meta_model.fit(meta_features, y)

        # ШАГ 3: Переобучаем базовые модели на ВСЕХ данных
        # Это нужно для финальных предсказаний
        print("Шаг 3/3: Переобучаем базовые модели на всех данных...")
        for name, model in self.base_models.items():
            model.fit(X, y)

        self.is_fitted = True
        print("✓ Стекинг обучен!")

        return self

    def predict(self, X):
        """
        Делает предсказания на новых данных.

        Процесс:
        1. Каждая базовая модель делает свое предсказание
        2. Мета-модель комбинирует эти предсказания в финальный ответ

        Параметры:
        -----------
        X : np.ndarray shape (n_samples, n_features)
            Признаки для предсказания

        Возвращает:
        -----------
        predictions : np.ndarray shape (n_samples,)
            Финальные предсказания стекинга
        """
        if not self.is_fitted:
            raise ValueError("Модель не обучена")

        n_samples = X.shape[0]
        n_models = len(self.base_models)

        # Собираем предсказания всех базовых моделей
        base_predictions = np.zeros((n_samples, n_models))

        for i, (name, model) in enumerate(self.base_models.items()):
            # Каждая базовая модель делает свое предсказание
            base_predictions[:, i] = model.predict(X)

        # Мета-модель комбинирует предсказания базовых моделей
        # Она знает, какой модели доверять больше в разных ситуациях
        final_predictions = self.meta_model.predict(base_predictions)

        return final_predictions

    def get_meta_weights(self):
        """
        Возвращает веса мета-модели.

        Это показывает, насколько мета-модель доверяет каждой базовой модели.
        Полезно для понимания, какая модель работает лучше.
        """
        weights = {
            name: float(coef)
            for name, coef in zip(self.base_models.keys(), self.meta_model.coef_, strict=False)
        }
        weights['intercept'] = float(self.meta_model.intercept_)

        return weights
