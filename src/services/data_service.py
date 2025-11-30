import logging

import pandas as pd

from src.settings import settings

log = logging.getLogger("uvicorn.error")


class DataService:
    def __init__(self, data_path: str = None) -> None:
        self.data_path = data_path or settings.data_path
        self.data = None
        self._load_data()

    def _load_data(self) -> None:
        try:
            log.info(f"Загрузка данных из {self.data_path}")
            self.data = pd.read_csv(self.data_path, parse_dates=[settings.date_column])
            log.info(f"Загружено {len(self.data)} строк, столбцы: {self.data.columns.tolist()}")
        except Exception as e:
            log.error(f"Ошибка загрузки данных: {e}", exc_info=True)
            raise Exception(f"Ошибка загрузки данных из {self.data_path}: {e}")

    def get_available_dimensions(self) -> dict[str, list[str]]:
        if self.data is None:
            log.warning("Данные не загружены при получении измерений")
            return {}

        dimensions = {}
        for dim in settings.available_dimensions:
            if dim in self.data.columns:
                unique_values = sorted(self.data[dim].dropna().unique().tolist())
                dimensions[dim] = unique_values
                log.debug(f"Измерение {dim}: {len(unique_values)} уникальных значений")

        log.info(f"Доступные измерения: {list(dimensions.keys())}")
        return dimensions

    def get_time_series(self, dimension_filters: dict[str, str]) -> pd.Series:
        if self.data is None:
            log.error("Данные не загружены")
            raise ValueError("Данные не загружены")

        log.info(f"Фильтрация данных с: {dimension_filters}")
        filtered_data = self.data.copy()

        for dimension, value in dimension_filters.items():
            if dimension in filtered_data.columns and value:
                before_count = len(filtered_data)
                filtered_data = filtered_data[filtered_data[dimension] == value]
                log.info(f"Фильтр {dimension}={value}: {before_count} -> {len(filtered_data)} строк")

        if filtered_data.empty:
            log.error(f"Нет данных для фильтров: {dimension_filters}")
            raise ValueError(f"Нет данных для фильтров: {dimension_filters}")

        time_series = (
            filtered_data.groupby(settings.date_column)[settings.target_column]
            .sum()
            .sort_index()
        )
        log.info(f"Временной ряд после группировки: {len(time_series)} уникальных дат")

        date_range = pd.date_range(
            start=time_series.index.min(),
            end=time_series.index.max(),
            freq="D"
        )
        time_series = time_series.reindex(date_range, fill_value=0)

        return time_series