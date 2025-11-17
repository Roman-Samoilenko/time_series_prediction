import logging

import pandas as pd

from src.settings import settings

log = logging.getLogger("uvicorn.error")


class DataService:
    def __init__(self, data_path: str = None):
        self.data_path = data_path or settings.data_path
        self.data = None
        self._load_data()

    def _load_data(self):
        """Загружает данные из CSV файла"""
        try:
            log.info(f"Loading data from {self.data_path}")
            self.data = pd.read_csv(self.data_path, parse_dates=[settings.date_column])
            log.info(
                f"Loaded {len(self.data)} rows, columns: {self.data.columns.tolist()}"
            )
        except Exception as e:
            log.error(f"Error loading data: {e}", exc_info=True)
            raise Exception(f"Error loading data from {self.data_path}: {e}")

    def get_available_dimensions(self) -> dict:
        """Возвращает доступные измерения"""
        if self.data is None:
            log.warning("Data not loaded when getting dimensions")
            return {}

        dimensions = {}
        for dim in settings.available_dimensions:
            if dim in self.data.columns:
                unique_values = sorted(self.data[dim].dropna().unique().tolist())
                dimensions[dim] = unique_values
                log.debug(f"Dimension {dim}: {len(unique_values)} unique values")

        log.info(f"Available dimensions: {list(dimensions.keys())}")
        return dimensions

    def get_time_series(self, dimension_filters: dict):
        """Возвращает временной ряд по фильтрам"""
        if self.data is None:
            log.error("Data not loaded")
            raise ValueError("Data not loaded")

        log.info(f"Filtering data with: {dimension_filters}")
        filtered_data = self.data.copy()

        # Применяем фильтры
        for dimension, value in dimension_filters.items():
            if dimension in filtered_data.columns and value:
                before_count = len(filtered_data)
                filtered_data = filtered_data[filtered_data[dimension] == value]
                log.info(
                    f"Filter {dimension}={value}: {before_count} -> {len(filtered_data)} rows"
                )

        if filtered_data.empty:
            log.error(f"No data found for filters: {dimension_filters}")
            raise ValueError(f"No data found for filters: {dimension_filters}")

        # Агрегируем по дате и суммируем продажи
        time_series = (
            filtered_data.groupby(settings.date_column)[settings.target_column]
            .sum()
            .sort_index()
        )
        log.info(f"Time series after grouping: {len(time_series)} unique dates")

        # Заполняем пропущенные даты нулями
        date_range = pd.date_range(
            start=time_series.index.min(), end=time_series.index.max(), freq="D"
        )
        time_series = time_series.reindex(date_range, fill_value=0)

        return time_series
