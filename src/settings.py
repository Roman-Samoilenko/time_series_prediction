import logging

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Time Series Forecasting"
    data_path: str = "data/FMCG_2022_2024.csv"
    date_column: str = "date"
    target_column: str = "units_sold"

    available_dimensions: list[str] = [
        "brand",
        "segment",
        "category",
        "channel",
        "region",
        "pack_type",
        "sku",
    ]

    class Config:
        env_file = ".env"


settings = Settings()
log = logging.getLogger("uvicorn.error")
