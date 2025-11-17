import logging
from typing import Optional

from fastapi import APIRouter, Form, Request
from fastapi.templating import Jinja2Templates

from src.services.data_service import DataService
from src.services.forecasting_service import ForecastingService
from src.utils.plot_util import make_plot

router = APIRouter()
templates = Jinja2Templates(directory="src/templates")

data_service = DataService()
forecasting_service = ForecastingService(data_service)

log = logging.getLogger("uvicorn.error")


def get_filters_from_form(
        brand: Optional[str] = None,
        segment: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
        region: Optional[str] = None,
        pack_type: Optional[str] = None,
        sku: Optional[str] = None,
) -> dict:
    """Собирает фильтры из формы, убирая пустые значения"""
    filters = {
        "brand": brand,
        "segment": segment,
        "category": category,
        "channel": channel,
        "region": region,
        "pack_type": pack_type,
        "sku": sku,
    }
    return {k: v for k, v in filters.items() if v}


@router.get("/")
async def read_root(request: Request):
    """Главная страница с формой прогнозирования"""
    dimensions = data_service.get_available_dimensions()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "dimensions": dimensions,
        },
    )

@router.post("/forecast")
async def create_forecast(
        request: Request,
        brand: Optional[str] = Form(None),
        segment: Optional[str] = Form(None),
        category: Optional[str] = Form(None),
        channel: Optional[str] = Form(None),
        region: Optional[str] = Form(None),
        pack_type: Optional[str] = Form(None),
        sku: Optional[str] = Form(None),
        forecast_horizon: int = Form(30),
        test_size: float = Form(0.2),
        meta_model_alpha: float = Form(5.0),
        n_lags: int = Form(7),
        force_retrain: bool = Form(False),
):
    """HTMX endpoint для создания прогноза"""
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Creating forecast for filters: {dimension_filters}")

    try:
        forecast_result = forecasting_service.create_forecast(
            dimension_filters=dimension_filters,
            n_lags=n_lags,
            forecast_horizon=forecast_horizon,
            test_size=test_size,
            meta_model_alpha=meta_model_alpha,
            force_retrain=force_retrain,
        )

        forecast_values = forecast_result["forecast"]["values"]
        historical_values = forecast_result["historical"]["values"]

        plot = make_plot(
            forecast_values=forecast_values,
            historical_values=historical_values,
            forecast_dates=forecast_result["forecast"]["dates"],
            historical_dates=forecast_result["historical"]["dates"],
        )

        return templates.TemplateResponse(
            "partials/forecast_result.html",
            {
                "request": request,
                "forecast_result": forecast_result,
                "plot": plot,
                "forecast_values": forecast_values,
                "forecast_dates": forecast_result["forecast"]["dates"],
            }
        )

    except Exception as e:
        log.error(f"Error creating forecast: {e}", exc_info=True)
        return templates.TemplateResponse(
            "partials/error.html",
            {"request": request, "message": f"Ошибка прогнозирования: {str(e)}"},
            status_code=400
        )