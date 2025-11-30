import logging

from fastapi import APIRouter, Form, Request
from fastapi.templating import Jinja2Templates

from src.services.data_service import DataService
from src.services.forecasting_service import ForecastingService
from src.utils.plot_util import make_plot

router = APIRouter()
templates = Jinja2Templates(directory="src/templates")

data_service = DataService()
forecasting_service = ForecastingService(data_service)

log = logging.getLogger(__name__)


def get_filters_from_form(
    brand: str | None = None,
    segment: str | None = None,
    category: str | None = None,
    channel: str | None = None,
    region: str | None = None,
    pack_type: str | None = None,
    sku: str | None = None,
) -> dict[str, str]:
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
    brand: str | None = Form(None),
    segment: str | None = Form(None),
    category: str | None = Form(None),
    channel: str | None = Form(None),
    region: str | None = Form(None),
    pack_type: str | None = Form(None),
    sku: str | None = Form(None),
    forecast_horizon: int = Form(30),
    test_size: float = Form(0.2),
    meta_model_alpha: float = Form(5.0),
    n_lags: int = Form(7),
    force_retrain: bool = Form(False),
):
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Создание прогноза для фильтров: {dimension_filters}")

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
            },
        )

    except Exception as e:
        log.error(f"Ошибка создания прогноза: {e}", exc_info=True)
        return templates.TemplateResponse(
            "partials/error.html",
            {"request": request, "message": f"Ошибка прогнозирования: {e!s}"},
            status_code=400,
        )