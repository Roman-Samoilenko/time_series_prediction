import logging
from typing import Optional

from fastapi import APIRouter, Form, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates

from src.services.data_service import DataService
from src.services.forecasting_service import ForecastingService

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
    dimensions = data_service.get_available_dimensions()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "dimensions": dimensions,
            "stats": None,
            "forecast_result": None,
        },
    )


@router.post("/stats")
async def get_stats(
    request: Request,
    brand: Optional[str] = Form(None),
    segment: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    channel: Optional[str] = Form(None),
    region: Optional[str] = Form(None),
    pack_type: Optional[str] = Form(None),
    sku: Optional[str] = Form(None),
):
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Getting stats for filters: {dimension_filters}")

    try:
        stats = data_service.get_descriptive_stats(dimension_filters)
        dimensions = data_service.get_available_dimensions()

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "dimensions": dimensions,
                "stats": stats,
                "current_filters": dimension_filters,
                "forecast_result": None,
            },
        )
    except Exception as e:
        log.error(f"Error getting stats: {e}", exc_info=True)
        dimensions = data_service.get_available_dimensions()
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "dimensions": dimensions,
                "stats": None,
                "error": str(e),
                "current_filters": dimension_filters,
                "forecast_result": None,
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
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Creating forecast for filters: {dimension_filters}")

    try:
        forecast_result = forecasting_service.create_forecast(
            dimension_filters=dimension_filters,
            n_lags=n_lags,
        )

        dimensions = data_service.get_available_dimensions()
        stats = data_service.get_descriptive_stats(dimension_filters)

        # Подготавливаем данные для шаблона
        template_context = {
            "request": request,
            "dimensions": dimensions,
            "stats": stats,
            "current_filters": dimension_filters,
            "forecast_params": {
                "horizon": forecast_horizon,
                "test_size": test_size,
                "alpha": meta_model_alpha,
                "n_lags": n_lags,
            },
        }

        # Если есть результат прогноза, обрабатываем значения
        if forecast_result:
            # Получаем значения прогноза (вызываем метод, если нужно)
            forecast_values = forecast_result["forecast"]["values"]

            # Получаем исторические значения
            historical_values = forecast_result["historical"]["values"]

            # Добавляем обработанные данные в контекст
            template_context.update(
                {
                    "forecast_result": forecast_result,
                    "forecast_values": forecast_values,
                    "historical_values": historical_values,
                    "forecast_dates": forecast_result["forecast"]["dates"],
                    "historical_dates": forecast_result["historical"]["dates"],
                }
            )

        return templates.TemplateResponse("index.html", template_context)

    except Exception as e:
        log.error(f"Error creating forecast: {e}", exc_info=True)
        dimensions = data_service.get_available_dimensions()

        try:
            stats = data_service.get_descriptive_stats(dimension_filters)
        except:
            stats = None

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "dimensions": dimensions,
                "stats": stats,
                "current_filters": dimension_filters,
                "forecast_result": None,
                "error": str(e),
            },
        )


@router.post("/retrain")
async def retrain_model(
    brand: Optional[str] = Form(None),
    segment: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    channel: Optional[str] = Form(None),
    region: Optional[str] = Form(None),
    pack_type: Optional[str] = Form(None),
    sku: Optional[str] = Form(None),
    meta_model_alpha: float = Form(5.0),
    n_lags: int = Form(7),
):
    """API endpoint для переобучения модели"""
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Retraining model for filters: {dimension_filters}")

    try:
        result = forecasting_service.retrain_model(
            dimension_filters=dimension_filters,
            meta_model_alpha=meta_model_alpha,
            n_lags=n_lags,
        )
        return JSONResponse(content=result)
    except Exception as e:
        log.error(f"Error retraining: {e}", exc_info=True)
        return JSONResponse(content={"error": str(e)}, status_code=400)


@router.delete("/models")
async def delete_model(
    brand: Optional[str] = Form(None),
    segment: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    channel: Optional[str] = Form(None),
    region: Optional[str] = Form(None),
    pack_type: Optional[str] = Form(None),
    sku: Optional[str] = Form(None),
):
    """API endpoint для удаления сохраненной модели"""
    dimension_filters = get_filters_from_form(
        brand, segment, category, channel, region, pack_type, sku
    )

    log.info(f"Deleting model for filters: {dimension_filters}")

    try:
        result = forecasting_service.delete_model(dimension_filters)
        return JSONResponse(content=result)
    except Exception as e:
        log.error(f"Error deleting model: {e}", exc_info=True)
        return JSONResponse(content={"error": str(e)}, status_code=400)


@router.get("/models/list")
async def list_models():
    """API endpoint для получения списка всех сохраненных моделей"""
    try:
        models = forecasting_service.list_saved_models()
        return JSONResponse(content={"models": models, "total": len(models)})
    except Exception as e:
        log.error(f"Error listing models: {e}", exc_info=True)
        return JSONResponse(content={"error": str(e)}, status_code=400)
