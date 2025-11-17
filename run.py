import uvicorn
from fastapi import FastAPI
from starlette.staticfiles import StaticFiles

from src.api.endpoints import router
from src.settings import settings

app = FastAPI(title=settings.app_name, version="1.0.0")

app.include_router(router)
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="localhost",
        port=1234,
        reload=False,
        log_level="debug",
    )
