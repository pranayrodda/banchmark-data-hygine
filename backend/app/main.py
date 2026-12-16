import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from pymongo.errors import PyMongoError
from fastapi.staticfiles import StaticFiles

from .database.mongodb import close_mongo_client, ping_database

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    close_mongo_client()


app = FastAPI(
    title="AMD AI Data Hygiene Engine",
    description="A modular foundation for improving benchmark data quality.",
    lifespan=lifespan,
)

FRONTEND_DIRECTORY = Path(__file__).resolve().parents[2] / "frontend"
app.mount(
    "/ui",
    StaticFiles(directory=FRONTEND_DIRECTORY, html=True),
    name="cpu-run-desk",
)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/db", tags=["health"])
def database_health_check() -> dict[str, str]:
    try:
        ping_database()
    except PyMongoError as exc:
        logger.exception("MongoDB health check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is unavailable",
        ) from exc

    return {"status": "ok", "database": "connected"}
