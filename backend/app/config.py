import os

from pydantic import BaseModel, Field


class Settings(BaseModel):
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "amd_ai_data_hygiene"
    mongodb_source_database: str = "compute_benchmark_dw_synthetic"
    mongodb_hygiene_database: str = "compute_benchmark_hygiene_synthetic"
    masterlist_path: str = "sample_data/MasterList_v3.xlsx"
    mongodb_server_selection_timeout_ms: int = Field(default=5000, gt=0)


def get_settings() -> Settings:
    return Settings(
        mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        mongodb_database=os.getenv(
            "MONGODB_DATABASE", "amd_ai_data_hygiene"
        ),
        mongodb_source_database=os.getenv(
            "MONGODB_SOURCE_DATABASE", "compute_benchmark_dw_synthetic"
        ),
        mongodb_hygiene_database=os.getenv(
            "MONGODB_HYGIENE_DATABASE", "compute_benchmark_hygiene_synthetic"
        ),
        masterlist_path=os.getenv(
            "MASTERLIST_PATH", "sample_data/MasterList_v3.xlsx"
        ),
        mongodb_server_selection_timeout_ms=int(
            os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "5000")
        ),
    )
