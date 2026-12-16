from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pymongo import MongoClient

from backend.app.config import get_settings
from backend.app.hygiene.masterlist import load_masterlist
from backend.app.hygiene.pipeline import (
    DATA_COLLECTIONS,
    persist_hygiene_result,
    run_cleaning_pipeline,
)
from backend.app.synthetic_data.data_dictionary import read_processor_catalog_fields
from backend.app.synthetic_data.generator import GeneratedDataset
from backend.app.synthetic_data.schema_validation import load_reference_validators


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = PROJECT_ROOT / "sample_data"
DATA_DICTIONARY = "compute_benchmark_data_dictionary_final_v2.xlsx"


def read_source_dataset(database: Any) -> GeneratedDataset:
    existing = set(database.list_collection_names())
    missing = set(DATA_COLLECTIONS) - existing
    if missing:
        raise RuntimeError(
            f"Source database is missing required collections: {sorted(missing)}"
        )
    return GeneratedDataset(
        benchmark_executions=list(database["benchmark_executions"].find({})),
        benchmark_iterations=list(database["benchmark_iterations"].find({})),
        platform_profiles=list(database["platform_profiles"].find({})),
        processor_catalog=list(database["processor_catalog"].find({})),
        synthetic_defect_ground_truth=[],
        processor_dictionary_fields=read_processor_catalog_fields(
            SAMPLE_DATA / DATA_DICTIONARY
        ),
    )


def run_hygiene() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / "backend" / ".env")
    settings = get_settings()
    if settings.mongodb_source_database == settings.mongodb_hygiene_database:
        raise ValueError("Source and hygiene databases must be different.")

    masterlist_path = Path(settings.masterlist_path)
    if not masterlist_path.is_absolute():
        masterlist_path = PROJECT_ROOT / masterlist_path
    if not masterlist_path.is_file():
        raise FileNotFoundError(
            f"MasterList workbook not found at {masterlist_path}. "
            "Set MASTERLIST_PATH or place MasterList_v3.xlsx under sample_data/."
        )
    masterlist_reference = load_masterlist(masterlist_path)

    client = MongoClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=settings.mongodb_server_selection_timeout_ms,
    )
    try:
        client.admin.command("ping")
        source_database = client[settings.mongodb_source_database]
        source_dataset = read_source_dataset(source_database)
        validators = load_reference_validators(SAMPLE_DATA)
        result = run_cleaning_pipeline(
            source_dataset,
            validators,
            masterlist_reference,
        )
        hygiene_database = client[settings.mongodb_hygiene_database]
        return persist_hygiene_result(
            hygiene_database,
            result,
            settings.mongodb_source_database,
            settings.mongodb_hygiene_database,
        )
    finally:
        client.close()


def main() -> None:
    print(json.dumps(run_hygiene(), indent=2))


if __name__ == "__main__":
    main()
