from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from bson import json_util
from dotenv import load_dotenv
from pymongo import MongoClient

from backend.app.synthetic_data.analyzer import analyze_dataset, summarize_report
from backend.app.synthetic_data.data_dictionary import read_processor_catalog_fields
from backend.app.synthetic_data.generator import GeneratedDataset
from backend.app.synthetic_data.ml_anomaly import detect_iteration_anomalies
from backend.app.synthetic_data.schema_validation import load_reference_validators
from backend.seed_synthetic_data import SAMPLE_DATA, TARGET_COLLECTIONS, TARGET_DATABASE


def read_dataset(database: Any) -> GeneratedDataset:
    existing = set(database.list_collection_names())
    missing = set(TARGET_COLLECTIONS) - existing
    if missing:
        raise RuntimeError(f"Target database is missing collections: {sorted(missing)}")

    return GeneratedDataset(
        benchmark_executions=list(database["benchmark_executions"].find({})),
        benchmark_iterations=list(database["benchmark_iterations"].find({})),
        platform_profiles=list(database["platform_profiles"].find({})),
        processor_catalog=list(database["processor_catalog"].find({})),
        synthetic_defect_ground_truth=list(
            database["synthetic_defect_ground_truth"].find({})
        ),
        processor_dictionary_fields=read_processor_catalog_fields(
            SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"
        ),
    )


def profile_database(output_path: Path | None = None) -> dict[str, Any]:
    load_dotenv(Path(__file__).resolve().parents[1] / "backend" / ".env")
    uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        database = client[TARGET_DATABASE]
        dataset = read_dataset(database)
        report = analyze_dataset(
            dataset,
            load_reference_validators(SAMPLE_DATA),
            database_name=TARGET_DATABASE,
        )
        report["ml_anomaly_detection"] = detect_iteration_anomalies(dataset)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json_util.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return report
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only profiling and rule validation for the synthetic EPWD database."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the full local JSON report; default prints a compact summary.",
    )
    arguments = parser.parse_args()
    report = profile_database(arguments.output)
    print(json_util.dumps(summarize_report(report), indent=2, ensure_ascii=False))
    if arguments.output is not None:
        print(f"Full report written locally to {arguments.output}")


if __name__ == "__main__":
    main()
