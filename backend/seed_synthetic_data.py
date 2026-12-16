from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from bson import json_util
from dotenv import load_dotenv
from pymongo import MongoClient

from backend.app.synthetic_data.generator import (
    DEFAULT_SEED,
    GROUND_TRUTH_COLLECTION,
    GeneratedDataset,
    generate_dataset,
    verify_aggregations,
    verify_defect_ground_truth,
    verify_relationships,
)
from backend.app.synthetic_data.schema_validation import (
    load_reference_validators,
    validate_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = PROJECT_ROOT / "sample_data"
TARGET_DATABASE = "compute_benchmark_dw_synthetic"
TARGET_COLLECTIONS = (
    "benchmark_executions",
    "benchmark_iterations",
    "platform_profiles",
    "processor_catalog",
    GROUND_TRUTH_COLLECTION,
)


def assert_target_empty(database: Any) -> dict[str, int]:
    existing = set(database.list_collection_names())
    counts = {
        collection: (
            database[collection].count_documents({})
            if collection in existing
            else 0
        )
        for collection in TARGET_COLLECTIONS
    }
    nonempty = {name: count for name, count in counts.items() if count > 0}
    if nonempty:
        raise RuntimeError(
            f"Refusing to seed {TARGET_DATABASE}; target collections contain data: "
            f"{nonempty}"
        )
    return counts


def _insert_dataset(database: Any, dataset: GeneratedDataset) -> None:
    for collection, documents in dataset.documents_by_collection().items():
        if collection not in TARGET_COLLECTIONS:
            raise RuntimeError(f"Refusing to write unapproved collection {collection!r}")
        if documents:
            database[collection].insert_many(documents, ordered=True)


def _print_samples(database: Any) -> None:
    for collection in TARGET_COLLECTIONS[:-1]:
        sample = database[collection].find_one()
        print(f"\nSample document: {collection}")
        print(json_util.dumps(sample, indent=2, ensure_ascii=False))


def seed(seed: int = DEFAULT_SEED) -> dict[str, int]:
    load_dotenv(PROJECT_ROOT / "backend" / ".env")
    uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        database = client[TARGET_DATABASE]
        before_counts = assert_target_empty(database)

        dataset = generate_dataset(
            SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx",
            seed=seed,
        )
        relationship_issues = verify_relationships(dataset)
        aggregation_issues = verify_aggregations(dataset)
        ground_truth_issues = verify_defect_ground_truth(dataset)
        if relationship_issues or aggregation_issues or ground_truth_issues:
            raise ValueError(
                "Generated data failed pre-seed checks: "
                f"relationships={relationship_issues}, "
                f"aggregations={aggregation_issues}, "
                f"ground_truth={ground_truth_issues}"
            )

        validators = load_reference_validators(SAMPLE_DATA)
        intentional_violations = validate_dataset(dataset, validators)

        _insert_dataset(database, dataset)
        counts = {
            collection: database[collection].count_documents({})
            for collection in TARGET_COLLECTIONS
        }
        expected_counts = {
            "benchmark_executions": 100,
            "benchmark_iterations": 300,
            "platform_profiles": 100,
            "processor_catalog": 20,
            GROUND_TRUTH_COLLECTION: len(dataset.synthetic_defect_ground_truth),
        }
        if counts != expected_counts:
            raise RuntimeError(
                f"Seeded collection counts differ from expected: {counts}"
            )

        persisted = GeneratedDataset(
            benchmark_executions=list(database["benchmark_executions"].find({})),
            benchmark_iterations=list(database["benchmark_iterations"].find({})),
            platform_profiles=list(database["platform_profiles"].find({})),
            processor_catalog=list(database["processor_catalog"].find({})),
            synthetic_defect_ground_truth=list(
                database[GROUND_TRUTH_COLLECTION].find({})
            ),
            processor_dictionary_fields=dataset.processor_dictionary_fields,
        )
        persisted_relationship_issues = verify_relationships(persisted)
        persisted_aggregation_issues = verify_aggregations(persisted)
        persisted_ground_truth_issues = verify_defect_ground_truth(persisted)
        persisted_violations = validate_dataset(persisted, validators)
        if (
            persisted_relationship_issues
            or persisted_aggregation_issues
            or persisted_ground_truth_issues
            or persisted_violations != intentional_violations
        ):
            raise RuntimeError(
                "Persisted data failed verification: "
                f"relationships={persisted_relationship_issues}, "
                f"aggregations={persisted_aggregation_issues}, "
                f"ground_truth={persisted_ground_truth_issues}, "
                f"schema_violations={persisted_violations}"
            )

        print(f"Seeded database: {TARGET_DATABASE}")
        print(f"Seed: {seed}")
        print(f"Counts before seed: {before_counts}")
        print(f"Collection counts: {counts}")
        print(
            "Intentional schema violations: "
            f"{len(intentional_violations)}"
        )
        for violation in intentional_violations:
            print(
                "  "
                f"{violation['collection_name']}/{violation['document_id']} "
                f"{violation['field_path']}: {violation['message']}"
            )
        _print_samples(database)
        return counts
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed the guarded synthetic EPWD 3.0 MongoDB dataset."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    seed(arguments.seed)


if __name__ == "__main__":
    main()
