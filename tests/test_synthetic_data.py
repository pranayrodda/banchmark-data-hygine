from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from bson import ObjectId

from backend.app.synthetic_data.data_dictionary import (
    processor_catalog_schema,
    read_processor_catalog_fields,
)
from backend.app.synthetic_data.generator import (
    DEFAULT_SEED,
    GROUND_TRUTH_COLLECTION,
    generate_dataset,
    verify_aggregations,
    verify_defect_ground_truth,
    verify_relationships,
)
from backend.app.synthetic_data.schema_validation import (
    load_reference_validators,
    validate_dataset,
)
from backend.seed_synthetic_data import TARGET_COLLECTIONS, assert_target_empty


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"
DICTIONARY = SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(DICTIONARY)


def test_generation_is_reproducible_and_has_requested_counts(dataset) -> None:
    second = generate_dataset(DICTIONARY, seed=DEFAULT_SEED)

    assert dataset.documents_by_collection() == second.documents_by_collection()
    assert len(dataset.benchmark_executions) == 100
    assert len(dataset.benchmark_iterations) == 300
    assert len(dataset.platform_profiles) == 100
    assert len(dataset.processor_catalog) == 20
    assert len(dataset.synthetic_defect_ground_truth) >= 1
    assert set(dataset.documents_by_collection()) == set(TARGET_COLLECTIONS)
    assert all(isinstance(item["_id"], ObjectId) for item in dataset.benchmark_executions)
    assert all(
        isinstance(item["created_on"], datetime)
        and item["created_on"].tzinfo == timezone.utc
        for item in dataset.benchmark_executions
    )


def test_relationships_and_defect_ground_truth_match(dataset) -> None:
    assert verify_relationships(dataset) == []
    assert verify_aggregations(dataset) == []
    assert verify_defect_ground_truth(dataset) == []

    defect_types = {
        label["defect_type"]
        for label in dataset.synthetic_defect_ground_truth
    }
    assert defect_types == {
        "missing_value",
        "duplicate_record",
        "naming_inconsistency",
        "invalid_data_type",
        "configuration_mismatch",
        "performance_anomaly",
        "missing_iteration",
        "broken_reference",
    }


def test_reference_schemas_have_only_labeled_schema_violations(dataset) -> None:
    validators = load_reference_validators(SAMPLE_DATA)
    violations = validate_dataset(dataset, validators)

    assert len(violations) == 1
    assert violations[0]["collection_name"] == "benchmark_iterations"
    assert violations[0]["field_path"] == "iteration_index"


def test_processor_catalog_uses_dictionary_fields_and_types(dataset) -> None:
    fields = read_processor_catalog_fields(DICTIONARY)
    schema = processor_catalog_schema(fields)

    assert {"codename", "processor_key", "sku", "specs", "vendor"} <= set(
        schema["required"]
    )
    assert len(fields) >= 30
    assert all(document["specs"]["features"] == [] for document in dataset.processor_catalog)


class _FakeCollection:
    def __init__(self, count: int) -> None:
        self.count = count
        self.insert_attempted = False

    def count_documents(self, _: dict[str, Any]) -> int:
        return self.count

    def insert_many(self, _: list[dict[str, Any]], ordered: bool = True) -> None:
        self.insert_attempted = True


class _FakeDatabase:
    def __init__(self, counts: dict[str, int]) -> None:
        self.collections = {
            name: _FakeCollection(count) for name, count in counts.items()
        }

    def list_collection_names(self) -> list[str]:
        return list(self.collections)

    def __getitem__(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection(0))


def test_seed_guard_refuses_any_nonempty_target_collection() -> None:
    database = _FakeDatabase({"benchmark_executions": 1})

    with pytest.raises(RuntimeError, match="Refusing to seed"):
        assert_target_empty(database)

    assert all(
        not collection.insert_attempted
        for collection in database.collections.values()
    )


def test_seed_guard_allows_empty_or_uncreated_target_collections() -> None:
    database = _FakeDatabase({})

    counts = assert_target_empty(database)

    assert counts == {name: 0 for name in TARGET_COLLECTIONS}
