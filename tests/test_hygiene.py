from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from backend.app.hygiene.pipeline import (
    DATA_COLLECTIONS,
    OUTPUT_COLLECTIONS,
    persist_hygiene_result,
    run_cleaning_pipeline,
)
from backend.app.synthetic_data.generator import generate_dataset
from backend.app.synthetic_data.schema_validation import load_reference_validators


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"


@pytest.fixture(scope="module")
def hygiene_result():
    dataset = generate_dataset(
        SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"
    )
    original_documents = copy.deepcopy(dataset.documents_by_collection())
    result = run_cleaning_pipeline(
        dataset,
        load_reference_validators(SAMPLE_DATA),
    )
    return dataset, original_documents, result


def test_pipeline_only_changes_its_copy_and_routes_uncertain_records(hygiene_result) -> None:
    dataset, original_documents, result = hygiene_result

    assert dataset.documents_by_collection() == original_documents
    assert set(result.cleaned_documents) == set(DATA_COLLECTIONS)
    assert all(
        collection not in result.cleaned_documents
        for collection in ("synthetic_defect_ground_truth", "hygiene_review_queue")
    )
    assert {"standardized_case", "parsed_integer_string", "removed_exact_duplicate"} <= {
        correction["action"] for correction in result.corrections
    }
    assert len(result.cleaned_documents["processor_catalog"]) == 19
    assert result.review_queue
    assert all(item["status"] == "needs_review" for item in result.review_queue)
    reviewed_ids = {
        item["source_document_id"]
        for item in result.review_queue
        if item["source_collection"] == "benchmark_iterations"
    }
    assert {
        candidate["iteration_id"]
        for candidate in result.anomaly_report["candidates"]
    } <= reviewed_ids
    assert any(
        finding["defect_type"] == "performance_anomaly_candidate"
        for finding in result.findings
    )


class _FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []

    def count_documents(self, _: dict[str, Any]) -> int:
        return len(self.documents)

    def insert_many(
        self,
        documents: list[dict[str, Any]],
        ordered: bool = True,
    ) -> None:
        self.documents.extend(documents)

    def insert_one(self, document: dict[str, Any]) -> None:
        self.documents.append(document)


class _FakeDatabase:
    def __init__(self) -> None:
        self.collections: dict[str, _FakeCollection] = {}

    def list_collection_names(self) -> list[str]:
        return list(self.collections)

    def __getitem__(self, name: str) -> _FakeCollection:
        if name not in self.collections:
            self.collections[name] = _FakeCollection()
        return self.collections[name]


def test_persistence_writes_only_hygiene_outputs(hygiene_result) -> None:
    result = hygiene_result[2]
    database = _FakeDatabase()

    summary = persist_hygiene_result(
        database,
        result,
        "compute_benchmark_dw_synthetic",
        "compute_benchmark_hygiene_synthetic",
    )

    assert set(database.list_collection_names()) == set(OUTPUT_COLLECTIONS)
    assert summary["collection_counts"]["benchmark_executions"] == len(
        result.cleaned_documents["benchmark_executions"]
    )
    assert summary["review_queue_count"] == len(result.review_queue)
    assert len(database["hygiene_runs"].documents) == 1


def test_persistence_refuses_existing_data_or_same_database(hygiene_result) -> None:
    result = hygiene_result[2]
    database = _FakeDatabase()
    database["benchmark_executions"].documents.append({"_id": "existing"})

    with pytest.raises(RuntimeError, match="already contain data"):
        persist_hygiene_result(
            database,
            result,
            "compute_benchmark_dw_synthetic",
            "compute_benchmark_hygiene_synthetic",
        )
    assert set(database.list_collection_names()) == {"benchmark_executions"}

    empty_database = _FakeDatabase()
    with pytest.raises(ValueError, match="must be different"):
        persist_hygiene_result(
            empty_database,
            result,
            "same",
            "same",
        )
    assert empty_database.list_collection_names() == []
