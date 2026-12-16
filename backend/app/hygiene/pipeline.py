from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from ..synthetic_data.analyzer import analyze_dataset
from ..synthetic_data.generator import (
    GeneratedDataset,
    verify_aggregations,
    verify_relationships,
)
from ..synthetic_data.ml_anomaly import detect_iteration_anomalies
from ..synthetic_data.schema_validation import (
    validate_documents,
)
from .masterlist import MasterListReference, standardize_documents


DATA_COLLECTIONS = (
    "benchmark_executions",
    "benchmark_iterations",
    "platform_profiles",
    "processor_catalog",
)
REVIEW_COLLECTION = "hygiene_review_queue"
RUN_COLLECTION = "hygiene_runs"
OUTPUT_COLLECTIONS = (*DATA_COLLECTIONS, REVIEW_COLLECTION, RUN_COLLECTION)


@dataclass
class HygieneResult:
    cleaned_documents: dict[str, list[dict[str, Any]]]
    review_queue: list[dict[str, Any]]
    corrections: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    anomaly_report: dict[str, Any]
    reference_issues: list[dict[str, Any]]


def _copy_dataset(dataset: GeneratedDataset) -> GeneratedDataset:
    return GeneratedDataset(
        benchmark_executions=copy.deepcopy(dataset.benchmark_executions),
        benchmark_iterations=copy.deepcopy(dataset.benchmark_iterations),
        platform_profiles=copy.deepcopy(dataset.platform_profiles),
        processor_catalog=copy.deepcopy(dataset.processor_catalog),
        synthetic_defect_ground_truth=[],
        processor_dictionary_fields=dataset.processor_dictionary_fields,
    )


def _document_index(dataset: GeneratedDataset) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        collection: {
            str(document["_id"]): document
            for document in documents
        }
        for collection, documents in dataset.documents_by_collection().items()
        if collection in DATA_COLLECTIONS
    }


def _same_without_id(
    first: dict[str, Any],
    second: dict[str, Any],
) -> bool:
    return (
        {key: value for key, value in first.items() if key != "_id"}
        == {key: value for key, value in second.items() if key != "_id"}
    )


def _apply_safe_corrections(
    dataset: GeneratedDataset,
    initial_findings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    documents = _document_index(dataset)
    corrections: list[dict[str, Any]] = []

    for finding in initial_findings:
        collection = finding["collection_name"]
        document = documents.get(collection, {}).get(finding["document_id"])
        if document is None:
            continue

        if (
            finding["rule_id"] == "consistency.benchmark_name_case"
            and finding["field_path"] == "benchmark_name"
        ):
            canonical_name = finding.get("expected")
            if isinstance(canonical_name, str):
                original = document["benchmark_name"]
                document["benchmark_name"] = canonical_name
                corrections.append(
                    {
                        "collection_name": collection,
                        "document_id": finding["document_id"],
                        "field_path": "benchmark_name",
                        "rule_id": finding["rule_id"],
                        "action": "standardized_case",
                        "original_value": original,
                        "corrected_value": canonical_name,
                    }
                )

        if (
            finding["rule_id"] == "schema.reference_validation"
            and collection == "benchmark_iterations"
            and finding["field_path"] == "iteration_index"
        ):
            original = document.get("iteration_index")
            if isinstance(original, str) and re.fullmatch(r"[+-]?\d+", original):
                document["iteration_index"] = int(original)
                corrections.append(
                    {
                        "collection_name": collection,
                        "document_id": finding["document_id"],
                        "field_path": "iteration_index",
                        "rule_id": "schema.reference_validation",
                        "action": "parsed_integer_string",
                        "original_value": original,
                        "corrected_value": document["iteration_index"],
                    }
                )

    duplicate_ids: set[str] = set()
    for finding in initial_findings:
        if (
            finding["rule_id"] != "uniqueness.processor_identity"
            or finding["collection_name"] != "processor_catalog"
        ):
            continue
        duplicate_id = finding["document_id"]
        original_id = (finding.get("observed") or {}).get("duplicate_of")
        duplicate = documents["processor_catalog"].get(duplicate_id)
        original = documents["processor_catalog"].get(str(original_id))
        if duplicate is None or original is None or not _same_without_id(duplicate, original):
            continue
        duplicate_ids.add(duplicate_id)
        corrections.append(
            {
                "collection_name": "processor_catalog",
                "document_id": duplicate_id,
                "field_path": "codename,sku,type",
                "rule_id": finding["rule_id"],
                "action": "removed_exact_duplicate",
                "related_document_id": str(original_id),
            }
        )

    if duplicate_ids:
        dataset.processor_catalog = [
            document
            for document in dataset.processor_catalog
            if str(document["_id"]) not in duplicate_ids
        ]
    return corrections


def _add_review_target(
    collection: str,
    document_id: str,
    documents: dict[str, dict[str, dict[str, Any]]],
    executions: dict[str, dict[str, Any]],
    iterations: dict[str, dict[str, Any]],
    profiles: dict[str, dict[str, Any]],
    groups: set[str],
    individual: set[tuple[str, str]],
) -> None:
    document = documents.get(collection, {}).get(document_id)
    if document is None:
        return
    if collection == "benchmark_executions":
        groups.add(document_id)
    elif collection == "benchmark_iterations":
        parent_id = str(document.get("benchmark_execution_id", ""))
        if parent_id in executions:
            groups.add(parent_id)
        else:
            referencing = [
                execution_id
                for execution_id, execution in executions.items()
                if any(
                    str(reference.get("iteration_id", "")) == document_id
                    for result in execution.get("result_info") or []
                    for run in result.get("runs") or []
                    for reference in run.get("iterations") or []
                )
            ]
            if referencing:
                groups.update(referencing)
                individual.add((collection, document_id))
            else:
                individual.add((collection, document_id))
    elif collection == "platform_profiles":
        parent_id = str(document.get("benchmark_execution_id", ""))
        if parent_id in executions:
            groups.add(parent_id)
        else:
            referencing = [
                execution_id
                for execution_id, execution in executions.items()
                if str(execution.get("host_platform_profiler_id", "")) == document_id
            ]
            if referencing:
                groups.update(referencing)
                individual.add((collection, document_id))
            else:
                individual.add((collection, document_id))
    else:
        individual.add((collection, document_id))


def run_cleaning_pipeline(
    source: GeneratedDataset,
    reference_validators: dict[str, Any],
    masterlist_reference: MasterListReference | None = None,
) -> HygieneResult:
    """Apply safe corrections and separate unresolved execution groups for review."""
    working = _copy_dataset(source)
    standardization_corrections: list[dict[str, Any]] = []
    standardization_findings: list[dict[str, Any]] = []
    reference_issues: list[dict[str, Any]] = []
    if masterlist_reference is not None:
        (
            standardization_corrections,
            standardization_findings,
        ) = standardize_documents(working, masterlist_reference)
        reference_issues = copy.deepcopy(masterlist_reference.reference_issues)

    initial_report = analyze_dataset(working, reference_validators)
    corrections = standardization_corrections + _apply_safe_corrections(
        working,
        initial_report["findings"],
    )

    report = analyze_dataset(working, reference_validators)
    anomaly_report = detect_iteration_anomalies(working)
    findings = standardization_findings + list(report["findings"])
    for candidate in anomaly_report["candidates"]:
        finding = {
            "rule_id": "ml.isolation_forest_candidate",
            "defect_type": "performance_anomaly_candidate",
            "collection_name": "benchmark_iterations",
            "document_id": candidate["iteration_id"],
            "field_path": f"instance_data.metrics_info.{candidate['metric_name']}",
            "severity": "review",
            "message": "Isolation Forest ranked this metric as an anomaly candidate; no value was changed.",
            "observed": candidate["value"],
        }
        findings.append(finding)

    documents = _document_index(working)
    executions = documents["benchmark_executions"]
    iterations = documents["benchmark_iterations"]
    profiles = documents["platform_profiles"]
    held_groups: set[str] = set()
    held_individual: set[tuple[str, str]] = set()
    group_reasons: dict[str, list[dict[str, Any]]] = {}
    individual_reasons: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for finding in findings:
        collection = finding["collection_name"]
        document_id = finding["document_id"]
        prior_groups = set(held_groups)
        prior_individual = set(held_individual)
        _add_review_target(
            collection,
            document_id,
            documents,
            executions,
            iterations,
            profiles,
            held_groups,
            held_individual,
        )
        for group_id in held_groups - prior_groups:
            group_reasons.setdefault(group_id, []).append(finding)
        for record_key in held_individual - prior_individual:
            individual_reasons.setdefault(record_key, []).append(finding)
        if collection == "benchmark_executions" and document_id in held_groups:
            group_reasons.setdefault(document_id, []).append(finding)
        elif (
            collection in {"benchmark_iterations", "platform_profiles"}
            and str(
                documents[collection]
                .get(document_id, {})
                .get("benchmark_execution_id", "")
            )
            in held_groups
        ):
            group_reasons.setdefault(
                str(
                    documents[collection][document_id]["benchmark_execution_id"]
                ),
                [],
            ).append(finding)
        elif (collection, document_id) in held_individual:
            individual_reasons.setdefault((collection, document_id), []).append(
                finding
            )

    cleaned_documents: dict[str, list[dict[str, Any]]] = {}
    review_queue: list[dict[str, Any]] = []
    for collection in DATA_COLLECTIONS:
        cleaned_documents[collection] = []
        if collection == "processor_catalog":
            continue
        for document in documents[collection].values():
            document_id = str(document["_id"])
            parent_id = ""
            if collection == "benchmark_iterations":
                parent_id = str(document.get("benchmark_execution_id", ""))
            elif collection == "platform_profiles":
                parent_id = str(document.get("benchmark_execution_id", ""))
            is_held = (
                document_id in held_groups
                if collection == "benchmark_executions"
                else parent_id in held_groups
                or (collection, document_id) in held_individual
            )
            if not is_held:
                cleaned_documents[collection].append(document)
                continue

            reasons = (
                group_reasons.get(document_id, [])
                if collection == "benchmark_executions"
                else group_reasons.get(parent_id, [])
            )
            reasons = reasons + individual_reasons.get((collection, document_id), [])
            review_queue.append(
                {
                    "_id": f"{collection}:{document_id}",
                    "source_collection": collection,
                    "source_document_id": document_id,
                    "document": document,
                    "reasons": copy.deepcopy(reasons),
                    "queued_at": datetime.now(timezone.utc),
                    "status": "needs_review",
                }
            )

    processor_ids = {
        (item["source_collection"], item["source_document_id"])
        for item in review_queue
    }
    for document in documents["processor_catalog"].values():
        document_id = str(document["_id"])
        if ("processor_catalog", document_id) in processor_ids:
            continue
        if any(
            finding["collection_name"] == "processor_catalog"
            and finding["document_id"] == document_id
            for finding in findings
        ):
            review_queue.append(
                {
                    "_id": f"processor_catalog:{document_id}",
                    "source_collection": "processor_catalog",
                    "source_document_id": document_id,
                    "document": document,
                    "reasons": [
                        finding
                        for finding in findings
                        if finding["collection_name"] == "processor_catalog"
                        and finding["document_id"] == document_id
                    ],
                    "queued_at": datetime.now(timezone.utc),
                    "status": "needs_review",
                }
            )
        else:
            cleaned_documents["processor_catalog"].append(document)

    schema_issues = validate_documents(
        cleaned_documents,
        reference_validators,
        working.processor_dictionary_fields,
    )
    if schema_issues:
        raise ValueError(f"Cleaned output failed schema validation: {schema_issues}")
    cleaned_dataset = GeneratedDataset(
        benchmark_executions=cleaned_documents["benchmark_executions"],
        benchmark_iterations=cleaned_documents["benchmark_iterations"],
        platform_profiles=cleaned_documents["platform_profiles"],
        processor_catalog=cleaned_documents["processor_catalog"],
        synthetic_defect_ground_truth=[],
        processor_dictionary_fields=working.processor_dictionary_fields,
    )
    relationship_issues = verify_relationships(cleaned_dataset)
    aggregation_issues = verify_aggregations(cleaned_dataset)
    if relationship_issues or aggregation_issues:
        raise ValueError(
            "Cleaned output failed relationship or aggregate validation: "
            f"relationships={relationship_issues}, aggregations={aggregation_issues}"
        )

    return HygieneResult(
        cleaned_documents=cleaned_documents,
        review_queue=review_queue,
        corrections=corrections,
        findings=findings,
        anomaly_report=anomaly_report,
        reference_issues=reference_issues,
    )


def persist_hygiene_result(
    database: Database,
    result: HygieneResult,
    source_database_name: str,
    hygiene_database_name: str,
) -> dict[str, Any]:
    """Insert a validated run without overwriting existing hygiene data."""
    if source_database_name == hygiene_database_name:
        raise ValueError("Source and hygiene databases must be different.")
    if set(result.cleaned_documents) != set(DATA_COLLECTIONS):
        raise ValueError("Hygiene output contains an unexpected collection set.")

    counts = {
        collection: (
            database[collection].count_documents({})
            if collection in database.list_collection_names()
            else 0
        )
        for collection in OUTPUT_COLLECTIONS
    }
    nonempty = {name: count for name, count in counts.items() if count > 0}
    if nonempty:
        raise RuntimeError(
            "Refusing to write hygiene output; target collections already contain data: "
            f"{nonempty}"
        )

    run_document = {
        "_id": ObjectId(),
        "created_at": datetime.now(timezone.utc),
        "source_database": source_database_name,
        "hygiene_database": hygiene_database_name,
        "collection_counts": {
            collection: len(result.cleaned_documents[collection])
            for collection in DATA_COLLECTIONS
        },
        "automatic_corrections": result.corrections,
        "masterlist_reference_issues": result.reference_issues,
        "review_queue_count": len(result.review_queue),
        "automatic_correction_count": len(result.corrections),
        "semantic_standardization_correction_count": sum(
            item["action"].endswith("_from_masterlist")
            for item in result.corrections
        ),
        "semantic_standardization_review_count": sum(
            finding["rule_id"].startswith("semantic.")
            for finding in result.findings
        ),
        "finding_count": len(result.findings),
        "ml_anomaly_candidate_count": result.anomaly_report["candidate_count"],
    }

    written_counts: dict[str, int] = {}
    for collection in DATA_COLLECTIONS:
        documents = result.cleaned_documents[collection]
        if documents:
            database[collection].insert_many(documents, ordered=True)
        written_counts[collection] = len(documents)
    if result.review_queue:
        database[REVIEW_COLLECTION].insert_many(
            result.review_queue,
            ordered=True,
        )
    written_counts[REVIEW_COLLECTION] = len(result.review_queue)
    database[RUN_COLLECTION].insert_one(run_document)
    written_counts[RUN_COLLECTION] = 1
    return {
        "hygiene_database": hygiene_database_name,
        "collection_counts": written_counts,
        "automatic_correction_count": len(result.corrections),
        "semantic_standardization_correction_count": sum(
            item["action"].endswith("_from_masterlist")
            for item in result.corrections
        ),
        "semantic_standardization_review_count": sum(
            finding["rule_id"].startswith("semantic.")
            for finding in result.findings
        ),
        "masterlist_reference_issue_count": len(result.reference_issues),
        "review_queue_count": len(result.review_queue),
        "finding_count": len(result.findings),
        "ml_anomaly_candidate_count": result.anomaly_report["candidate_count"],
    }
