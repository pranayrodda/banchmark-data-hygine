from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId
from jsonschema import Draft7Validator, FormatChecker

from .data_dictionary import DictionaryField, processor_catalog_schema
from .generator import GeneratedDataset


REFERENCE_SCHEMAS = {
    "benchmark_executions": "schema_benchmark_executions.json",
    "benchmark_iterations": "schema_benchmark_iterations.json",
    "platform_profiles": "schema_platform_profiles.json",
}


def to_extended_json(value: Any) -> Any:
    """Adapt native BSON/Python values to the uploaded schemas' Extended JSON shape."""
    if isinstance(value, ObjectId):
        return {"$oid": str(value)}
    if isinstance(value, datetime):
        normalized = value
        if normalized.tzinfo is None:
            normalized = normalized.replace(tzinfo=timezone.utc)
        normalized = normalized.astimezone(timezone.utc)
        return {"$date": normalized.isoformat(timespec="milliseconds").replace("+00:00", "Z")}
    if isinstance(value, dict):
        return {key: to_extended_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_extended_json(item) for item in value]
    return value


def load_reference_validators(
    schemas_directory: Path,
) -> dict[str, Draft7Validator]:
    validators: dict[str, Draft7Validator] = {}
    for collection, filename in REFERENCE_SCHEMAS.items():
        schema_path = schemas_directory / filename
        with schema_path.open(encoding="utf-8") as schema_file:
            schema = json.load(schema_file)
        Draft7Validator.check_schema(schema)
        validators[collection] = Draft7Validator(
            schema,
            format_checker=FormatChecker(),
        )
    return validators


def validate_dataset(
    dataset: GeneratedDataset,
    reference_validators: dict[str, Draft7Validator],
    processor_fields: list[DictionaryField] | None = None,
) -> list[dict[str, str]]:
    if processor_fields is None:
        processor_fields = dataset.processor_dictionary_fields
    violations = validate_documents(
        dataset.documents_by_collection(),
        reference_validators,
        processor_fields,
    )

    expected_violations = {
        (label["collection_name"], str(label["document_id"]))
        for label in dataset.synthetic_defect_ground_truth
        if label["schema_violation"]
    }
    actual_violations = {
        (violation["collection_name"], violation["document_id"])
        for violation in violations
    }
    if actual_violations != expected_violations:
        raise ValueError(
            "Schema violations do not match defect ground truth: "
            f"expected={sorted(expected_violations)}, "
            f"actual={sorted(actual_violations)}"
        )
    return violations


def validate_documents(
    documents_by_collection: dict[str, list[dict[str, Any]]],
    reference_validators: dict[str, Draft7Validator],
    processor_fields: list[DictionaryField],
) -> list[dict[str, str]]:
    processor_schema = processor_catalog_schema(processor_fields)
    Draft7Validator.check_schema(processor_schema)
    validators = dict(reference_validators)
    validators["processor_catalog"] = Draft7Validator(
        processor_schema,
        format_checker=FormatChecker(),
    )

    violations: list[dict[str, str]] = []
    for collection, documents in documents_by_collection.items():
        if collection not in validators:
            continue
        validator = validators[collection]
        for document in documents:
            extended_document = to_extended_json(document)
            for error in validator.iter_errors(extended_document):
                violations.append(
                    {
                        "collection_name": collection,
                        "document_id": str(document["_id"]),
                        "field_path": ".".join(str(part) for part in error.absolute_path),
                        "message": error.message,
                    }
                )
    return violations
