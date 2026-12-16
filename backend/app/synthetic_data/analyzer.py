from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from bson import ObjectId

from .generator import GeneratedDataset
from .schema_validation import validate_documents


_CANONICAL_BENCHMARK_NAMES = {
    "HPL",
    "LLM Inference",
    "FIO",
    "TPC-C",
    "uperf",
}
_NON_BENCHMARK_METRICS = {"real", "sys", "user"}


class _FieldStats:
    def __init__(self) -> None:
        self.document_ids: set[str] = set()
        self.types: Counter[str] = Counter()
        self.null_count = 0
        self.empty_string_count = 0
        self.empty_array_count = 0
        self.scalar_values: set[tuple[str, str]] = set()
        self.numeric_min: float | None = None
        self.numeric_max: float | None = None
        self.observations = 0

    def add(self, value: Any, document_id: str) -> None:
        self.observations += 1
        self.document_ids.add(document_id)
        value_type = _type_name(value)
        self.types[value_type] += 1
        if value is None:
            self.null_count += 1
        elif value == "" and isinstance(value, str):
            self.empty_string_count += 1
        elif value == [] and isinstance(value, list):
            self.empty_array_count += 1
        elif isinstance(value, (str, int, float, bool, ObjectId, datetime)):
            self.scalar_values.add((value_type, _scalar_key(value)))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                self.numeric_min = number if self.numeric_min is None else min(self.numeric_min, number)
                self.numeric_max = number if self.numeric_max is None else max(self.numeric_max, number)


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, ObjectId):
        return "object_id"
    if isinstance(value, datetime):
        return "datetime"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def _scalar_key(value: Any) -> str:
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _walk(value: Any, path: str, document_id: str, stats: dict[str, _FieldStats]) -> None:
    stats.setdefault(path, _FieldStats()).add(value, document_id)
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            _walk(child, child_path, document_id, stats)
    elif isinstance(value, list):
        for child in value:
            _walk(child, f"{path}[]", document_id, stats)


def profile_documents(documents: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, _FieldStats] = {}
    for document in documents:
        document_id = str(document.get("_id", "missing-id"))
        for key, value in document.items():
            _walk(value, key, document_id, stats)

    field_profiles = []
    for path, field_stats in sorted(stats.items()):
        field_profiles.append(
            {
                "path": path,
                "documents_present": len(field_stats.document_ids),
                "documents_missing": len(documents) - len(field_stats.document_ids),
                "observations": field_stats.observations,
                "types": dict(sorted(field_stats.types.items())),
                "null_count": field_stats.null_count,
                "empty_string_count": field_stats.empty_string_count,
                "empty_array_count": field_stats.empty_array_count,
                "distinct_scalar_count": len(field_stats.scalar_values),
                "numeric_min": field_stats.numeric_min,
                "numeric_max": field_stats.numeric_max,
            }
        )

    dynamic_markers = ("run_configs.", ".run_configs.", ".metrics_info.", ".Attributes.", ".cv.")
    return {
        "document_count": len(documents),
        "field_path_count": len(field_profiles),
        "dynamic_field_path_count": sum(
            any(marker in field["path"] for marker in dynamic_markers)
            for field in field_profiles
        ),
        "fields": field_profiles,
    }


def _add_finding(
    findings: list[dict[str, Any]],
    collection_name: str,
    document_id: Any,
    field_path: str,
    rule_id: str,
    defect_type: str,
    severity: str,
    message: str,
    observed: Any = None,
    expected: Any = None,
) -> None:
    finding: dict[str, Any] = {
        "rule_id": rule_id,
        "defect_type": defect_type,
        "collection_name": collection_name,
        "document_id": str(document_id),
        "field_path": field_path,
        "severity": severity,
        "message": message,
    }
    if observed is not None:
        finding["observed"] = observed
    if expected is not None:
        finding["expected"] = expected
    findings.append(finding)


def _percentile(sorted_values: list[float], percentile: float) -> float:
    position = (len(sorted_values) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def _schema_findings(
    dataset: GeneratedDataset,
    validators: dict[str, Any],
    findings: list[dict[str, Any]],
) -> None:
    violations = validate_documents(
        dataset.documents_by_collection(),
        validators,
        dataset.processor_dictionary_fields,
    )
    for violation in violations:
        error = violation["message"]
        invalid_type = "is not of type" in error or "is not valid under any" in error
        _add_finding(
            findings,
            violation["collection_name"],
            violation["document_id"],
            violation["field_path"],
            "schema.reference_validation",
            "invalid_data_type" if invalid_type else "schema_violation",
            "error",
            error,
        )


def _reference_findings(
    dataset: GeneratedDataset,
    findings: list[dict[str, Any]],
) -> None:
    execution_by_id = {
        str(document["_id"]): document for document in dataset.benchmark_executions
    }
    iteration_by_id = {
        str(document["_id"]): document for document in dataset.benchmark_iterations
    }
    profile_by_id = {
        str(document["_id"]): document for document in dataset.platform_profiles
    }

    for iteration in dataset.benchmark_iterations:
        if str(iteration["benchmark_execution_id"]) not in execution_by_id:
            _add_finding(
                findings,
                "benchmark_iterations",
                iteration["_id"],
                "benchmark_execution_id",
                "relationship.iteration_parent",
                "broken_reference",
                "error",
                "Iteration references a missing execution.",
                str(iteration["benchmark_execution_id"]),
            )

    for profile in dataset.platform_profiles:
        if str(profile["benchmark_execution_id"]) not in execution_by_id:
            _add_finding(
                findings,
                "platform_profiles",
                profile["_id"],
                "benchmark_execution_id",
                "relationship.platform_parent",
                "broken_reference",
                "error",
                "Platform profile references a missing execution.",
                str(profile["benchmark_execution_id"]),
            )

    for execution in dataset.benchmark_executions:
        host_profile_id = str(execution.get("host_platform_profiler_id", ""))
        if host_profile_id and host_profile_id not in profile_by_id:
            _add_finding(
                findings,
                "benchmark_executions",
                execution["_id"],
                "host_platform_profiler_id",
                "relationship.execution_profile",
                "broken_reference",
                "error",
                "Execution references a missing platform profile.",
                host_profile_id,
            )

        children = {
            str(child["_id"])
            for child in dataset.benchmark_iterations
            if child["benchmark_execution_id"] == execution["_id"]
        }
        embedded: set[str] = set()
        for result in execution.get("result_info") or []:
            for run in result.get("runs") or []:
                for reference in run.get("iterations") or []:
                    iteration_id = str(reference.get("iteration_id", ""))
                    embedded.add(iteration_id)
                    child = iteration_by_id.get(iteration_id)
                    if child is None or child["benchmark_execution_id"] != execution["_id"]:
                        _add_finding(
                            findings,
                            "benchmark_executions",
                            execution["_id"],
                            "result_info.runs.iterations.iteration_id",
                            "relationship.embedded_iteration",
                            "broken_reference",
                            "error",
                            "Embedded iteration reference is missing or belongs to another execution.",
                            iteration_id,
                        )
        if embedded != children:
            _add_finding(
                findings,
                "benchmark_executions",
                execution["_id"],
                "result_info.runs.iterations",
                "relationship.embedded_iteration_set",
                "relationship_mismatch",
                "error",
                "Embedded iteration IDs do not match the execution's child documents.",
                {"embedded_count": len(embedded), "child_count": len(children)},
            )


def _rule_findings(
    dataset: GeneratedDataset,
    findings: list[dict[str, Any]],
) -> None:
    execution_by_id = {
        document["_id"]: document for document in dataset.benchmark_executions
    }
    child_counts: Counter[ObjectId] = Counter(
        child["benchmark_execution_id"] for child in dataset.benchmark_iterations
    )

    for execution in dataset.benchmark_executions:
        if not execution.get("environment"):
            _add_finding(
                findings,
                "benchmark_executions",
                execution["_id"],
                "environment",
                "completeness.environment",
                "missing_value",
                "warning",
                "Execution has no environment value.",
            )

        benchmark_name = execution.get("benchmark_name")
        canonical = next(
            (
                name
                for name in _CANONICAL_BENCHMARK_NAMES
                if isinstance(benchmark_name, str)
                and name.casefold() == benchmark_name.casefold()
            ),
            None,
        )
        if canonical is not None and benchmark_name != canonical:
            _add_finding(
                findings,
                "benchmark_executions",
                execution["_id"],
                "benchmark_name",
                "consistency.benchmark_name_case",
                "naming_inconsistency",
                "warning",
                "Benchmark name casing differs from the canonical name.",
                benchmark_name,
                canonical,
            )

        expected_iterations = (execution.get("run_configs") or {}).get(
            "no_of_iterations"
        )
        actual_iterations = child_counts[execution["_id"]]
        if (
            isinstance(expected_iterations, int)
            and expected_iterations > actual_iterations
        ):
            _add_finding(
                findings,
                "benchmark_executions",
                execution["_id"],
                "run_configs.no_of_iterations",
                "completeness.expected_iterations",
                "missing_iteration",
                "warning",
                "Configured iteration count exceeds available child documents.",
                actual_iterations,
                expected_iterations,
            )

        child_metrics: dict[str, list[float]] = defaultdict(list)
        for child in dataset.benchmark_iterations:
            if child["benchmark_execution_id"] != execution["_id"]:
                continue
            for instance in child.get("instance_data") or []:
                for metric_name, value in (instance.get("metrics_info") or {}).items():
                    if metric_name in _NON_BENCHMARK_METRICS:
                        continue
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        child_metrics[metric_name].append(float(value))

        for aggregate in execution.get("execution_agg") or []:
            metric_name = aggregate.get("metric_name")
            values = child_metrics.get(metric_name, [])
            if not values:
                continue
            ordered = sorted(values)
            expected_values = {
                "sum": round(sum(values), 3),
                "average": round(sum(values) / len(values), 3),
                "median": round(ordered[len(ordered) // 2], 3),
            }
            mismatched = {
                field: {
                    "observed": aggregate.get(field),
                    "expected": expected,
                }
                for field, expected in expected_values.items()
                if not isinstance(aggregate.get(field), (int, float))
                or abs(aggregate[field] - expected) > 0.001
            }
            if mismatched:
                _add_finding(
                    findings,
                    "benchmark_executions",
                    execution["_id"],
                    f"execution_agg.{metric_name}",
                    "consistency.execution_aggregate",
                    "aggregation_mismatch",
                    "warning",
                    "Execution aggregate differs from child iteration metrics.",
                    mismatched,
                )

    for iteration in dataset.benchmark_iterations:
        parent = execution_by_id.get(iteration["benchmark_execution_id"])
        if parent is None:
            continue
        run_count = (parent.get("run_configs") or {}).get("number_of_runs")
        run_index = iteration.get("run_index")
        if (
            isinstance(run_count, int)
            and isinstance(run_index, int)
            and not 0 <= run_index < run_count
        ):
            _add_finding(
                findings,
                "benchmark_iterations",
                iteration["_id"],
                "run_index",
                "consistency.run_index",
                "configuration_mismatch",
                "warning",
                "Iteration run index is outside the configured run count.",
                run_index,
                {"valid_range": [0, run_count - 1]},
            )

    catalog_keys: dict[tuple[str, str, str], ObjectId] = {}
    for processor in dataset.processor_catalog:
        identity = (
            str(processor.get("codename", "")).casefold(),
            str(processor.get("sku", "")).casefold(),
            str(processor.get("type", "")).casefold(),
        )
        previous_id = catalog_keys.get(identity)
        if previous_id is not None:
            _add_finding(
                findings,
                "processor_catalog",
                processor["_id"],
                "codename,sku,type",
                "uniqueness.processor_identity",
                "duplicate_record",
                "warning",
                "Processor catalog identity duplicates another record.",
                {"duplicate_of": str(previous_id)},
            )
        else:
            catalog_keys[identity] = processor["_id"]

    values_by_metric: dict[str, list[tuple[ObjectId, float]]] = defaultdict(list)
    for iteration in dataset.benchmark_iterations:
        for instance in iteration.get("instance_data") or []:
            for metric_name, value in (instance.get("metrics_info") or {}).items():
                if (
                    metric_name not in _NON_BENCHMARK_METRICS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    values_by_metric[metric_name].append(
                        (iteration["_id"], float(value))
                    )

    for metric_name, records in values_by_metric.items():
        if len(records) < 8:
            continue
        sorted_values = sorted(value for _, value in records)
        first_quartile = _percentile(sorted_values, 0.25)
        third_quartile = _percentile(sorted_values, 0.75)
        spread = third_quartile - first_quartile
        if spread == 0:
            continue
        lower_bound = first_quartile - 1.5 * spread
        upper_bound = third_quartile + 1.5 * spread
        for iteration_id, value in records:
            if value < lower_bound or value > upper_bound:
                _add_finding(
                    findings,
                    "benchmark_iterations",
                    iteration_id,
                    f"instance_data.metrics_info.{metric_name}",
                    "anomaly.metric_iqr",
                    "performance_anomaly",
                    "warning",
                    "Metric is outside the 1.5-IQR range for its metric group.",
                    value,
                    {"lower_bound": round(lower_bound, 3), "upper_bound": round(upper_bound, 3)},
                )


def analyze_dataset(
    dataset: GeneratedDataset,
    validators: dict[str, Any],
    database_name: str = "compute_benchmark_dw_synthetic",
) -> dict[str, Any]:
    documents_by_collection = dataset.documents_by_collection()
    profiles = {
        collection: profile_documents(documents)
        for collection, documents in documents_by_collection.items()
    }
    findings: list[dict[str, Any]] = []
    _schema_findings(dataset, validators, findings)
    _reference_findings(dataset, findings)
    _rule_findings(dataset, findings)

    labels = {
        (
            label["collection_name"],
            str(label["document_id"]),
            label["defect_type"],
        )
        for label in dataset.synthetic_defect_ground_truth
    }
    detected = {
        (
            finding["collection_name"],
            finding["document_id"],
            finding["defect_type"],
        )
        for finding in findings
    }
    matched = labels & detected
    missed = sorted(labels - detected)
    for finding in findings:
        finding["ground_truth_match"] = (
            finding["collection_name"],
            finding["document_id"],
            finding["defect_type"],
        ) in labels

    findings.sort(
        key=lambda item: (
            item["collection_name"],
            item["rule_id"],
            item["document_id"],
        )
    )
    return {
        "database": database_name,
        "read_only": True,
        "collection_profiles": profiles,
        "findings": findings,
        "ground_truth_evaluation": {
            "label_count": len(labels),
            "matched_labels": len(matched),
            "missed_labels": missed,
            "unlabeled_findings": sum(
                not finding["ground_truth_match"] for finding in findings
            ),
        },
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    finding_counts = Counter(finding["rule_id"] for finding in report["findings"])
    examples_by_rule: dict[str, dict[str, Any]] = {}
    for finding in report["findings"]:
        examples_by_rule.setdefault(
            finding["rule_id"],
            {
                key: finding[key]
                for key in (
                    "rule_id",
                    "defect_type",
                    "collection_name",
                    "document_id",
                    "field_path",
                    "message",
                    "ground_truth_match",
                )
            },
        )
    return {
        "database": report["database"],
        "read_only": report["read_only"],
        "collection_counts": {
            name: profile["document_count"]
            for name, profile in report["collection_profiles"].items()
        },
        "profiled_field_paths": {
            name: profile["field_path_count"]
            for name, profile in report["collection_profiles"].items()
        },
        "findings_by_rule": dict(sorted(finding_counts.items())),
        "ground_truth_evaluation": report["ground_truth_evaluation"],
        "ml_anomaly_detection": report["ml_anomaly_detection"][
            "ground_truth_evaluation"
        ]
        | {
            "model": report["ml_anomaly_detection"]["model"],
            "metric_group_count": report["ml_anomaly_detection"]["metric_group_count"],
            "scored_iteration_metric_count": report["ml_anomaly_detection"][
                "scored_iteration_metric_count"
            ],
            "candidate_count": report["ml_anomaly_detection"]["candidate_count"],
            "top_candidates": report["ml_anomaly_detection"]["top_candidates"][:5],
        },
        "finding_examples": list(examples_by_rule.values())[:10],
    }
