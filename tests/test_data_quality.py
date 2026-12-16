from __future__ import annotations

from pathlib import Path

from backend.app.synthetic_data.analyzer import analyze_dataset, profile_documents
from backend.app.synthetic_data.generator import generate_dataset
from backend.app.synthetic_data.ml_anomaly import detect_iteration_anomalies
from backend.app.synthetic_data.schema_validation import load_reference_validators


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"


def test_profiler_reports_nested_paths_missingness_and_dynamic_fields() -> None:
    documents = [
        {"_id": "1", "environment": "lab", "run_configs": {"threads": 8}},
        {"_id": "2", "run_configs": {"threads": 16, "batch": 4}},
    ]

    profile = profile_documents(documents)
    fields = {field["path"]: field for field in profile["fields"]}

    assert profile["document_count"] == 2
    assert fields["environment"]["documents_missing"] == 1
    assert fields["run_configs.threads"]["numeric_min"] == 8
    assert profile["dynamic_field_path_count"] == 2


def test_rules_detect_all_labeled_defects_and_check_aggregates() -> None:
    dataset = generate_dataset(
        SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"
    )
    report = analyze_dataset(
        dataset,
        load_reference_validators(SAMPLE_DATA),
    )

    assert report["ground_truth_evaluation"]["label_count"] == 8
    assert report["ground_truth_evaluation"]["matched_labels"] == 8
    assert report["ground_truth_evaluation"]["missed_labels"] == []
    assert any(
        finding["defect_type"] == "invalid_data_type"
        and finding["ground_truth_match"]
        for finding in report["findings"]
    )
    assert not any(
        finding["defect_type"] == "aggregation_mismatch"
        for finding in report["findings"]
    )


def test_isolation_forest_ranks_labeled_performance_anomaly_first() -> None:
    dataset = generate_dataset(
        SAMPLE_DATA / "compute_benchmark_data_dictionary_final_v2.xlsx"
    )

    report = detect_iteration_anomalies(dataset)

    assert report["metric_group_count"] == 5
    assert report["scored_iteration_metric_count"] == 300
    evaluation = report["ground_truth_evaluation"]
    assert evaluation["labeled_performance_anomalies"] == 1
    assert evaluation["detected_labeled_anomalies"] == 1
    assert evaluation["missed_labeled_anomalies"] == []
    assert evaluation["labeled_anomaly_ranks"][0]["rank_within_metric"] == 1
    assert report["candidate_count"] < report["scored_iteration_metric_count"]
