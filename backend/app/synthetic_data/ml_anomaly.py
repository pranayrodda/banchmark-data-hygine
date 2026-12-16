from __future__ import annotations

from collections import defaultdict
from typing import Any

from sklearn.ensemble import IsolationForest

from .generator import GeneratedDataset


_NON_BENCHMARK_METRICS = {"real", "sys", "user"}


def detect_iteration_anomalies(
    dataset: GeneratedDataset,
    seed: int = 20261216,
    contamination: str | float = 0.02,
) -> dict[str, Any]:
    """Rank numeric iteration metrics with per-metric, unsupervised Isolation Forests."""
    groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for iteration in dataset.benchmark_iterations:
        for instance in iteration.get("instance_data") or []:
            metrics = instance.get("metrics_info") or {}
            for metric_name, value in metrics.items():
                if (
                    metric_name not in _NON_BENCHMARK_METRICS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    groups[metric_name].append(
                        (str(iteration["_id"]), float(value))
                    )

    ground_truth = {
        str(label["document_id"])
        for label in dataset.synthetic_defect_ground_truth
        if label["defect_type"] == "performance_anomaly"
        and label["collection_name"] == "benchmark_iterations"
    }

    ranked: list[dict[str, Any]] = []
    top_by_metric: list[dict[str, Any]] = []
    for group_index, (metric_name, samples) in enumerate(sorted(groups.items())):
        if len(samples) < 8:
            continue
        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=seed + group_index,
        )
        values = [[value] for _, value in samples]
        model.fit(values)
        scores = model.score_samples(values)
        predictions = model.predict(values)
        group_results = [
            {
                "metric_name": metric_name,
                "iteration_id": iteration_id,
                "value": value,
                "anomaly_score": round(float(-score), 6),
                "candidate": bool(prediction == -1),
                "ground_truth_match": iteration_id in ground_truth,
            }
            for (iteration_id, value), score, prediction in zip(
                samples, scores, predictions
            )
        ]
        group_results.sort(
            key=lambda item: (-item["anomaly_score"], item["iteration_id"])
        )
        for rank, result in enumerate(group_results, start=1):
            result["rank_within_metric"] = rank
        top_by_metric.append(group_results[0])
        ranked.extend(group_results)

    detected = {
        result["iteration_id"]
        for result in ranked
        if result["candidate"] and result["ground_truth_match"]
    }
    return {
        "model": "IsolationForest",
        "method": "unsupervised, fit separately per numeric benchmark metric",
        "score_note": "Higher anomaly_score means more isolated; it is not a probability.",
        "metric_group_count": len(
            {result["metric_name"] for result in ranked}
        ),
        "scored_iteration_metric_count": len(ranked),
        "candidate_count": sum(result["candidate"] for result in ranked),
        "ground_truth_evaluation": {
            "labeled_performance_anomalies": len(ground_truth),
            "detected_labeled_anomalies": len(detected),
            "missed_labeled_anomalies": sorted(ground_truth - detected),
            "labeled_anomaly_ranks": [
                {
                    "iteration_id": result["iteration_id"],
                    "metric_name": result["metric_name"],
                    "rank_within_metric": result["rank_within_metric"],
                    "candidate": result["candidate"],
                }
                for result in ranked
                if result["ground_truth_match"]
            ],
        },
        "top_candidates": top_by_metric,
        "candidates": [result for result in ranked if result["candidate"]],
    }
