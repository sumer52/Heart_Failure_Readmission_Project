"""Process-local aggregate telemetry; never stores request features or rows."""

from __future__ import annotations

from collections import Counter
from threading import Lock
from typing import Any


class AggregateMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: Counter[str] = Counter()
        self._errors: Counter[str] = Counter()
        self._latency_ms: list[float] = []
        self._probability_bins = [0] * 10
        self._support_warnings = 0
        self._model_versions: Counter[str] = Counter()

    def record_request(self, route: str, status: int, latency_ms: float) -> None:
        with self._lock:
            self._requests[route] += 1
            if status >= 400:
                self._errors[route] += 1
            self._latency_ms.append(max(0.0, float(latency_ms)))
            if len(self._latency_ms) > 10000:
                del self._latency_ms[:5000]

    def record_prediction(self, probability: float, model_version: str, warning_count: int) -> None:
        index = min(9, max(0, int(float(probability) * 10)))
        with self._lock:
            self._probability_bins[index] += 1
            self._support_warnings += int(warning_count > 0)
            self._model_versions[str(model_version)] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            ordered = sorted(self._latency_ms)
            p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else None
            return {
                "requests_by_route": dict(self._requests),
                "errors_by_route": dict(self._errors),
                "latency_ms_p95_recent": p95,
                "prediction_probability_histogram_bins": [
                    {"lower_inclusive": i / 10, "upper_exclusive": (i + 1) / 10, "count": count}
                    for i, count in enumerate(self._probability_bins)
                ],
                "predictions_by_model_version": dict(self._model_versions),
                "requests_with_empirical_support_warning": self._support_warnings,
                "privacy_note": "Aggregate process-local metrics only; no raw features, records, or per-record predictions are retained.",
            }
