from datetime import datetime, timedelta, timezone

import pytest

from football_ai.prediction.monitoring_config import MonitoringConfig
from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)
from football_ai.prediction.prediction_performance_monitor import (
    PredictionPerformanceMonitor,
)


def make_record(
    index,
    champion_generation=1,
    degraded=False,
    evaluated=True,
):
    created_at = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
        minutes=index
    )

    probabilities = (
        {"1": 0.1, "X": 0.1, "2": 0.8}
        if degraded
        else {"1": 0.9, "X": 0.05, "2": 0.05}
    )

    predicted_result = "2" if degraded else "1"

    return PredictionHistoryRecord(
        prediction_id=f"prediction-{index}",
        match_id=f"match-{index}",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=champion_generation,
        probabilities=probabilities,
        predicted_result=predicted_result,
        confidence=probabilities[predicted_result],
        created_at=created_at,
        actual_result="1" if evaluated else None,
        evaluated_at=created_at if evaluated else None,
    )


@pytest.fixture
def monitor():
    return PredictionPerformanceMonitor(
        MonitoringConfig(
            window_size=10,
            min_samples=5,
            accuracy_drop_threshold=0.05,
            log_loss_increase_threshold=0.1,
            brier_score_increase_threshold=0.05,
        )
    )


def test_monitor_detects_degradation(monitor):
    records = [
        make_record(index, degraded=index >= 10)
        for index in range(20)
    ]

    report = monitor.monitor(records, "elo", 1)

    assert report.status == "warning"
    assert report.has_alerts is True
    assert report.comparison.has_degradation is True


def test_monitor_returns_healthy_status(monitor):
    records = [
        make_record(index)
        for index in range(20)
    ]

    report = monitor.monitor(records, "elo", 1)

    assert report.status == "healthy"
    assert report.has_alerts is False
    assert report.comparison.has_degradation is False


def test_monitor_creates_two_windows(monitor):
    records = [
        make_record(index)
        for index in range(20)
    ]

    report = monitor.monitor(records, "elo", 1)

    assert report.baseline_window.window_name == "baseline"
    assert report.current_window.window_name == "current"
    assert report.baseline_window.metrics.total_predictions == 10
    assert report.current_window.metrics.total_predictions == 10


def test_monitor_reports_insufficient_data(monitor):
    records = [
        make_record(index)
        for index in range(9)
    ]

    report = monitor.monitor(records, "elo", 1)

    assert report.status == "insufficient_data"
    assert report.comparison is None
    assert report.current_window is None


def test_monitor_counts_pending_predictions(monitor):
    records = [
        make_record(index)
        for index in range(20)
    ]
    records.append(make_record(20, evaluated=False))

    report = monitor.monitor(records, "elo", 1)

    assert report.total_predictions == 21
    assert report.evaluated_predictions == 20
    assert report.pending_predictions == 1


def test_monitor_filters_champion_generation(monitor):
    records = [
        make_record(index, champion_generation=1)
        for index in range(20)
    ]
    records.extend(
        make_record(index + 100, champion_generation=2)
        for index in range(20)
    )

    report = monitor.monitor(records, "elo", 1)

    assert report.total_predictions == 20
    assert report.champion_generation == 1


def test_monitor_rejects_empty_champion_name(monitor):
    with pytest.raises(ValueError, match="Champion name"):
        monitor.monitor([], "", 1)


def test_monitor_rejects_invalid_generation(monitor):
    with pytest.raises(ValueError, match="generation"):
        monitor.monitor([], "elo", 0)