import pytest

from football_ai.prediction.performance_alert import PerformanceAlert
from football_ai.prediction.performance_monitoring_report import (
    PerformanceMonitoringReport,
)


def make_report(
    status="healthy",
    alerts=(),
    total=20,
    evaluated=20,
    pending=0,
):
    return PerformanceMonitoringReport(
        champion_name="elo",
        champion_generation=1,
        total_predictions=total,
        evaluated_predictions=evaluated,
        pending_predictions=pending,
        current_window=None,
        baseline_window=None,
        comparison=None,
        alerts=tuple(alerts),
        status=status,
    )


def test_alert_is_created():
    alert = PerformanceAlert(
        metric_name="accuracy",
        severity="warning",
        observed_change=0.1,
        threshold=0.05,
        message="Accuracy has decreased",
    )

    assert alert.metric_name == "accuracy"
    assert alert.severity == "warning"
    assert alert.observed_change == 0.1


def test_alert_rejects_invalid_severity():
    with pytest.raises(ValueError, match="severity"):
        PerformanceAlert(
            metric_name="accuracy",
            severity="unknown",
            observed_change=0.1,
            threshold=0.05,
            message="Invalid severity",
        )


def test_report_detects_alerts():
    alert = PerformanceAlert(
        metric_name="accuracy",
        severity="warning",
        observed_change=0.1,
        threshold=0.05,
        message="Accuracy has decreased",
    )

    report = make_report(status="warning", alerts=(alert,))

    assert report.has_alerts is True
    assert report.status == "warning"


def test_report_without_alerts():
    report = make_report()

    assert report.has_alerts is False
    assert report.is_monitoring_ready is True


def test_report_insufficient_data():
    report = make_report(
        status="insufficient_data",
        total=5,
        evaluated=5,
    )

    assert report.is_monitoring_ready is False


def test_report_rejects_inconsistent_counts():
    with pytest.raises(ValueError, match="do not match"):
        make_report(
            total=20,
            evaluated=15,
            pending=2,
        )


def test_report_rejects_invalid_status():
    with pytest.raises(ValueError, match="status"):
        make_report(status="unknown")