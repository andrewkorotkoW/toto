
import pytest

from football_ai.prediction.performance_comparison import PerformanceComparison
from football_ai.prediction.performance_metrics import PerformanceMetrics
from football_ai.prediction.performance_window import PerformanceWindow


def make_window(name, accuracy, log_loss, brier_score):
    metrics = PerformanceMetrics(
        total_predictions=10,
        correct_predictions=round(accuracy * 10),
        incorrect_predictions=10 - round(accuracy * 10),
        accuracy=accuracy,
        log_loss=log_loss,
        brier_score=brier_score,
    )

    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)

    return PerformanceWindow(
        window_name=name,
        start_at=now,
        end_at=now,
        metrics=metrics,
    )


def test_comparison_calculates_metric_changes():
    baseline = make_window("baseline", 0.7, 0.6, 0.3)
    current = make_window("current", 0.6, 0.8, 0.4)

    comparison = PerformanceComparison.compare(baseline, current)

    assert comparison.accuracy_change == pytest.approx(-0.1)
    assert comparison.log_loss_change == pytest.approx(0.2)
    assert comparison.brier_score_change == pytest.approx(0.1)


def test_comparison_detects_degradation():
    baseline = make_window("baseline", 0.7, 0.6, 0.3)
    current = make_window("current", 0.6, 0.8, 0.4)

    comparison = PerformanceComparison.compare(baseline, current)

    assert comparison.accuracy_degraded is True
    assert comparison.log_loss_degraded is True
    assert comparison.brier_score_degraded is True


def test_comparison_detects_improvement():
    baseline = make_window("baseline", 0.6, 0.8, 0.4)
    current = make_window("current", 0.8, 0.5, 0.2)

    comparison = PerformanceComparison.compare(baseline, current)

    assert comparison.accuracy_degraded is False
    assert comparison.log_loss_degraded is False
    assert comparison.brier_score_degraded is False


def test_comparison_preserves_windows():
    baseline = make_window("baseline", 0.7, 0.6, 0.3)
    current = make_window("current", 0.6, 0.8, 0.4)

    comparison = PerformanceComparison.compare(baseline, current)

    assert comparison.baseline == baseline
    assert comparison.current == current
