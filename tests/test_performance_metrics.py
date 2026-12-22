from datetime import datetime, timezone

import pytest

from football_ai.prediction.performance_metrics import PerformanceMetrics
from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)


def make_record(
    prediction_id,
    probabilities,
    actual_result="1",
):
    predicted_result = max(
        ("1", "X", "2"),
        key=lambda outcome: probabilities[outcome],
    )

    return PredictionHistoryRecord(
        prediction_id=prediction_id,
        match_id=f"match-{prediction_id}",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=1,
        probabilities=probabilities,
        predicted_result=predicted_result,
        confidence=probabilities[predicted_result],
        created_at=datetime.now(timezone.utc),
        actual_result=actual_result,
        evaluated_at=datetime.now(timezone.utc),
    )


def test_calculates_perfect_accuracy():
    records = [
        make_record("1", {"1": 0.8, "X": 0.1, "2": 0.1}),
        make_record("2", {"1": 0.7, "X": 0.2, "2": 0.1}),
    ]

    metrics = PerformanceMetrics.calculate(records)

    assert metrics.total_predictions == 2
    assert metrics.correct_predictions == 2
    assert metrics.incorrect_predictions == 0
    assert metrics.accuracy == 1.0


def test_calculates_zero_accuracy():
    records = [
        make_record(
            "1",
            {"1": 0.1, "X": 0.1, "2": 0.8},
            actual_result="1",
        ),
    ]

    metrics = PerformanceMetrics.calculate(records)

    assert metrics.accuracy == 0.0
    assert metrics.correct_predictions == 0
    assert metrics.incorrect_predictions == 1


def test_calculates_log_loss():
    records = [
        make_record("1", {"1": 0.8, "X": 0.1, "2": 0.1}),
    ]

    metrics = PerformanceMetrics.calculate(records)

    assert metrics.log_loss == pytest.approx(-__import__("math").log(0.8))


def test_calculates_brier_score():
    records = [
        make_record("1", {"1": 0.8, "X": 0.1, "2": 0.1}),
    ]

    metrics = PerformanceMetrics.calculate(records)

    assert metrics.brier_score == pytest.approx(0.06)


def test_rejects_empty_records():
    with pytest.raises(ValueError, match="without records"):
        PerformanceMetrics.calculate([])


def test_rejects_pending_records():
    record = PredictionHistoryRecord(
        prediction_id="1",
        match_id="m1",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=1,
        probabilities={"1": 0.6, "X": 0.2, "2": 0.2},
        predicted_result="1",
        confidence=0.6,
        created_at=datetime.now(timezone.utc),
    )

    with pytest.raises(ValueError, match="must be evaluated"):
        PerformanceMetrics.calculate([record])