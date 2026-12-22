from datetime import datetime, timezone

import pytest

from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)
from football_ai.prediction.champion_prediction_analyzer import (
    ChampionPredictionAnalyzer,
)


@pytest.fixture
def evaluated_records():
    now = datetime.now(timezone.utc)

    return [
        PredictionHistoryRecord(
            prediction_id="p1",
            match_id="m1",
            home_team_id="A",
            away_team_id="B",
            champion_name="elo",
            champion_generation=1,
            probabilities={"1": 0.6, "X": 0.2, "2": 0.2},
            predicted_result="1",
            confidence=0.6,
            created_at=now,
            actual_result="1",
            evaluated_at=now,
        ),
        PredictionHistoryRecord(
            prediction_id="p2",
            match_id="m2",
            home_team_id="C",
            away_team_id="D",
            champion_name="elo",
            champion_generation=1,
            probabilities={"1": 0.2, "X": 0.3, "2": 0.5},
            predicted_result="2",
            confidence=0.5,
            created_at=now,
            actual_result="1",
            evaluated_at=now,
        ),
        PredictionHistoryRecord(
            prediction_id="p3",
            match_id="m3",
            home_team_id="E",
            away_team_id="F",
            champion_name="elo",
            champion_generation=2,
            probabilities={"1": 0.2, "X": 0.6, "2": 0.2},
            predicted_result="X",
            confidence=0.6,
            created_at=now,
            actual_result="X",
            evaluated_at=now,
        ),
    ]


def test_analyzer_counts_predictions(evaluated_records):
    analyzer = ChampionPredictionAnalyzer()

    report = analyzer.analyze(evaluated_records)

    assert report.total_predictions == 3
    assert report.evaluated_predictions == 3
    assert report.pending_predictions == 0


def test_analyzer_calculates_overall_accuracy(evaluated_records):
    report = ChampionPredictionAnalyzer().analyze(evaluated_records)

    assert report.overall_accuracy == pytest.approx(2 / 3)


def test_analyzer_separates_champion_generations(evaluated_records):
    report = ChampionPredictionAnalyzer().analyze(evaluated_records)

    assert len(report.champion_metrics) == 2

    first = report.get_champion_metrics("elo", 1)
    second = report.get_champion_metrics("elo", 2)

    assert first.total_predictions == 2
    assert first.correct_predictions == 1
    assert first.incorrect_predictions == 1

    assert second.total_predictions == 1
    assert second.correct_predictions == 1


def test_analyzer_calculates_quality_metrics(evaluated_records):
    report = ChampionPredictionAnalyzer().analyze(evaluated_records)

    metrics = report.get_champion_metrics("elo", 1)

    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.log_loss > 0
    assert metrics.brier_score > 0


def test_analyzer_handles_pending_predictions(evaluated_records):
    pending = PredictionHistoryRecord(
        prediction_id="p4",
        match_id="m4",
        home_team_id="G",
        away_team_id="H",
        champion_name="elo",
        champion_generation=2,
        probabilities={"1": 0.4, "X": 0.3, "2": 0.3},
        predicted_result="1",
        confidence=0.4,
        created_at=datetime.now(timezone.utc),
    )

    report = ChampionPredictionAnalyzer().analyze(
        evaluated_records + [pending]
    )

    assert report.total_predictions == 4
    assert report.evaluated_predictions == 3
    assert report.pending_predictions == 1


def test_analyzer_handles_empty_history():
    report = ChampionPredictionAnalyzer().analyze([])

    assert report.total_predictions == 0
    assert report.evaluated_predictions == 0
    assert report.pending_predictions == 0
    assert report.overall_accuracy is None
    assert report.champion_metrics == ()


def test_analyzer_returns_none_for_unknown_champion(evaluated_records):
    report = ChampionPredictionAnalyzer().analyze(evaluated_records)

    assert report.get_champion_metrics("unknown", 1) is None