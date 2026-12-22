from datetime import datetime, timezone

import pytest

from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)


@pytest.fixture
def history_record():
    return PredictionHistoryRecord(
        prediction_id="prediction-1",
        match_id="match-1",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=1,
        probabilities={"1": 0.6, "X": 0.2, "2": 0.2},
        predicted_result="1",
        confidence=0.6,
        created_at=datetime.now(timezone.utc),
    )


def test_record_is_created(history_record):
    assert history_record.prediction_id == "prediction-1"
    assert history_record.match_id == "match-1"
    assert history_record.is_evaluated is False
    assert history_record.is_correct is None


def test_record_preserves_probabilities(history_record):
    assert history_record.probabilities == {
        "1": 0.6,
        "X": 0.2,
        "2": 0.2,
    }


def test_record_does_not_share_probability_dictionary():
    probabilities = {"1": 0.6, "X": 0.2, "2": 0.2}

    record = PredictionHistoryRecord(
        prediction_id="p1",
        match_id="m1",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=1,
        probabilities=probabilities,
        predicted_result="1",
        confidence=0.6,
        created_at=datetime.now(timezone.utc),
    )

    probabilities["1"] = 0.1

    assert record.probabilities["1"] == 0.6


def test_record_detects_correct_prediction(history_record):
    evaluated = PredictionHistoryRecord(
        **{
            **history_record.__dict__,
            "actual_result": "1",
            "evaluated_at": datetime.now(timezone.utc),
        }
    )

    assert evaluated.is_evaluated is True
    assert evaluated.is_correct is True


def test_record_detects_incorrect_prediction(history_record):
    evaluated = PredictionHistoryRecord(
        **{
            **history_record.__dict__,
            "actual_result": "2",
            "evaluated_at": datetime.now(timezone.utc),
        }
    )

    assert evaluated.is_correct is False


def test_record_rejects_invalid_probability_sum(history_record):
    with pytest.raises(ValueError, match="sum to 1"):
        PredictionHistoryRecord(
            **{
                **history_record.__dict__,
                "probabilities": {"1": 0.5, "X": 0.3, "2": 0.3},
            }
        )


def test_record_rejects_evaluation_without_timestamp(history_record):
    with pytest.raises(ValueError, match="Evaluated at"):
        PredictionHistoryRecord(
            **{
                **history_record.__dict__,
                "actual_result": "1",
            }
        )