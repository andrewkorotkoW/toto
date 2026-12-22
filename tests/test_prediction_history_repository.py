from datetime import datetime, timezone

import pytest

from football_ai.prediction.prediction_history_database import (
    PredictionHistoryDatabase,
)
from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)
from football_ai.prediction.prediction_history_repository import (
    PredictionHistoryRepository,
)


@pytest.fixture
def database():
    db = PredictionHistoryDatabase()
    yield db
    db.close()


@pytest.fixture
def repository(database):
    return PredictionHistoryRepository(database)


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


def test_repository_saves_and_reads_record(repository, history_record):
    repository.save(history_record)

    result = repository.get_by_id("prediction-1")

    assert result == history_record


def test_repository_returns_none_for_unknown_id(repository):
    assert repository.get_by_id("missing") is None


def test_repository_keeps_multiple_predictions_for_same_match(
    repository,
    history_record,
):
    repository.save(history_record)

    second = PredictionHistoryRecord(
        **{
            **history_record.__dict__,
            "prediction_id": "prediction-2",
            "champion_name": "poisson",
            "champion_generation": 2,
        }
    )

    repository.save(second)

    results = repository.get_by_match_id("match-1")

    assert len(results) == 2
    assert {record.prediction_id for record in results} == {
        "prediction-1",
        "prediction-2",
    }


def test_repository_returns_all_records(repository, history_record):
    repository.save(history_record)

    assert len(repository.get_all()) == 1


def test_repository_records_actual_result(repository, history_record):
    repository.save(history_record)

    evaluated = repository.record_actual_result(
        "prediction-1",
        "1",
    )

    assert evaluated.actual_result == "1"
    assert evaluated.is_correct is True
    assert evaluated.evaluated_at is not None


def test_repository_rejects_invalid_actual_result(
    repository,
    history_record,
):
    repository.save(history_record)

    with pytest.raises(ValueError, match="Actual result"):
        repository.record_actual_result(
            "prediction-1",
            "invalid",
        )


def test_repository_rejects_unknown_prediction(repository):
    with pytest.raises(ValueError, match="not found"):
        repository.record_actual_result("missing", "1")


def test_repository_prevents_evaluating_twice(
    repository,
    history_record,
):
    repository.save(history_record)
    repository.record_actual_result("prediction-1", "1")

    with pytest.raises(ValueError, match="already been evaluated"):
        repository.record_actual_result("prediction-1", "2")


def test_repository_rejects_wrong_record_type(repository):
    with pytest.raises(TypeError, match="PredictionHistoryRecord"):
        repository.save({"prediction_id": "p1"})