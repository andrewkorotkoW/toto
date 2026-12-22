from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from football_ai.prediction.prediction_request import PredictionRequest
from football_ai.prediction.champion_prediction_history_service import (
    ChampionPredictionHistoryService,
)


@pytest.fixture
def prediction_request():
    return PredictionRequest(
        match_id="match-1",
        home_team_id="A",
        away_team_id="B",
    )


@pytest.fixture
def prediction_service():
    service = Mock()
    service.predict.return_value = SimpleNamespace(
        match_id="match-1",
        home_team_id="A",
        away_team_id="B",
        champion_name="elo",
        champion_generation=2,
        probabilities={"1": 0.6, "X": 0.2, "2": 0.2},
        predicted_result="1",
        confidence=0.6,
        created_at=datetime.now(timezone.utc),
    )
    return service


@pytest.fixture
def history_repository():
    repository = Mock()
    repository.save.side_effect = lambda record: record
    return repository


@pytest.fixture
def history_service(prediction_service, history_repository):
    return ChampionPredictionHistoryService(
        prediction_service,
        history_repository,
    )


def test_predict_and_save_calls_prediction_service(
    history_service,
    prediction_service,
    prediction_request,
):
    history_service.predict_and_save(prediction_request)

    prediction_service.predict.assert_called_once_with(prediction_request)


def test_predict_and_save_persists_prediction(
    history_service,
    history_repository,
    prediction_request,
):
    record = history_service.predict_and_save(prediction_request)

    history_repository.save.assert_called_once()

    assert record.match_id == "match-1"
    assert record.champion_name == "elo"
    assert record.champion_generation == 2
    assert record.predicted_result == "1"
    assert record.prediction_id


def test_predict_and_save_generates_unique_ids(
    history_service,
    prediction_request,
):
    first = history_service.predict_and_save(prediction_request)
    second = history_service.predict_and_save(prediction_request)

    assert first.prediction_id != second.prediction_id


def test_record_actual_result_delegates_to_repository(
    history_service,
    history_repository,
):
    history_service.record_actual_result("prediction-1", "X")

    history_repository.record_actual_result.assert_called_once_with(
        prediction_id="prediction-1",
        actual_result="X",
    )


def test_get_match_history_delegates_to_repository(
    history_service,
    history_repository,
):
    history_service.get_match_history("match-1")

    history_repository.get_by_match_id.assert_called_once_with("match-1")


def test_get_all_history_delegates_to_repository(
    history_service,
    history_repository,
):
    history_service.get_all_history()

    history_repository.get_all.assert_called_once()