from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from football_ai.prediction.prediction_request import PredictionRequest
from football_ai.prediction.champion_prediction_service import (
    ChampionPredictionService,
)


@dataclass
class FakeChampion:
    model_name: str
    generation: int


@pytest.fixture
def prediction_request():
    return PredictionRequest(
        match_id="match-1",
        home_team_id="team-a",
        away_team_id="team-b",
    )


@pytest.fixture
def champion_registry():
    registry = Mock()
    registry.get_champion.return_value = FakeChampion(
        model_name="elo",
        generation=3,
    )
    return registry


@pytest.fixture
def model_manager():
    manager = Mock()
    model = Mock()
    model.predict.return_value = {
        "p_home": 0.55,
        "p_draw": 0.25,
        "p_away": 0.20,
    }
    manager.get.return_value = model
    manager.model = model
    return manager


@pytest.fixture
def service(champion_registry, model_manager):
    return ChampionPredictionService(
        champion_registry=champion_registry,
        model_manager=model_manager,
    )


def test_predict_uses_current_champion(
    service,
    champion_registry,
    model_manager,
    prediction_request,
):
    result = service.predict(prediction_request)

    champion_registry.get_champion.assert_called_once()
    model_manager.get.assert_called_once_with("elo")

    assert result.champion_name == "elo"
    assert result.champion_generation == 3


def test_predict_returns_probabilities(service, prediction_request):
    result = service.predict(prediction_request)

    assert result.probabilities == {
        "1": 0.55,
        "X": 0.25,
        "2": 0.20,
    }
    assert result.predicted_result == "1"
    assert result.confidence == 0.55


def test_predict_calls_model_with_correct_teams(
    service,
    model_manager,
    prediction_request,
):
    service.predict(prediction_request)

    model_manager.model.predict.assert_called_once_with(
        "team-a",
        "team-b",
    )


def test_predict_fails_without_champion(
    service,
    champion_registry,
    prediction_request,
):
    champion_registry.get_champion.return_value = None

    with pytest.raises(RuntimeError, match="not been initialized"):
        service.predict(prediction_request)


def test_predict_fails_when_champion_model_is_missing(
    service,
    model_manager,
    prediction_request,
):
    model_manager.get.return_value = None

    with pytest.raises(RuntimeError, match="not registered"):
        service.predict(prediction_request)


def test_predict_rejects_invalid_model_probabilities(
    service,
    model_manager,
    prediction_request,
):
    model_manager.model.predict.return_value = {
        "p_home": 0.8,
        "p_draw": 0.3,
        "p_away": 0.2,
    }

    with pytest.raises(ValueError, match="sum to 1"):
        service.predict(prediction_request)


def test_predict_rejects_missing_probability(
    service,
    model_manager,
    prediction_request,
):
    model_manager.model.predict.return_value = {
        "p_home": 0.5,
        "p_draw": 0.5,
    }

    with pytest.raises(ValueError, match="missing probabilities"):
        service.predict(prediction_request)


def test_predict_many_returns_all_results(service):
    requests = [
        PredictionRequest("match-1", "A", "B"),
        PredictionRequest("match-2", "C", "D"),
        PredictionRequest("match-3", "E", "F"),
    ]

    results = service.predict_many(requests)

    assert len(results) == 3
    assert [result.match_id for result in results] == [
        "match-1",
        "match-2",
        "match-3",
    ]


def test_predict_many_rejects_non_list(service):
    with pytest.raises(TypeError, match="list"):
        service.predict_many("not-a-list")


def test_request_rejects_empty_match_id():
    with pytest.raises(ValueError, match="Match ID"):
        PredictionRequest("", "A", "B")


def test_request_rejects_same_teams():
    with pytest.raises(ValueError, match="different"):
        PredictionRequest("match-1", "A", "A")


def test_request_rejects_empty_team_id():
    with pytest.raises(ValueError, match="Away team"):
        PredictionRequest("match-1", "A", "")