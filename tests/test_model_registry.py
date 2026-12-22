
from datetime import datetime, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.elo.elo_model import EloModel
from football_ai.models.poisson.poisson_model import PoissonModel
from football_ai.models.model_registry import ModelRegistry


class InvalidModel:
    pass


class InvalidPredictionModel:
    def predict(self, home_team_id, away_team_id):
        return {
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.1,
        }


def make_match(match_id, home, away, home_goals, away_goals):
    return Match(
        match_id=match_id,
        competition="League A",
        season="2025/26",
        kickoff=datetime(
            2025, 1, 1, tzinfo=timezone.utc
        ),
        home_team_id=home,
        away_team_id=away,
        status=MatchStatus.FINISHED,
        home_goals=home_goals,
        away_goals=away_goals,
    )


@pytest.fixture
def registry():
    history = [
        make_match("1", "A", "B", 3, 0),
        make_match("2", "B", "A", 1, 1),
        make_match("3", "A", "C", 2, 1),
        make_match("4", "C", "B", 0, 2),
        make_match("5", "B", "C", 2, 2),
        make_match("6", "C", "A", 1, 3),
    ]

    elo = EloModel()
    poisson = PoissonModel().fit(history)

    result = ModelRegistry()
    result.register("elo", elo)
    result.register("poisson", poisson)

    return result


def test_register_and_list_models():
    registry = ModelRegistry()

    registry.register("elo", EloModel())

    assert registry.list_models() == ["elo"]


def test_get_registered_model(registry):
    model = registry.get("elo")

    assert isinstance(model, EloModel)


def test_duplicate_registration_is_rejected():
    registry = ModelRegistry()

    registry.register("elo", EloModel())

    with pytest.raises(ValueError):
        registry.register("elo", EloModel())


def test_empty_model_name_is_rejected():
    registry = ModelRegistry()

    with pytest.raises(ValueError):
        registry.register(" ", EloModel())


def test_model_without_predict_is_rejected():
    registry = ModelRegistry()

    with pytest.raises(TypeError):
        registry.register("invalid", InvalidModel())


def test_unknown_model_is_rejected():
    registry = ModelRegistry()

    with pytest.raises(KeyError):
        registry.get("unknown")


def test_unregister_model():
    registry = ModelRegistry()

    registry.register("elo", EloModel())
    registry.unregister("elo")

    assert registry.list_models() == []


def test_registry_predict_returns_valid_probabilities(registry):
    prediction = registry.predict("elo", "A", "B")

    assert prediction["model"] == "elo"

    total = (
        prediction["p_home"]
        + prediction["p_draw"]
        + prediction["p_away"]
    )

    assert total == pytest.approx(1.0)


def test_predict_all_runs_every_registered_model(registry):
    predictions = registry.predict_all("A", "B")

    assert set(predictions) == {"elo", "poisson"}

    for prediction in predictions.values():
        assert (
            prediction["p_home"]
            + prediction["p_draw"]
            + prediction["p_away"]
        ) == pytest.approx(1.0)


def test_invalid_probabilities_are_rejected():
    registry = ModelRegistry()
    registry.register(
        "invalid",
        InvalidPredictionModel(),
    )

    with pytest.raises(ValueError):
        registry.predict("invalid", "A", "B")
