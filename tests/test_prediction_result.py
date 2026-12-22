from datetime import datetime, timezone

import pytest

from football_ai.prediction.prediction_request import PredictionRequest
from football_ai.prediction.prediction_result import PredictionResult


@pytest.fixture
def prediction_request():
    return PredictionRequest(
        match_id="match-1",
        home_team_id="team-a",
        away_team_id="team-b",
    )


@pytest.fixture
def probabilities():
    return {"1": 0.55, "X": 0.25, "2": 0.20}


def test_result_is_created_with_valid_data(prediction_request, probabilities):
    result = PredictionResult.create(
        request=prediction_request,
        champion_name="elo",
        champion_generation=1,
        probabilities=probabilities,
    )

    assert result.match_id == "match-1"
    assert result.champion_name == "elo"
    assert result.champion_generation == 1
    assert result.predicted_result == "1"
    assert result.confidence == 0.55
    assert result.created_at.tzinfo is not None


def test_result_preserves_probabilities(prediction_request, probabilities):
    result = PredictionResult.create(
        request=prediction_request,
        champion_name="elo",
        champion_generation=1,
        probabilities=probabilities,
    )

    assert result.probabilities == probabilities


def test_result_does_not_share_probability_dictionary(
    prediction_request,
    probabilities,
):
    result = PredictionResult.create(
        request=prediction_request,
        champion_name="elo",
        champion_generation=1,
        probabilities=probabilities,
    )

    probabilities["1"] = 0.10

    assert result.probabilities["1"] == 0.55


def test_result_rejects_invalid_probability_sum(prediction_request):
    with pytest.raises(ValueError, match="sum to 1"):
        PredictionResult.create(
            request=prediction_request,
            champion_name="elo",
            champion_generation=1,
            probabilities={"1": 0.5, "X": 0.3, "2": 0.3},
        )


def test_result_rejects_negative_probability(prediction_request):
    with pytest.raises(ValueError, match="between 0 and 1"):
        PredictionResult.create(
            request=prediction_request,
            champion_name="elo",
            champion_generation=1,
            probabilities={"1": -0.1, "X": 0.5, "2": 0.6},
        )


def test_result_rejects_invalid_generation(
    prediction_request,
    probabilities,
):
    with pytest.raises(ValueError, match="generation"):
        PredictionResult.create(
            request=prediction_request,
            champion_name="elo",
            champion_generation=0,
            probabilities=probabilities,
        )


def test_result_rejects_naive_datetime():
    with pytest.raises(ValueError, match="timezone"):
        PredictionResult(
            match_id="match-1",
            home_team_id="A",
            away_team_id="B",
            champion_name="elo",
            champion_generation=1,
            probabilities={"1": 0.5, "X": 0.3, "2": 0.2},
            predicted_result="1",
            confidence=0.5,
            created_at=datetime(2026, 1, 1),
        )


def test_result_rejects_wrong_confidence(
    prediction_request,
    probabilities,
):
    with pytest.raises(ValueError, match="Confidence"):
        PredictionResult(
            match_id=prediction_request.match_id,
            home_team_id=prediction_request.home_team_id,
            away_team_id=prediction_request.away_team_id,
            champion_name="elo",
            champion_generation=1,
            probabilities=probabilities,
            predicted_result="1",
            confidence=0.2,
            created_at=datetime.now(timezone.utc),
        )