from datetime import datetime, timedelta, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.model_config import ModelConfig
from football_ai.training.model_training_pipeline import ModelTrainingPipeline


def make_matches(count=12, competition="League A"):
    teams = ["A", "B", "C", "D"]
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    matches = []

    for index in range(count):
        home = teams[index % len(teams)]
        away = teams[(index + 1) % len(teams)]

        matches.append(
            Match(
                match_id=str(index + 1),
                competition=competition,
                season="2025/26",
                kickoff=start + timedelta(days=index),
                home_team_id=home,
                away_team_id=away,
                status=MatchStatus.FINISHED,
                home_goals=index % 3,
                away_goals=(index + 1) % 3,
            )
        )

    return matches


def test_pipeline_trains_elo_model():
    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        matches=make_matches(),
        model_configs={
            "elo": ModelConfig("elo"),
        },
    )

    assert result.total_models == 1
    assert result.train_matches == 9
    assert result.test_matches == 3
    assert "elo" in result.predictions
    assert "accuracy" in result.metrics["elo"]


def test_pipeline_trains_multiple_models():
    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        matches=make_matches(),
        model_configs={
            "elo": ModelConfig("elo"),
            "poisson": ModelConfig("poisson"),
        },
    )

    assert result.total_models == 2
    assert set(result.predictions) == {"elo", "poisson"}
    assert set(result.metrics) == {"elo", "poisson"}


def test_pipeline_filters_competition():
    matches = make_matches(8, "League A")
    matches.extend(make_matches(4, "League B"))

    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        matches=matches,
        model_configs={"elo": ModelConfig("elo")},
        competition="League A",
    )

    assert result.train_matches + result.test_matches == 8


def test_pipeline_rejects_empty_model_configs():
    pipeline = ModelTrainingPipeline()

    with pytest.raises(ValueError, match="model_configs"):
        pipeline.run(make_matches(), {})


def test_pipeline_rejects_invalid_model_config():
    pipeline = ModelTrainingPipeline()

    with pytest.raises(TypeError, match="ModelConfig"):
        pipeline.run(
            make_matches(),
            {"elo": {}},
        )


def test_pipeline_requires_two_finished_matches():
    matches = make_matches(1)
    pipeline = ModelTrainingPipeline()

    with pytest.raises(ValueError, match="At least two"):
        pipeline.run(
            matches,
            {"elo": ModelConfig("elo")},
        )


def test_pipeline_predictions_preserve_match_ids():
    matches = make_matches(12)
    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        matches,
        {"elo": ModelConfig("elo")},
    )

    predicted_ids = set(result.predictions["elo"]["match_id"])
    all_ids = {match.match_id for match in matches}

    assert predicted_ids
    assert predicted_ids.issubset(all_ids)
    assert len(predicted_ids) == result.test_matches