from datetime import datetime, timedelta, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.model_config import ModelConfig
from football_ai.training.model_training_pipeline import ModelTrainingPipeline


def make_match(index):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return Match(
        match_id=str(index),
        competition="League A",
        season="2025/26",
        kickoff=start + timedelta(days=index),
        home_team_id="A",
        away_team_id="B",
        status=MatchStatus.FINISHED,
        home_goals=index % 3,
        away_goals=(index + 1) % 3,
    )


def test_pipeline_rejects_duplicate_match_ids():
    matches = [make_match(1), make_match(1)]
    pipeline = ModelTrainingPipeline()

    with pytest.raises(ValueError, match="unique"):
        pipeline.run(
            matches,
            {"elo": ModelConfig("elo")},
        )


def test_pipeline_rejects_invalid_model_name():
    pipeline = ModelTrainingPipeline()

    with pytest.raises(ValueError, match="names"):
        pipeline.run(
            [make_match(index) for index in range(1, 8)],
            {"": ModelConfig("elo")},
        )


def test_pipeline_rejects_non_dictionary_configs():
    pipeline = ModelTrainingPipeline()

    with pytest.raises(ValueError, match="model_configs"):
        pipeline.run(
            [make_match(index) for index in range(1, 8)],
            None,
        )


def test_pipeline_uses_only_finished_matches():
    matches = [make_match(index) for index in range(1, 9)]

    scheduled = Match(
        match_id="scheduled",
        competition="League A",
        season="2025/26",
        kickoff=datetime(2026, 1, 1, tzinfo=timezone.utc),
        home_team_id="A",
        away_team_id="B",
        status=MatchStatus.SCHEDULED,
    )

    matches.append(scheduled)

    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        matches,
        {"elo": ModelConfig("elo")},
    )

    assert result.train_matches + result.test_matches == 8
    assert result.skipped_matches == 0


def test_pipeline_result_contains_probability_columns():
    pipeline = ModelTrainingPipeline(test_size=0.25)

    result = pipeline.run(
        [make_match(index) for index in range(1, 9)],
        {"elo": ModelConfig("elo")},
    )

    columns = set(result.predictions["elo"].columns)

    assert {
        "match_id",
        "kickoff",
        "target",
        "p_home",
        "p_draw",
        "p_away",
    }.issubset(columns)