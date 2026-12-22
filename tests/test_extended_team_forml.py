
from datetime import datetime, timezone

import pandas as pd
import pytest

from football_ai.features.extended_team_form import (
    ExtendedTeamFormFeatureBuilder,
)
from football_ai.ingestion.database import FootballDatabase
from football_ai.ingestion.match_repository import MatchRepository
from football_ai.match import Match, MatchStatus


def make_match(
    match_id,
    day,
    home,
    away,
    home_goals,
    away_goals,
    status=MatchStatus.FINISHED,
):
    return Match(
        match_id=match_id,
        competition="Test League",
        season="2025/2026",
        kickoff=datetime(
            2025, 10, day, tzinfo=timezone.utc
        ),
        home_team_id=home,
        away_team_id=away,
        status=status,
        home_goals=home_goals,
        away_goals=away_goals,
    )


@pytest.fixture
def database(tmp_path):
    db = FootballDatabase(
        str(tmp_path / "extended_features.duckdb")
    )

    matches = [
        make_match("b1", 1, "B", "C", 1, 0),
        make_match("b2", 2, "D", "B", 0, 0),
        make_match("e1", 2, "F", "E", 2, 0),
        make_match("a1", 3, "A", "B", 2, 0),
        make_match("a2", 4, "E", "A", 1, 1),
        make_match(
            "target",
            5,
            "A",
            "X",
            None,
            None,
            MatchStatus.SCHEDULED,
        ),
        make_match("same-time", 5, "A", "Z", 5, 0),
        make_match("future", 6, "A", "Y", 4, 0),
    ]

    db.save_matches(matches)

    yield db
    db.close()


@pytest.fixture
def builder(database):
    return ExtendedTeamFormFeatureBuilder(
        MatchRepository(database)
    )


def get_target(dataset):
    return dataset[
        dataset["match_id"] == "target"
    ].iloc[0]


def test_calculates_recent_team_results(builder):
    row = get_target(builder.build())

    assert row["home_matches_last10"] == 2
    assert row["home_wins_last10"] == 1
    assert row["home_draws_last10"] == 1
    assert row["home_losses_last10"] == 0
    assert row["home_points_last10"] == 4
    assert row["home_points_per_match_last10"] == 2


def test_calculates_current_result_streak(builder):
    row = get_target(builder.build())

    assert row["home_streak_type_last10"] == "D"
    assert row["home_streak_length_last10"] == 1


def test_calculates_goal_difference_and_stability(builder):
    row = get_target(builder.build())

    assert row["home_goal_difference_avg_last10"] == 1
    assert row["home_goal_difference_std_last10"] == 1


def test_calculates_opponent_strength_using_past_data(builder):
    row = get_target(builder.build())

    # B had 4 points in 2 matches before playing A.
    # E had 0 points in 1 match before playing A.
    assert row["home_opponent_strength_avg_last10"] == 1
    assert row["home_opponents_with_history_last10"] == 2


def test_excludes_same_time_and_future_matches(builder):
    row = get_target(builder.build())

    assert row["home_matches_last10"] == 2
    assert row["home_goals_for_avg_last10"] == 1.5


def test_empty_history_returns_empty_statistics(
    database,
):
    repository = MatchRepository(database)
    builder = ExtendedTeamFormFeatureBuilder(repository)

    target = make_match(
        "new-target",
        20,
        "NEW_A",
        "NEW_B",
        None,
        None,
        MatchStatus.SCHEDULED,
    )

    row = builder.build([target]).iloc[0]

    assert row["home_matches_last10"] == 0
    assert row["home_wins_last10"] == 0
    assert row["home_streak_length_last10"] == 0
    assert pd.isna(row["home_points_per_match_last10"])
    assert pd.isna(row["home_opponent_strength_avg_last10"])
