
from datetime import datetime, timezone

import pandas as pd
import pytest

from football_ai.features.team_form import TeamFormFeatureBuilder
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
    db = FootballDatabase(str(tmp_path / "features.duckdb"))

    matches = [
        make_match("m1", 1, "A", "B", 2, 0),
        make_match("m2", 3, "C", "A", 1, 1),
        make_match("m3", 5, "A", "D", 3, 1),
        make_match("m4", 7, "B", "A", 0, 2),
        make_match("m5", 9, "A", "C", 1, 0),
        make_match("m6", 11, "D", "A", 2, 2),
        make_match(
            "target",
            12,
            "A",
            "B",
            None,
            None,
            MatchStatus.SCHEDULED,
        ),
        make_match("same-time", 12, "A", "C", 5, 0),
        make_match("future", 15, "A", "D", 4, 0),
    ]

    db.save_matches(matches)

    yield db
    db.close()


@pytest.fixture
def builder(database):
    return TeamFormFeatureBuilder(
        MatchRepository(database)
    )


def test_build_creates_features_for_scheduled_match(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["target"] is None or target["target"] != "1"
    assert target["home_matches_last5"] == 5


def test_history_excludes_same_time_and_future_matches(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["home_matches_last5"] == 5
    assert target["home_goals_for_avg_last5"] == pytest.approx(1.8)


def test_calculates_wins_draws_and_losses(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["home_wins_last5"] == 3
    assert target["home_draws_last5"] == 2
    assert target["home_losses_last5"] == 0


def test_calculates_home_and_away_form_separately(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["home_at_home_matches_last5"] == 3
    assert target["away_away_matches_last5"] == 1


def test_empty_history_returns_zero_matches_and_no_averages(
    database,
):
    repository = MatchRepository(database)
    builder = TeamFormFeatureBuilder(repository)

    target = make_match(
        "new-target",
        20,
        "NEW_A",
        "NEW_B",
        None,
        None,
        MatchStatus.SCHEDULED,
    )

    dataset = builder.build([target])
    row = dataset.iloc[0]

    assert row["home_matches_last5"] == 0
    assert pd.isna(row["home_goals_for_avg_last5"])
