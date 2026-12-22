
from datetime import datetime, timezone

import pandas as pd
import pytest

from football_ai.features.team_form import TeamFormFeatureBuilder
from football_ai.features.extended_team_form import (
    ExtendedTeamFormFeatureBuilder,
)
from football_ai.features.match_feature_builder import (
    MatchFeatureBuilder,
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
        str(tmp_path / "match_features.duckdb")
    )

    matches = [
        make_match("m1", 1, "A", "B", 2, 0),
        make_match("m2", 2, "C", "A", 1, 1),
        make_match("m3", 3, "B", "C", 0, 1),
        make_match(
            "target",
            5,
            "A",
            "B",
            None,
            None,
            MatchStatus.SCHEDULED,
        ),
        make_match("same-time", 5, "A", "C", 5, 0),
        make_match("future", 7, "A", "D", 4, 0),
    ]

    db.save_matches(matches)

    yield db
    db.close()


@pytest.fixture
def builder(database):
    repository = MatchRepository(database)

    team_form_builder = TeamFormFeatureBuilder(
        repository,
        window=5,
    )

    extended_form_builder = ExtendedTeamFormFeatureBuilder(
        repository,
        window=10,
    )

    return MatchFeatureBuilder(
        team_form_builder,
        extended_form_builder,
    )


def test_build_combines_both_feature_groups(builder):
    dataset = builder.build()

    assert "home_goals_for_avg_last5" in dataset.columns
    assert "home_goals_for_avg_last10" in dataset.columns
    assert "home_points_last10" in dataset.columns
    assert "away_streak_length_last10" in dataset.columns


def test_build_preserves_match_metadata_and_target(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["competition"] == "Test League"
    assert target["season"] == "2025/2026"
    assert pd.isna(target["target"])


def test_build_does_not_duplicate_matches(builder):
    dataset = builder.build()

    assert dataset["match_id"].is_unique
    assert len(dataset) == 6


def test_build_excludes_same_time_and_future_results(builder):
    dataset = builder.build()

    target = dataset[
        dataset["match_id"] == "target"
    ].iloc[0]

    assert target["home_matches_last5"] == 2
    assert target["home_goals_for_avg_last5"] == 1.5


def test_build_supports_selected_matches(builder, database):
    repository = MatchRepository(database)
    target = next(
        match
        for match in repository.get_all_matches()
        if match.match_id == "target"
    )

    dataset = builder.build([target])

    assert len(dataset) == 1
    assert dataset.iloc[0]["match_id"] == "target"


def test_build_returns_empty_dataframe_for_empty_input(builder):
    dataset = builder.build([])

    assert dataset.empty


def test_duplicate_match_ids_are_rejected():
    duplicate_dataset = pd.DataFrame({
        "match_id": ["match-1", "match-1"],
    })

    with pytest.raises(
        ValueError,
        match="duplicate match IDs",
    ):
        MatchFeatureBuilder._validate_unique_match_ids(
            duplicate_dataset,
            "Test dataset",
        )
