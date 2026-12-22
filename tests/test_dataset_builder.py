from datetime import datetime, timezone

import pytest

from football_ai.ingestion.database import FootballDatabase
from football_ai.ingestion.match_repository import MatchRepository
from football_ai.match import Match, MatchStatus
from football_ai.training.dataset_builder import TrainingDatasetBuilder


@pytest.fixture
def database(tmp_path):
    db = FootballDatabase(str(tmp_path / "dataset.duckdb"))

    matches = [
        Match(
            match_id="match-3",
            competition="La Liga",
            season="2025/2026",
            kickoff=datetime(2025, 10, 10, tzinfo=timezone.utc),
            home_team_id="team-3",
            away_team_id="team-4",
            status=MatchStatus.FINISHED,
            home_goals=0,
            away_goals=2,
        ),
        Match(
            match_id="match-1",
            competition="Premier League",
            season="2025/2026",
            kickoff=datetime(2025, 10, 1, tzinfo=timezone.utc),
            home_team_id="team-1",
            away_team_id="team-2",
            status=MatchStatus.FINISHED,
            home_goals=2,
            away_goals=1,
        ),
        Match(
            match_id="match-2",
            competition="Premier League",
            season="2025/2026",
            kickoff=datetime(2025, 10, 5, tzinfo=timezone.utc),
            home_team_id="team-2",
            away_team_id="team-1",
            status=MatchStatus.FINISHED,
            home_goals=1,
            away_goals=1,
        ),
        Match(
            match_id="match-4",
            competition="Premier League",
            season="2025/2026",
            kickoff=datetime(2025, 10, 15, tzinfo=timezone.utc),
            home_team_id="team-1",
            away_team_id="team-3",
            status=MatchStatus.SCHEDULED,
        ),
    ]

    db.save_matches(matches)

    yield db
    db.close()


@pytest.fixture
def builder(database):
    repository = MatchRepository(database)
    return TrainingDatasetBuilder(repository)


def test_build_contains_only_finished_matches(builder):
    dataset = builder.build()

    assert len(dataset) == 3
    assert "match-4" not in dataset["match_id"].values


def test_build_calculates_correct_targets(builder):
    dataset = builder.build()

    targets = dict(zip(dataset["match_id"], dataset["target"]))

    assert targets["match-1"] == "1"
    assert targets["match-2"] == "X"
    assert targets["match-3"] == "2"


def test_build_sorts_matches_chronologically(builder):
    dataset = builder.build()

    assert list(dataset["match_id"]) == [
        "match-1",
        "match-2",
        "match-3",
    ]


def test_build_filters_by_competition_and_season(builder):
    dataset = builder.build(
        competition="Premier League",
        season="2025/2026",
    )

    assert len(dataset) == 2
    assert set(dataset["competition"]) == {"Premier League"}
    assert set(dataset["season"]) == {"2025/2026"}


def test_build_returns_empty_dataset_when_no_matches(tmp_path):
    db = FootballDatabase(str(tmp_path / "empty.duckdb"))

    try:
        builder = TrainingDatasetBuilder(MatchRepository(db))
        dataset = builder.build()

        assert dataset.empty
        assert list(dataset.columns) == TrainingDatasetBuilder.COLUMNS
    finally:
        db.close()