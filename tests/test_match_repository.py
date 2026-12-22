from datetime import datetime, timezone

import pytest

from football_ai.ingestion.database import FootballDatabase
from football_ai.ingestion.match_repository import MatchRepository
from football_ai.match import Match, MatchStatus


@pytest.fixture
def database(tmp_path):
    db = FootballDatabase(str(tmp_path / "repository.duckdb"))

    matches = [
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
            home_goals=0,
            away_goals=0,
        ),
        Match(
            match_id="match-3",
            competition="La Liga",
            season="2025/2026",
            kickoff=datetime(2025, 10, 10, tzinfo=timezone.utc),
            home_team_id="team-3",
            away_team_id="team-4",
            status=MatchStatus.SCHEDULED,
        ),
    ]

    db.save_matches(matches)

    yield db
    db.close()


def test_get_all_matches(database):
    repository = MatchRepository(database)

    matches = repository.get_all_matches()

    assert len(matches) == 3
    assert [match.match_id for match in matches] == [
        "match-1",
        "match-2",
        "match-3",
    ]


def test_get_finished_matches(database):
    repository = MatchRepository(database)

    matches = repository.get_finished_matches()

    assert len(matches) == 2
    assert all(
        match.status == MatchStatus.FINISHED
        for match in matches
    )


def test_get_finished_before_excludes_future_matches(database):
    repository = MatchRepository(database)

    cutoff = datetime(2025, 10, 5, tzinfo=timezone.utc)

    matches = repository.get_finished_before(cutoff)

    assert len(matches) == 1
    assert matches[0].match_id == "match-1"


def test_filter_finished_matches_by_competition_and_season(database):
    repository = MatchRepository(database)

    matches = repository.get_finished_matches(
        competition="Premier League",
        season="2025/2026",
    )

    assert len(matches) == 2
    assert all(
        match.competition == "Premier League"
        for match in matches
    )


def test_cutoff_requires_timezone(database):
    repository = MatchRepository(database)

    cutoff = datetime(2025, 10, 5)

    with pytest.raises(ValueError, match="timezone"):
        repository.get_finished_before(cutoff)