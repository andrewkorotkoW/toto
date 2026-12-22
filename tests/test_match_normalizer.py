
from datetime import datetime, timezone

import pytest

from football_ai.team import Team
from football_ai.match import MatchStatus
from football_ai.normalization.team_normalizer import TeamNormalizer
from football_ai.normalization.match_normalizer import MatchNormalizer


@pytest.fixture
def normalizer():
    teams = TeamNormalizer()

    teams.register(
        Team(team_id="team-001", name="Arsenal"),
        aliases=["ARS"],
    )

    teams.register(
        Team(team_id="team-002", name="Chelsea"),
        aliases=["CHE"],
    )

    return MatchNormalizer(teams)


def test_normalize_match(normalizer):
    data = {
        "match_id": "match-001",
        "competition": "Premier League",
        "season": "2026/27",
        "kickoff": "2026-12-22T18:00:00+00:00",
        "home_team": "ARS",
        "away_team": "Chelsea",
        "status": "finished",
        "home_goals": 2,
        "away_goals": 1,
    }

    match = normalizer.normalize(data)

    assert match.home_team_id == "team-001"
    assert match.away_team_id == "team-002"
    assert match.status == MatchStatus.FINISHED
    assert match.result_1x2 == "1"


def test_unknown_home_team(normalizer):
    data = {
        "match_id": "match-002",
        "competition": "Premier League",
        "season": "2026/27",
        "kickoff": datetime.now(timezone.utc),
        "home_team": "Unknown FC",
        "away_team": "Chelsea",
        "status": "scheduled",
    }

    with pytest.raises(ValueError, match="Unknown home team"):
        normalizer.normalize(data)


def test_unknown_away_team(normalizer):
    data = {
        "match_id": "match-003",
        "competition": "Premier League",
        "season": "2026/27",
        "kickoff": datetime.now(timezone.utc),
        "home_team": "Arsenal",
        "away_team": "Unknown FC",
        "status": "scheduled",
    }

    with pytest.raises(ValueError, match="Unknown away team"):
        normalizer.normalize(data)


def test_missing_required_field(normalizer):
    data = {
        "match_id": "match-004",
        "competition": "Premier League",
    }

    with pytest.raises(ValueError, match="Missing required field"):
        normalizer.normalize(data)


def test_unknown_status(normalizer):
    data = {
        "match_id": "match-005",
        "competition": "Premier League",
        "season": "2026/27",
        "kickoff": datetime.now(timezone.utc),
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "status": "unknown",
    }

    with pytest.raises(ValueError, match="Unknown match status"):
        normalizer.normalize(data)
