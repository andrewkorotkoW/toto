from datetime import datetime, timezone

import pytest

from football_ai.match import Match, MatchStatus


def create_match(home_goals, away_goals):
    return Match(
        match_id="test-001",
        competition="Test League",
        season="2026/27",
        kickoff=datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
        home_team_id="team-001",
        away_team_id="team-002",
        status=MatchStatus.FINISHED,
        home_goals=home_goals,
        away_goals=away_goals,
    )


def test_home_win():
    match = create_match(2, 0)
    assert match.result_1x2 == "1"


def test_draw():
    match = create_match(1, 1)
    assert match.result_1x2 == "X"


def test_away_win():
    match = create_match(0, 3)
    assert match.result_1x2 == "2"


def test_invalid_negative_score():
    with pytest.raises(ValueError):
        create_match(-1, 0)


def test_finished_match_without_score():
    with pytest.raises(ValueError):
        create_match(None, None)


def test_same_team():
    with pytest.raises(ValueError):
        Match(
            match_id="test-002",
            competition="Test League",
            season="2026/27",
            kickoff=datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
            home_team_id="team-001",
            away_team_id="team-001",
            status=MatchStatus.SCHEDULED,
        )