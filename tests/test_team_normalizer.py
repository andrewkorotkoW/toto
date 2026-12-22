
import pytest

from football_ai.team import Team
from football_ai.normalization.team_normalizer import TeamNormalizer


def test_normalize_name():
    assert TeamNormalizer.normalize_name("  MANCHESTER   CITY ") == "manchester city"


def test_register_and_resolve_team():
    normalizer = TeamNormalizer()
    team = Team(team_id="team-001", name="Manchester City")

    normalizer.register(team)

    assert normalizer.resolve("Manchester City") == team
    assert normalizer.resolve("MANCHESTER CITY") == team


def test_resolve_alias():
    normalizer = TeamNormalizer()
    team = Team(team_id="team-001", name="Manchester United")

    normalizer.register(team, aliases=["Man United", "Man Utd"])

    assert normalizer.resolve("Man Utd") == team


def test_unknown_team_returns_none():
    normalizer = TeamNormalizer()

    assert normalizer.resolve("Unknown FC") is None


def test_duplicate_alias_is_rejected():
    normalizer = TeamNormalizer()

    team_1 = Team(team_id="team-001", name="Manchester United")
    team_2 = Team(team_id="team-002", name="Liverpool")

    normalizer.register(team_1, aliases=["Man Utd"])

    with pytest.raises(ValueError):
        normalizer.register(team_2, aliases=["Man Utd"])


def test_empty_name_is_rejected():
    with pytest.raises(ValueError):
        TeamNormalizer.normalize_name("   ")
