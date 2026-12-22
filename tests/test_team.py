import pytest

from football_ai.team import Team


def test_create_team():
    team = Team(
        team_id="team-001",
        name="  Arsenal  ",
        country="England",
        short_name="ARS",
    )

    assert team.team_id == "team-001"
    assert team.name == "Arsenal"
    assert team.country == "England"
    assert team.short_name == "ARS"


def test_team_requires_id():
    with pytest.raises(ValueError):
        Team(team_id="", name="Arsenal")


def test_team_requires_name():
    with pytest.raises(ValueError):
        Team(team_id="team-001", name="  ")