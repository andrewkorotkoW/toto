
from datetime import datetime, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.elo.elo_model import EloModel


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


def test_new_teams_receive_initial_rating():
    model = EloModel()

    assert model.get_rating("A") == 1500
    assert model.get_rating("B") == 1500


def test_prediction_probabilities_sum_to_one():
    model = EloModel()

    prediction = model.predict("A", "B")

    total = (
        prediction["p_home"]
        + prediction["p_draw"]
        + prediction["p_away"]
    )

    assert total == pytest.approx(1.0)


def test_home_advantage_increases_home_probability():
    model = EloModel()

    prediction = model.predict("A", "B")

    assert prediction["p_home"] > prediction["p_away"]


def test_home_win_increases_home_rating():
    model = EloModel()

    match = make_match("m1", 1, "A", "B", 2, 0)
    model.predict_matches([match])

    assert model.get_rating("A") > 1500
    assert model.get_rating("B") < 1500


def test_draw_changes_ratings():
    model = EloModel()

    match = make_match("m1", 1, "A", "B", 1, 1)
    model.predict_matches([match])

    assert model.get_rating("A") < 1500
    assert model.get_rating("B") > 1500


def test_rating_changes_are_zero_sum():
    model = EloModel()

    match = make_match("m1", 1, "A", "B", 3, 0)
    model.predict_matches([match])

    assert (
        model.get_rating("A") + model.get_rating("B")
    ) == pytest.approx(3000)


def test_same_time_matches_do_not_influence_each_other():
    model = EloModel()

    matches = [
        make_match("m1", 1, "A", "B", 3, 0),
        make_match("m2", 1, "A", "C", 1, 0),
        make_match("m3", 2, "A", "C", 1, 0),
    ]

    predictions = model.predict_matches(matches)

    same_time = predictions[
        predictions["kickoff"] == matches[0].kickoff
    ]

    assert same_time.iloc[0]["home_rating_before"] == 1500
    assert same_time.iloc[1]["home_rating_before"] == 1500

    later = predictions[
        predictions["match_id"] == "m3"
    ].iloc[0]

    assert later["home_rating_before"] > 1500


def test_scheduled_match_does_not_change_ratings():
    model = EloModel()

    match = make_match(
        "m1",
        1,
        "A",
        "B",
        None,
        None,
        MatchStatus.SCHEDULED,
    )

    model.predict_matches([match])

    assert model.get_rating("A") == 1500
    assert model.get_rating("B") == 1500


def test_invalid_team_pair_is_rejected():
    model = EloModel()

    with pytest.raises(ValueError, match="different"):
        model.predict("A", "A")


def test_invalid_draw_probability_is_rejected():
    with pytest.raises(ValueError, match="Draw probability"):
        EloModel(draw_probability=1.5)
