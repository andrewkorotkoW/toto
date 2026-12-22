
from datetime import datetime, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.poisson.poisson_model import PoissonModel


def make_match(
    match_id,
    home,
    away,
    home_goals,
    away_goals,
    status=MatchStatus.FINISHED,
    competition="League A",
):
    return Match(
        match_id=match_id,
        competition=competition,
        season="2025/26",
        kickoff=datetime(
            2025, 1, 1, tzinfo=timezone.utc
        ),
        home_team_id=home,
        away_team_id=away,
        status=status,
        home_goals=home_goals,
        away_goals=away_goals,
    )


@pytest.fixture
def history():
    return [
        make_match("1", "A", "B", 3, 0),
        make_match("2", "B", "A", 1, 1),
        make_match("3", "A", "C", 2, 1),
        make_match("4", "C", "B", 0, 2),
        make_match("5", "B", "C", 2, 2),
        make_match("6", "C", "A", 1, 3),
    ]


def test_model_can_be_fitted(history):
    model = PoissonModel().fit(history)

    assert model.is_fitted is True
    assert model.competition == "League A"


def test_model_rejects_empty_history():
    model = PoissonModel()

    with pytest.raises(ValueError):
        model.fit([])


def test_model_ignores_unfinished_matches(history):
    history.append(
        make_match(
            "7",
            "A",
            "B",
            None,
            None,
            status=MatchStatus.SCHEDULED,
        )
    )

    model = PoissonModel().fit(history)

    assert model.home_goal_average == pytest.approx(
        9 / 6
    )


def test_model_rejects_multiple_competitions(history):
    history.append(
        make_match(
            "7", "D", "E", 2, 0,
            competition="League B",
        )
    )

    with pytest.raises(ValueError):
        PoissonModel().fit(history)


def test_model_can_filter_competition(history):
    history.append(
        make_match(
            "7", "D", "E", 2, 0,
            competition="League B",
        )
    )

    model = PoissonModel().fit(
        history,
        competition="League A",
    )

    assert model.competition == "League A"
    assert "D" not in model.team_stats


def test_prediction_probabilities_sum_to_one(history):
    model = PoissonModel().fit(history)

    prediction = model.predict("A", "B")

    total = (
        prediction["p_home"]
        + prediction["p_draw"]
        + prediction["p_away"]
    )

    assert total == pytest.approx(1.0)


def test_expected_goals_are_positive(history):
    model = PoissonModel().fit(history)

    prediction = model.predict("A", "B")

    assert prediction["expected_home_goals"] > 0
    assert prediction["expected_away_goals"] > 0


def test_unknown_teams_use_neutral_strength(history):
    model = PoissonModel().fit(history)

    prediction = model.predict("UNKNOWN_A", "UNKNOWN_B")

    assert prediction["expected_home_goals"] == pytest.approx(
        model.home_goal_average
    )
    assert prediction["expected_away_goals"] == pytest.approx(
        model.away_goal_average
    )


def test_prediction_before_fit_is_rejected():
    model = PoissonModel()

    with pytest.raises(RuntimeError):
        model.predict("A", "B")


def test_same_team_is_rejected(history):
    model = PoissonModel().fit(history)

    with pytest.raises(ValueError):
        model.predict("A", "A")
