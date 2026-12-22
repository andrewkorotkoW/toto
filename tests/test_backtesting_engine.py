
from datetime import datetime, timedelta, timezone

import pytest

from football_ai.match import Match, MatchStatus
from football_ai.models.elo.elo_model import EloModel
from football_ai.models.poisson.poisson_model import PoissonModel
from football_ai.backtesting.backtesting_engine import (
    BacktestingEngine,
)


BASE_TIME = datetime(2025, 1, 1, tzinfo=timezone.utc)


def make_match(
    match_id,
    day,
    home,
    away,
    home_goals,
    away_goals,
    competition="League A",
    status=MatchStatus.FINISHED,
):
    return Match(
        match_id=match_id,
        competition=competition,
        season="2025/26",
        kickoff=BASE_TIME + timedelta(days=day),
        home_team_id=home,
        away_team_id=away,
        status=status,
        home_goals=home_goals,
        away_goals=away_goals,
    )


@pytest.fixture
def history():
    return [
        make_match("1", 1, "A", "B", 2, 1),
        make_match("2", 2, "A", "C", 1, 0),
        make_match("3", 2, "B", "C", 0, 2),
        make_match("4", 3, "C", "A", 1, 1),
        make_match("5", 4, "B", "A", 3, 0),
    ]


def test_backtesting_with_elo(history):
    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    assert result["evaluated_matches"] == 4
    assert result["metrics"]["matches"] == 4


def test_backtesting_with_poisson(history):
    result = BacktestingEngine().run(
        history,
        model_factory=PoissonModel,
    )

    assert result["evaluated_matches"] == 4
    assert result["metrics"]["matches"] == 4


def test_first_kickoff_group_is_skipped(history):
    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    assert result["skipped_initial_matches"] == 1
    assert "1" not in result["predictions"]["match_id"].tolist()


def test_same_kickoff_matches_are_both_predicted(history):
    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    predicted_ids = result["predictions"]["match_id"].tolist()

    assert "2" in predicted_ids
    assert "3" in predicted_ids


def test_same_kickoff_results_do_not_leak(history):
    original = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    changed_history = list(history)

    changed_history[1] = make_match(
        "2", 2, "A", "C", 0, 5
    )

    changed = BacktestingEngine().run(
        changed_history,
        model_factory=EloModel,
    )

    original_row = original["predictions"].set_index(
        "match_id"
    ).loc["3"]

    changed_row = changed["predictions"].set_index(
        "match_id"
    ).loc["3"]

    assert original_row["p_home"] == pytest.approx(
        changed_row["p_home"]
    )
    assert original_row["p_draw"] == pytest.approx(
        changed_row["p_draw"]
    )
    assert original_row["p_away"] == pytest.approx(
        changed_row["p_away"]
    )


def test_scheduled_matches_are_ignored(history):
    history.append(
        make_match(
            "6", 5, "A", "B", None, None,
            status=MatchStatus.SCHEDULED,
        )
    )

    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    assert result["total_history_matches"] == 5
    assert result["evaluated_matches"] == 4


def test_competition_filter(history):
    history.append(
        make_match(
            "6", 5, "D", "E", 2, 1,
            competition="League B",
        )
    )

    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
        competition="League A",
    )

    assert result["total_history_matches"] == 5


def test_multiple_competitions_are_rejected(history):
    history.append(
        make_match(
            "6", 5, "D", "E", 2, 1,
            competition="League B",
        )
    )

    with pytest.raises(ValueError):
        BacktestingEngine().run(
            history,
            model_factory=EloModel,
        )


def test_insufficient_history_is_rejected():
    matches = [
        make_match("1", 1, "A", "B", 2, 1)
    ]

    with pytest.raises(ValueError):
        BacktestingEngine().run(
            matches,
            model_factory=EloModel,
        )


def test_predictions_are_chronological(history):
    result = BacktestingEngine().run(
        history,
        model_factory=EloModel,
    )

    kickoffs = result["predictions"]["kickoff"].tolist()

    assert kickoffs == sorted(kickoffs)
