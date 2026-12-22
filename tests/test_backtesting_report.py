
from datetime import datetime, timezone

import pandas as pd
import pytest

from football_ai.evaluation.backtesting_report import (
    BacktestingReport,
)


@pytest.fixture
def elo_result():
    return {
        "predictions": pd.DataFrame([
            {
                "match_id": "1",
                "kickoff": datetime(
                    2025, 1, 10, tzinfo=timezone.utc
                ),
                "target": "1",
                "p_home": 0.7,
                "p_draw": 0.2,
                "p_away": 0.1,
            },
            {
                "match_id": "2",
                "kickoff": datetime(
                    2025, 1, 20, tzinfo=timezone.utc
                ),
                "target": "X",
                "p_home": 0.2,
                "p_draw": 0.6,
                "p_away": 0.2,
            },
            {
                "match_id": "3",
                "kickoff": datetime(
                    2025, 2, 10, tzinfo=timezone.utc
                ),
                "target": "2",
                "p_home": 0.1,
                "p_draw": 0.2,
                "p_away": 0.7,
            },
        ])
    }


@pytest.fixture
def poisson_result():
    return {
        "predictions": pd.DataFrame([
            {
                "match_id": "1",
                "kickoff": datetime(
                    2025, 1, 10, tzinfo=timezone.utc
                ),
                "target": "1",
                "p_home": 0.5,
                "p_draw": 0.3,
                "p_away": 0.2,
            },
            {
                "match_id": "2",
                "kickoff": datetime(
                    2025, 1, 20, tzinfo=timezone.utc
                ),
                "target": "2",
                "p_home": 0.2,
                "p_draw": 0.3,
                "p_away": 0.5,
            },
            {
                "match_id": "3",
                "kickoff": datetime(
                    2025, 2, 10, tzinfo=timezone.utc
                ),
                "target": "2",
                "p_home": 0.1,
                "p_draw": 0.2,
                "p_away": 0.7,
            },
        ])
    }


def test_generate_report_for_multiple_models(
    elo_result,
    poisson_result,
):
    report = BacktestingReport().generate({
        "Elo": elo_result,
        "Poisson": poisson_result,
    })

    assert set(report["models"]) == {"Elo", "Poisson"}
    assert len(report["comparison"]) == 2


def test_report_contains_required_metrics(elo_result):
    report = BacktestingReport().generate({
        "Elo": elo_result,
    })

    metrics = report["models"]["Elo"]["metrics"]

    assert metrics["matches"] == 3
    assert "accuracy" in metrics
    assert "log_loss" in metrics
    assert "brier_score" in metrics
    assert "correct_predictions" in metrics
    assert "incorrect_predictions" in metrics


def test_monthly_report_groups_matches(
    elo_result,
):
    report = BacktestingReport().generate({
        "Elo": elo_result,
    })

    monthly = report["models"]["Elo"]["monthly"]

    assert monthly["month"].tolist() == [
        "2025-01",
        "2025-02",
    ]
    assert monthly["matches"].tolist() == [2, 1]


def test_monthly_metrics_are_calculated(elo_result):
    report = BacktestingReport().generate({
        "Elo": elo_result,
    })

    monthly = report["models"]["Elo"]["monthly"]

    assert monthly.iloc[0]["accuracy"] == 1.0
    assert monthly.iloc[1]["accuracy"] == 1.0


def test_best_model_is_selected(
    elo_result,
    poisson_result,
):
    report = BacktestingReport().generate({
        "Elo": elo_result,
        "Poisson": poisson_result,
    })

    assert report["best_model"] == "Elo"


def test_comparison_is_sorted_by_accuracy(
    elo_result,
    poisson_result,
):
    report = BacktestingReport().generate({
        "Elo": elo_result,
        "Poisson": poisson_result,
    })

    accuracies = report["comparison"]["accuracy"].tolist()

    assert accuracies == sorted(accuracies, reverse=True)


def test_empty_results_are_rejected():
    with pytest.raises(ValueError):
        BacktestingReport().generate({})


def test_missing_predictions_are_rejected():
    with pytest.raises(ValueError):
        BacktestingReport().generate({
            "Elo": {}
        })


def test_duplicate_match_ids_are_rejected(elo_result):
    predictions = elo_result["predictions"].copy()
    predictions.loc[1, "match_id"] = "1"

    with pytest.raises(ValueError):
        BacktestingReport().generate({
            "Elo": {"predictions": predictions}
        })


def test_missing_columns_are_rejected():
    predictions = pd.DataFrame([
        {"match_id": "1", "target": "1"}
    ])

    with pytest.raises(ValueError):
        BacktestingReport().generate({
            "Elo": {"predictions": predictions}
        })
