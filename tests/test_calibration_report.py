
import pandas as pd
import pytest

from football_ai.evaluation.calibration_report import (
    CalibrationReport,
)


@pytest.fixture
def elo_result():
    return {
        "predictions": pd.DataFrame([
            {
                "match_id": str(i),
                "target": target,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
            }
            for i, (target, p_home, p_draw, p_away) in enumerate([
                ("1", 0.8, 0.1, 0.1),
                ("1", 0.7, 0.2, 0.1),
                ("X", 0.2, 0.7, 0.1),
                ("X", 0.1, 0.8, 0.1),
                ("2", 0.1, 0.2, 0.7),
                ("2", 0.1, 0.2, 0.7),
            ])
        ])
    }


@pytest.fixture
def poisson_result():
    return {
        "predictions": pd.DataFrame([
            {
                "match_id": str(i),
                "target": target,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
            }
            for i, (target, p_home, p_draw, p_away) in enumerate([
                ("1", 0.6, 0.2, 0.2),
                ("1", 0.6, 0.2, 0.2),
                ("X", 0.2, 0.6, 0.2),
                ("X", 0.2, 0.6, 0.2),
                ("2", 0.2, 0.2, 0.6),
                ("2", 0.2, 0.2, 0.6),
            ])
        ])
    }


def test_generate_report_for_multiple_models(
    elo_result,
    poisson_result,
):
    report = CalibrationReport().generate({
        "Elo": elo_result,
        "Poisson": poisson_result,
    })

    assert set(report["models"]) == {"Elo", "Poisson"}
    assert len(report["comparison"]) == 2


def test_report_contains_all_outcomes(elo_result):
    report = CalibrationReport().generate({
        "Elo": elo_result,
    })

    model = report["models"]["Elo"]

    assert set(model["curves"]) == {"1", "X", "2"}
    assert set(model["ece_by_outcome"]) == {"1", "X", "2"}
    assert set(model["brier_by_outcome"]) == {"1", "X", "2"}


def test_perfect_calibration_has_zero_ece():
    predictions = pd.DataFrame([
        {
            "match_id": str(i),
            "target": target,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
        }
        for i, (target, p_home, p_draw, p_away) in enumerate([
            ("1", 1.0, 0.0, 0.0),
            ("X", 0.0, 1.0, 0.0),
            ("2", 0.0, 0.0, 1.0),
        ])
    ])

    report = CalibrationReport().generate({
        "Perfect": {"predictions": predictions}
    })

    assert report["models"]["Perfect"]["ece"] == pytest.approx(0.0)


def test_brier_score_is_calculated_per_outcome(elo_result):
    report = CalibrationReport().generate({
        "Elo": elo_result,
    })

    scores = report["models"]["Elo"]["brier_by_outcome"]

    assert all(0 <= score <= 1 for score in scores.values())


def test_calibration_curve_contains_bin_statistics(elo_result):
    report = CalibrationReport(bins=5).generate({
        "Elo": elo_result,
    })

    curve = report["models"]["Elo"]["curves"]["1"]

    assert {
        "bin",
        "lower_bound",
        "upper_bound",
        "matches",
        "mean_probability",
        "observed_frequency",
    }.issubset(curve.columns)


def test_curve_counts_cover_all_matches(elo_result):
    report = CalibrationReport().generate({
        "Elo": elo_result,
    })

    for curve in report["models"]["Elo"]["curves"].values():
        assert curve["matches"].sum() == 6


def test_best_calibrated_model_is_selected(
    elo_result,
    poisson_result,
):
    report = CalibrationReport().generate({
        "Elo": elo_result,
        "Poisson": poisson_result,
    })

    assert report["best_calibrated_model"] in {
        "Elo",
        "Poisson",
    }


def test_empty_results_are_rejected():
    with pytest.raises(ValueError):
        CalibrationReport().generate({})


def test_invalid_bin_count_is_rejected():
    with pytest.raises(ValueError):
        CalibrationReport(bins=1)


def test_invalid_probabilities_are_rejected():
    predictions = pd.DataFrame([
        {
            "match_id": "1",
            "target": "1",
            "p_home": 0.8,
            "p_draw": 0.8,
            "p_away": 0.1,
        }
    ])

    with pytest.raises(ValueError):
        CalibrationReport().generate({
            "Elo": {"predictions": predictions}
        })
