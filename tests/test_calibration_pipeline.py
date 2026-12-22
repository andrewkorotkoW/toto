from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from football_ai.training.calibration_pipeline import CalibrationPipeline


def make_predictions(count=10):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    targets = ["1", "X", "2"] * (count // 3 + 1)

    rows = []

    for i in range(count):
        rows.append(
            {
                "match_id": f"match-{i}",
                "kickoff": start + timedelta(days=i),
                "target": targets[i],
                "p_home": 0.55 if targets[i] == "1" else 0.25,
                "p_draw": 0.25 if targets[i] == "X" else 0.30,
                "p_away": 0.20 if targets[i] == "2" else 0.15,
            }
        )

    frame = pd.DataFrame(rows)

    probability_columns = ["p_home", "p_draw", "p_away"]
    frame[probability_columns] = frame[probability_columns].div(
        frame[probability_columns].sum(axis=1),
        axis=0,
    )

    return frame


def test_pipeline_returns_raw_and_calibrated_predictions():
    predictions = make_predictions()

    pipeline = CalibrationPipeline(test_fraction=0.3)

    result = pipeline.run(predictions)

    assert len(result["raw_predictions"]) == 3
    assert len(result["calibrated_predictions"]) == 3
    assert result["calibration_matches"] == 7
    assert result["test_matches"] == 3


def test_pipeline_preserves_match_ids():
    predictions = make_predictions()

    result = CalibrationPipeline().run(predictions)

    assert (
        result["raw_predictions"]["match_id"].tolist()
        == result["calibrated_predictions"]["match_id"].tolist()
    )


def test_pipeline_does_not_modify_original_predictions():
    predictions = make_predictions()
    original = predictions.copy(deep=True)

    CalibrationPipeline().run(predictions)

    pd.testing.assert_frame_equal(predictions, original)


def test_pipeline_sorts_predictions_chronologically():
    predictions = make_predictions().sample(
        frac=1,
        random_state=42,
    )

    result = CalibrationPipeline().run(predictions)

    kickoff = pd.to_datetime(
        result["calibration_predictions"]["kickoff"],
        utc=True,
    )

    assert kickoff.is_monotonic_increasing


def test_same_kickoff_matches_are_not_split():
    predictions = make_predictions(count=12)

    predictions.loc[1, "kickoff"] = predictions.loc[0, "kickoff"]
    predictions.loc[3, "kickoff"] = predictions.loc[2, "kickoff"]

    result = CalibrationPipeline(test_fraction=0.3).run(predictions)

    calibration_times = set(
        pd.to_datetime(
            result["calibration_predictions"]["kickoff"],
            utc=True,
        )
    )

    test_times = set(
        pd.to_datetime(
            result["raw_predictions"]["kickoff"],
            utc=True,
        )
    )

    assert calibration_times.isdisjoint(test_times)


def test_pipeline_returns_evaluation_metrics():
    predictions = make_predictions()

    result = CalibrationPipeline().run(predictions)

    assert "accuracy" in result["raw_metrics"]
    assert "log_loss" in result["raw_metrics"]
    assert "brier_score" in result["raw_metrics"]

    assert "accuracy" in result["calibrated_metrics"]
    assert "log_loss" in result["calibrated_metrics"]
    assert "brier_score" in result["calibrated_metrics"]


def test_pipeline_returns_calibration_report():
    predictions = make_predictions()

    result = CalibrationPipeline().run(predictions)

    assert "models" in result["calibration_report"]
    assert "comparison" in result["calibration_report"]


def test_pipeline_rejects_invalid_test_fraction():
    with pytest.raises(ValueError):
        CalibrationPipeline(test_fraction=0)

    with pytest.raises(ValueError):
        CalibrationPipeline(test_fraction=1)


def test_pipeline_rejects_invalid_method():
    with pytest.raises(ValueError):
        CalibrationPipeline(method="invalid")


def test_pipeline_rejects_missing_columns():
    predictions = make_predictions().drop(columns=["p_home"])

    with pytest.raises(ValueError, match="Missing required columns"):
        CalibrationPipeline().run(predictions)


def test_pipeline_rejects_duplicate_match_ids():
    predictions = make_predictions()
    predictions.loc[1, "match_id"] = predictions.loc[0, "match_id"]

    with pytest.raises(ValueError, match="Duplicate match IDs"):
        CalibrationPipeline().run(predictions)


def test_pipeline_rejects_naive_kickoff():
    predictions = make_predictions()
    predictions["kickoff"] = predictions["kickoff"].dt.tz_localize(None)

    with pytest.raises(ValueError, match="timezone"):
        CalibrationPipeline().run(predictions)


def test_pipeline_rejects_one_kickoff_time():
    predictions = make_predictions()
    predictions["kickoff"] = predictions["kickoff"].iloc[0]

    with pytest.raises(ValueError, match="different kickoff times"):
        CalibrationPipeline().run(predictions)


def test_pipeline_rejects_empty_predictions():
    predictions = make_predictions().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        CalibrationPipeline().run(predictions)