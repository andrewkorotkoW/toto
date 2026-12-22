
import numpy as np
import pandas as pd
import pytest

from football_ai.evaluation.probability_calibrator import (
    ProbabilityCalibrator,
)


@pytest.fixture
def calibration_data():
    rows = []

    for i in range(60):
        outcome = ["1", "X", "2"][i % 3]

        if outcome == "1":
            probabilities = (0.7, 0.2, 0.1)
        elif outcome == "X":
            probabilities = (0.2, 0.6, 0.2)
        else:
            probabilities = (0.1, 0.2, 0.7)

        rows.append({
            "match_id": str(i),
            "target": outcome,
            "p_home": probabilities[0],
            "p_draw": probabilities[1],
            "p_away": probabilities[2],
        })

    return pd.DataFrame(rows)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrator_can_be_fitted(
    calibration_data,
    method,
):
    calibrator = ProbabilityCalibrator(method)

    result = calibrator.fit(calibration_data)

    assert result is calibrator
    assert calibrator.is_fitted


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_transform_returns_dataframe(
    calibration_data,
    method,
):
    calibrator = ProbabilityCalibrator(method)
    calibrator.fit(calibration_data)

    result = calibrator.transform(calibration_data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(calibration_data)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrated_probabilities_sum_to_one(
    calibration_data,
    method,
):
    calibrator = ProbabilityCalibrator(method)
    result = calibrator.fit_transform(calibration_data)

    sums = result[
        ["p_home", "p_draw", "p_away"]
    ].sum(axis=1)

    assert np.allclose(sums, 1.0)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrated_probabilities_are_valid(
    calibration_data,
    method,
):
    calibrator = ProbabilityCalibrator(method)
    result = calibrator.fit_transform(calibration_data)

    probabilities = result[
        ["p_home", "p_draw", "p_away"]
    ].to_numpy()

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_original_dataframe_is_not_modified(calibration_data):
    original = calibration_data.copy()

    calibrator = ProbabilityCalibrator()
    calibrator.fit_transform(calibration_data)

    pd.testing.assert_frame_equal(
        calibration_data,
        original,
    )


def test_transform_before_fit_is_rejected(calibration_data):
    calibrator = ProbabilityCalibrator()

    with pytest.raises(RuntimeError):
        calibrator.transform(calibration_data)


def test_invalid_method_is_rejected():
    with pytest.raises(ValueError):
        ProbabilityCalibrator("invalid")


def test_missing_outcome_is_rejected():
    predictions = pd.DataFrame([
        {
            "target": "1",
            "p_home": 0.7,
            "p_draw": 0.2,
            "p_away": 0.1,
        },
        {
            "target": "1",
            "p_home": 0.6,
            "p_draw": 0.3,
            "p_away": 0.1,
        },
        {
            "target": "X",
            "p_home": 0.2,
            "p_draw": 0.6,
            "p_away": 0.2,
        },
    ])

    with pytest.raises(ValueError):
        ProbabilityCalibrator().fit(predictions)


def test_invalid_probability_sum_is_rejected(
    calibration_data,
):
    predictions = calibration_data.copy()
    predictions.loc[0, "p_home"] = 0.9

    with pytest.raises(ValueError):
        ProbabilityCalibrator().fit(predictions)


def test_insufficient_data_is_rejected():
    predictions = pd.DataFrame([
        {
            "target": "1",
            "p_home": 0.7,
            "p_draw": 0.2,
            "p_away": 0.1,
        },
        {
            "target": "X",
            "p_home": 0.2,
            "p_draw": 0.6,
            "p_away": 0.2,
        },
    ])

    with pytest.raises(ValueError):
        ProbabilityCalibrator().fit(predictions)


def test_calibrator_preserves_match_ids(calibration_data):
    calibrator = ProbabilityCalibrator()
    result = calibrator.fit_transform(calibration_data)

    assert result["match_id"].tolist() == (
        calibration_data["match_id"].tolist()
    )
