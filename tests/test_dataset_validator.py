
import pandas as pd
import pytest

from football_ai.evaluation.dataset_validator import (
    DatasetValidator,
)


@pytest.fixture
def validator():
    return DatasetValidator()


@pytest.fixture
def valid_dataset():
    return pd.DataFrame({
        "match_id": ["m1", "m2", "m3"],
        "kickoff": pd.to_datetime([
            "2025-10-01T12:00:00Z",
            "2025-10-02T12:00:00Z",
            "2025-10-03T12:00:00Z",
        ]),
        "target": ["1", "X", None],
        "home_goals_for_avg_last5": [1.5, 2.0, 1.0],
        "away_goals_for_avg_last5": [0.5, 1.0, 1.5],
    })


def test_valid_dataset_passes(validator, valid_dataset):
    report = validator.validate(valid_dataset)

    assert report["is_valid"] is True
    assert report["status"] == "passed"
    assert report["total_errors"] == 0


def test_counts_training_and_prediction_rows(
    validator,
    valid_dataset,
):
    report = validator.validate(valid_dataset)

    assert report["training_rows"] == 2
    assert report["prediction_rows"] == 1


def test_detects_duplicate_match_ids(
    validator,
    valid_dataset,
):
    valid_dataset.loc[2, "match_id"] = "m1"

    report = validator.validate(valid_dataset)

    assert report["is_valid"] is False
    assert any(
        error["type"] == "duplicate_match_ids"
        for error in report["errors"]
    )


def test_detects_invalid_targets(
    validator,
    valid_dataset,
):
    valid_dataset.loc[0, "target"] = "W"

    report = validator.validate(valid_dataset)

    assert report["is_valid"] is False
    assert any(
        error["type"] == "invalid_targets"
        for error in report["errors"]
    )


def test_detects_missing_required_columns(validator):
    dataset = pd.DataFrame({
        "match_id": ["m1"],
        "target": ["1"],
    })

    report = validator.validate(dataset)

    assert report["is_valid"] is False
    assert report["errors"][0]["type"] == "missing_columns"


def test_detects_target_leakage_columns(
    validator,
    valid_dataset,
):
    valid_dataset["home_goals"] = [2, 1, None]

    report = validator.validate(valid_dataset)

    assert report["is_valid"] is False
    assert any(
        error["type"] == "target_leakage_columns"
        for error in report["errors"]
    )


def test_detects_incorrect_time_order(
    validator,
    valid_dataset,
):
    valid_dataset = valid_dataset.iloc[::-1].reset_index(drop=True)

    report = validator.validate(valid_dataset)

    assert report["is_valid"] is False
    assert any(
        error["type"] == "incorrect_time_order"
        for error in report["errors"]
    )
