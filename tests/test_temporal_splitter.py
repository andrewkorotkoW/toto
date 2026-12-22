
import pandas as pd
import pytest

from football_ai.training.temporal_splitter import (
    TemporalDatasetSplitter,
)


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "match_id": [f"m{i}" for i in range(1, 11)],
        "kickoff": pd.to_datetime([
            f"2025-10-{i:02d}T12:00:00Z"
            for i in range(1, 11)
        ]),
        "target": ["1", "X", "2", "1", "X", "2", "1", "X", "2", "1"],
        "home_goals_for_avg_last5": [1.0] * 10,
    })


def test_splits_data_chronologically(dataset):
    result = TemporalDatasetSplitter(
        test_size=0.2
    ).split(dataset)

    assert len(result.train) == 8
    assert len(result.test) == 2

    assert (
        result.train["kickoff"].max()
        < result.test["kickoff"].min()
    )


def test_does_not_mix_matches_with_same_kickoff(dataset):
    dataset.loc[1, "kickoff"] = dataset.loc[0, "kickoff"]

    result = TemporalDatasetSplitter(
        test_size=0.2
    ).split(dataset)

    train_times = set(result.train["kickoff"])
    test_times = set(result.test["kickoff"])

    assert train_times.isdisjoint(test_times)


def test_separates_future_prediction_matches(dataset):
    dataset.loc[9, "target"] = None

    result = TemporalDatasetSplitter().split(dataset)

    assert len(result.prediction) == 1
    assert result.prediction.iloc[0]["match_id"] == "m10"
    assert len(result.train) + len(result.test) == 9


def test_preserves_all_labeled_matches(dataset):
    result = TemporalDatasetSplitter().split(dataset)

    original_ids = set(dataset["match_id"])
    split_ids = (
        set(result.train["match_id"])
        | set(result.test["match_id"])
    )

    assert original_ids == split_ids


def test_rejects_invalid_test_size():
    with pytest.raises(ValueError):
        TemporalDatasetSplitter(test_size=1.0)


def test_rejects_duplicate_match_ids(dataset):
    dataset.loc[9, "match_id"] = "m1"

    with pytest.raises(ValueError, match="Duplicate match IDs"):
        TemporalDatasetSplitter().split(dataset)


def test_rejects_naive_kickoff(dataset):
    dataset["kickoff"] = pd.to_datetime([
        f"2025-10-{i:02d} 12:00:00"
        for i in range(1, 11)
    ])

    with pytest.raises(ValueError, match="timezone-aware"):
        TemporalDatasetSplitter().split(dataset)


def test_rejects_invalid_targets(dataset):
    dataset.loc[0, "target"] = "W"

    with pytest.raises(ValueError, match="Invalid targets"):
        TemporalDatasetSplitter().split(dataset)
