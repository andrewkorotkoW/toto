
from dataclasses import dataclass

import pandas as pd


@dataclass
class TemporalSplitResult:
    train: pd.DataFrame
    test: pd.DataFrame
    prediction: pd.DataFrame


class TemporalDatasetSplitter:
    ALLOWED_TARGETS = {"1", "X", "2"}

    def __init__(self, test_size: float = 0.2):
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")

        self.test_size = test_size

    def split(self, dataset: pd.DataFrame) -> TemporalSplitResult:
        required = {"match_id", "kickoff", "target"}
        missing = required - set(dataset.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if dataset["match_id"].isna().any():
            raise ValueError("Match IDs cannot be empty")

        if dataset["match_id"].duplicated().any():
            raise ValueError("Duplicate match IDs")

        if dataset["kickoff"].isna().any():
            raise ValueError("Kickoff cannot be empty")

        if not isinstance(dataset["kickoff"].dtype, pd.DatetimeTZDtype):
            raise ValueError("Kickoff must contain timezone-aware datetimes")

        labeled = dataset[
            dataset["target"].notna()
        ].copy()

        prediction = dataset[
            dataset["target"].isna()
        ].copy()

        invalid_targets = (
            set(labeled["target"].unique())
            - self.ALLOWED_TARGETS
        )

        if invalid_targets:
            raise ValueError(
                f"Invalid targets: {sorted(invalid_targets)}"
            )

        if len(labeled) < 2:
            raise ValueError(
                "At least two labeled matches are required"
            )

        labeled = labeled.sort_values(
            ["kickoff", "match_id"]
        ).reset_index(drop=True)

        # Матчи с одинаковым kickoff остаются в одной выборке.
        unique_kickoffs = sorted(
            labeled["kickoff"].drop_duplicates().tolist()
        )

        if len(unique_kickoffs) < 2:
            raise ValueError(
                "At least two different kickoff times are required"
            )

        split_index = int(
            len(unique_kickoffs) * (1 - self.test_size)
        )

        split_index = max(
            1,
            min(split_index, len(unique_kickoffs) - 1),
        )

        split_time = unique_kickoffs[split_index]

        train = labeled[
            labeled["kickoff"] < split_time
        ].copy()

        test = labeled[
            labeled["kickoff"] >= split_time
        ].copy()

        prediction = prediction.sort_values(
            ["kickoff", "match_id"]
        ).reset_index(drop=True)

        return TemporalSplitResult(
            train=train.reset_index(drop=True),
            test=test.reset_index(drop=True),
            prediction=prediction,
        )
