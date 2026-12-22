
import pandas as pd


class DatasetValidator:
    REQUIRED_COLUMNS = {
        "match_id",
        "kickoff",
        "target",
    }

    ALLOWED_TARGETS = {"1", "X", "2"}

    FORBIDDEN_COLUMNS = {
        "home_goals",
        "away_goals",
        "home_score",
        "away_score",
        "result_1x2",
    }

    def validate(self, dataset: pd.DataFrame) -> dict:
        errors = []

        missing_columns = (
            self.REQUIRED_COLUMNS - set(dataset.columns)
        )

        if missing_columns:
            errors.append({
                "type": "missing_columns",
                "columns": sorted(missing_columns),
            })

            return self._report(
                dataset,
                errors,
                training_rows=0,
                prediction_rows=0,
            )

        if dataset["match_id"].isna().any():
            errors.append({
                "type": "missing_match_ids",
                "count": int(dataset["match_id"].isna().sum()),
            })

        duplicate_count = int(
            dataset["match_id"].duplicated().sum()
        )

        if duplicate_count:
            errors.append({
                "type": "duplicate_match_ids",
                "count": duplicate_count,
            })

        invalid_targets = dataset[
            dataset["target"].notna()
            & ~dataset["target"].isin(self.ALLOWED_TARGETS)
        ]

        if not invalid_targets.empty:
            errors.append({
                "type": "invalid_targets",
                "match_ids": invalid_targets["match_id"].tolist(),
            })

        forbidden = sorted(
            self.FORBIDDEN_COLUMNS.intersection(dataset.columns)
        )

        if forbidden:
            errors.append({
                "type": "target_leakage_columns",
                "columns": forbidden,
            })

        if not dataset["kickoff"].is_monotonic_increasing:
            errors.append({
                "type": "incorrect_time_order",
            })

        training_rows = int(
            dataset["target"].isin(self.ALLOWED_TARGETS).sum()
        )

        prediction_rows = int(
            dataset["target"].isna().sum()
        )

        return self._report(
            dataset,
            errors,
            training_rows,
            prediction_rows,
        )

    @staticmethod
    def _report(
        dataset: pd.DataFrame,
        errors: list[dict],
        training_rows: int,
        prediction_rows: int,
    ) -> dict:
        return {
            "status": "passed" if not errors else "failed",
            "is_valid": not errors,
            "total_rows": len(dataset),
            "training_rows": training_rows,
            "prediction_rows": prediction_rows,
            "total_errors": len(errors),
            "errors": errors,
        }
