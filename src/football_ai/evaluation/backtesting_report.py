
from typing import Any

import pandas as pd

from football_ai.evaluation.model_evaluator import ModelEvaluator


class BacktestingReport:
    REQUIRED_COLUMNS = {
        "match_id",
        "kickoff",
        "target",
        "p_home",
        "p_draw",
        "p_away",
    }

    def __init__(
        self,
        evaluator: ModelEvaluator | None = None,
    ):
        self.evaluator = evaluator or ModelEvaluator()

    def generate(
        self,
        results_by_model: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if not results_by_model:
            raise ValueError("No model results provided")

        models = {}
        comparison_rows = []

        for model_name, result in results_by_model.items():
            if not model_name or not model_name.strip():
                raise ValueError("Model name cannot be empty")

            if "predictions" not in result:
                raise ValueError(
                    f"Missing predictions for model: {model_name}"
                )

            predictions = result["predictions"]

            if not isinstance(predictions, pd.DataFrame):
                raise TypeError(
                    f"Predictions for {model_name} must be a DataFrame"
                )

            self._validate_predictions(
                predictions,
                model_name,
            )

            records = predictions.to_dict(orient="records")

            metrics = self.evaluator.evaluate(records)
            monthly = self._evaluate_monthly(predictions)

            models[model_name] = {
                "metrics": metrics,
                "monthly": monthly,
                "predictions_count": len(predictions),
            }

            comparison_rows.append({
                "model": model_name,
                "matches": metrics["matches"],
                "accuracy": metrics["accuracy"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "correct_predictions": metrics[
                    "correct_predictions"
                ],
                "incorrect_predictions": metrics[
                    "incorrect_predictions"
                ],
            })

        comparison = pd.DataFrame(comparison_rows)

        comparison = comparison.sort_values(
            by=["accuracy", "log_loss"],
            ascending=[False, True],
        ).reset_index(drop=True)

        best_model = comparison.iloc[0]["model"]

        return {
            "models": models,
            "comparison": comparison,
            "best_model": best_model,
        }

    def _validate_predictions(
        self,
        predictions: pd.DataFrame,
        model_name: str,
    ) -> None:
        missing = self.REQUIRED_COLUMNS - set(
            predictions.columns
        )

        if missing:
            raise ValueError(
                f"Missing prediction columns for {model_name}: "
                f"{sorted(missing)}"
            )

        if predictions.empty:
            raise ValueError(
                f"No predictions for model: {model_name}"
            )

        if predictions["match_id"].duplicated().any():
            raise ValueError(
                f"Duplicate match IDs for model: {model_name}"
            )

        if predictions["kickoff"].isna().any():
            raise ValueError(
                f"Missing kickoff values for model: {model_name}"
            )

    def _evaluate_monthly(
        self,
        predictions: pd.DataFrame,
    ) -> pd.DataFrame:
        data = predictions.copy()

        data["kickoff"] = pd.to_datetime(
            data["kickoff"],
            utc=True,
        )

        data["month"] = data["kickoff"].dt.strftime("%Y-%m")

        rows = []

        for month, group in data.groupby("month", sort=True):
            metrics = self.evaluator.evaluate(
                group.drop(columns=["month"]).to_dict(
                    orient="records"
                )
            )

            rows.append({
                "month": month,
                "matches": metrics["matches"],
                "accuracy": metrics["accuracy"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "correct_predictions": metrics[
                    "correct_predictions"
                ],
                "incorrect_predictions": metrics[
                    "incorrect_predictions"
                ],
            })

        return pd.DataFrame(rows)
