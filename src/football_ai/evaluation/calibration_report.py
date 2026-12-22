
import pandas as pd

from football_ai.evaluation.model_evaluator import ModelEvaluator


class CalibrationReport:
    OUTCOMES = {
        "1": "p_home",
        "X": "p_draw",
        "2": "p_away",
    }

    def __init__(
        self,
        bins: int = 10,
        evaluator: ModelEvaluator | None = None,
    ):
        if not isinstance(bins, int) or bins < 2:
            raise ValueError("Bins must be an integer >= 2")

        self.bins = bins
        self.evaluator = evaluator or ModelEvaluator()

    def generate(
        self,
        results_by_model: dict[str, dict],
    ) -> dict:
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

            if predictions.empty:
                raise ValueError(
                    f"No predictions for model: {model_name}"
                )

            records = predictions.to_dict(orient="records")

            # Проверяем вероятности и фактические исходы
            # тем же валидатором, который используется в оценке моделей.
            base_metrics = self.evaluator.evaluate(records)

            curves = {}
            brier_scores = {}
            ece_scores = {}

            for outcome, probability_column in self.OUTCOMES.items():
                curve, ece, brier = self._evaluate_outcome(
                    predictions,
                    outcome,
                    probability_column,
                )

                curves[outcome] = curve
                ece_scores[outcome] = ece
                brier_scores[outcome] = brier

            macro_ece = sum(ece_scores.values()) / 3
            macro_brier = sum(brier_scores.values()) / 3

            models[model_name] = {
                "matches": base_metrics["matches"],
                "curves": curves,
                "ece_by_outcome": ece_scores,
                "brier_by_outcome": brier_scores,
                "ece": macro_ece,
                "brier_score": macro_brier,
            }

            comparison_rows.append({
                "model": model_name,
                "matches": base_metrics["matches"],
                "ece": macro_ece,
                "brier_score": macro_brier,
                "ece_1": ece_scores["1"],
                "ece_x": ece_scores["X"],
                "ece_2": ece_scores["2"],
            })

        comparison = pd.DataFrame(comparison_rows)

        comparison = comparison.sort_values(
            by=["ece", "brier_score"],
            ascending=[True, True],
        ).reset_index(drop=True)

        return {
            "models": models,
            "comparison": comparison,
            "best_calibrated_model": comparison.iloc[0]["model"],
            "bins": self.bins,
        }

    def _evaluate_outcome(
        self,
        predictions: pd.DataFrame,
        outcome: str,
        probability_column: str,
    ) -> tuple[pd.DataFrame, float, float]:
        probabilities = predictions[
            probability_column
        ].astype(float)

        actual = (
            predictions["target"] == outcome
        ).astype(float)

        rows = []
        weighted_error = 0.0
        total = len(predictions)

        for bin_index in range(self.bins):
            lower = bin_index / self.bins
            upper = (bin_index + 1) / self.bins

            if bin_index == self.bins - 1:
                mask = (
                    (probabilities >= lower)
                    & (probabilities <= upper)
                )
            else:
                mask = (
                    (probabilities >= lower)
                    & (probabilities < upper)
                )

            count = int(mask.sum())

            if count == 0:
                continue

            mean_probability = float(
                probabilities[mask].mean()
            )
            observed_frequency = float(
                actual[mask].mean()
            )

            weighted_error += (
                count / total
            ) * abs(
                mean_probability - observed_frequency
            )

            rows.append({
                "bin": bin_index,
                "lower_bound": lower,
                "upper_bound": upper,
                "matches": count,
                "mean_probability": mean_probability,
                "observed_frequency": observed_frequency,
            })

        curve = pd.DataFrame(rows)

        brier = float(
            ((probabilities - actual) ** 2).mean()
        )

        return curve, weighted_error, brier
