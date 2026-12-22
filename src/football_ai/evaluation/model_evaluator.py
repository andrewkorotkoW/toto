
import math


class ModelEvaluator:
    ALLOWED_TARGETS = {"1", "X", "2"}

    PROBABILITY_KEYS = {
        "1": "p_home",
        "X": "p_draw",
        "2": "p_away",
    }

    def evaluate(self, predictions: list[dict]) -> dict:
        if not predictions:
            raise ValueError("Predictions cannot be empty")

        correct = 0
        log_loss_total = 0.0
        brier_total = 0.0

        for prediction in predictions:
            target = prediction.get("target")

            if target not in self.ALLOWED_TARGETS:
                raise ValueError(
                    f"Invalid target: {target}"
                )

            probabilities = {}

            for outcome, key in self.PROBABILITY_KEYS.items():
                value = prediction.get(key)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError(
                        f"Invalid probability: {key}"
                    )

                probabilities[outcome] = float(value)

            total = sum(probabilities.values())

            if not math.isclose(
                total,
                1.0,
                rel_tol=0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    "Probabilities must sum to 1"
                )

            predicted = max(
                probabilities,
                key=probabilities.get,
            )

            if predicted == target:
                correct += 1

            actual = {
                outcome: 1.0 if outcome == target else 0.0
                for outcome in self.ALLOWED_TARGETS
            }

            actual_probability = probabilities[target]

            # Ограничиваем вероятность снизу,
            # чтобы избежать log(0).
            log_loss_total -= math.log(
                max(actual_probability, 1e-15)
            )

            brier_total += sum(
                (
                    probabilities[outcome]
                    - actual[outcome]
                ) ** 2
                for outcome in self.ALLOWED_TARGETS
            )

        count = len(predictions)

        return {
            "matches": count,
            "accuracy": correct / count,
            "log_loss": log_loss_total / count,
            "brier_score": brier_total / count,
            "correct_predictions": correct,
            "incorrect_predictions": count - correct,
        }

    def compare(
        self,
        predictions_by_model: dict[str, list[dict]],
    ) -> dict:
        if not predictions_by_model:
            raise ValueError("No models provided")

        results = {}

        for model_name, predictions in predictions_by_model.items():
            if not model_name or not model_name.strip():
                raise ValueError("Model name is required")

            results[model_name] = self.evaluate(predictions)

        return results
