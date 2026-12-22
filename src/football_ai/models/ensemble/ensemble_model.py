from collections.abc import Mapping
from math import isclose, isfinite


class EnsembleModel:
    PROBABILITY_KEYS = ("p_home", "p_draw", "p_away")

    def __init__(
        self,
        models: Mapping[str, object],
        weights: Mapping[str, float] | None = None,
    ):
        if not isinstance(models, Mapping) or not models:
            raise ValueError("At least one model is required")

        self.models = dict(models)

        for name, model in self.models.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Model names must be non-empty strings")

            if not callable(getattr(model, "predict", None)):
                raise ValueError(
                    f"Model '{name}' must implement predict()"
                )

        if weights is None:
            self.weights = {
                name: 1.0 / len(self.models)
                for name in self.models
            }
        else:
            if set(weights) != set(self.models):
                raise ValueError(
                    "Weights must contain exactly the configured model names"
                )

            self.weights = {
                name: float(weight)
                for name, weight in weights.items()
            }

        if any(
            not isfinite(weight) or weight < 0
            for weight in self.weights.values()
        ):
            raise ValueError("Weights must be finite and non-negative")

        total_weight = sum(self.weights.values())

        if total_weight <= 0:
            raise ValueError("At least one weight must be positive")

        self.weights = {
            name: weight / total_weight
            for name, weight in self.weights.items()
        }

    def fit(self, matches, competition=None):
        for model in self.models.values():
            fit_method = getattr(model, "fit", None)

            if not callable(fit_method):
                raise ValueError("Every ensemble model must implement fit()")

            fit_method(matches, competition=competition)

        return self

    def _validate_prediction(self, model_name, prediction):
        if not isinstance(prediction, Mapping):
            raise ValueError(
                f"Model '{model_name}' must return a mapping"
            )

        missing = set(self.PROBABILITY_KEYS) - set(prediction)

        if missing:
            raise ValueError(
                f"Model '{model_name}' is missing probabilities: "
                f"{sorted(missing)}"
            )

        probabilities = {}

        for key in self.PROBABILITY_KEYS:
            try:
                value = float(prediction[key])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Model '{model_name}' returned invalid {key}"
                ) from None

            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"Model '{model_name}' returned invalid {key}"
                )

            probabilities[key] = value

        if not isclose(
            sum(probabilities.values()),
            1.0,
            rel_tol=1e-7,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Model '{model_name}' probabilities must sum to 1"
            )

        return probabilities

    def predict(self, home_team_id, away_team_id):
        combined = {
            key: 0.0
            for key in self.PROBABILITY_KEYS
        }

        for name, model in self.models.items():
            prediction = model.predict(
                home_team_id,
                away_team_id,
            )

            probabilities = self._validate_prediction(
                name,
                prediction,
            )

            weight = self.weights[name]

            for key in self.PROBABILITY_KEYS:
                combined[key] += probabilities[key] * weight

        total = sum(combined.values())

        return {
            key: value / total
            for key, value in combined.items()
        }