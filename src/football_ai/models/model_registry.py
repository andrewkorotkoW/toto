
import math
from typing import Any


class ModelRegistry:
    REQUIRED_PROBABILITIES = (
        "p_home",
        "p_draw",
        "p_away",
    )

    def __init__(self):
        self._models: dict[str, Any] = {}

    def register(self, name: str, model: Any) -> None:
        if not name or not name.strip():
            raise ValueError("Model name is required")

        name = name.strip()

        if name in self._models:
            raise ValueError(f"Model already registered: {name}")

        if not callable(getattr(model, "predict", None)):
            raise TypeError("Model must implement predict()")

        self._models[name] = model

    def get(self, name: str) -> Any:
        if name not in self._models:
            raise KeyError(f"Unknown model: {name}")

        return self._models[name]

    def unregister(self, name: str) -> None:
        if name not in self._models:
            raise KeyError(f"Unknown model: {name}")

        del self._models[name]

    def list_models(self) -> list[str]:
        return list(self._models.keys())

    @classmethod
    def _validate_prediction(cls, prediction: dict) -> None:
        if not isinstance(prediction, dict):
            raise TypeError("Prediction must be a dictionary")

        for key in cls.REQUIRED_PROBABILITIES:
            if key not in prediction:
                raise ValueError(
                    f"Missing probability: {key}"
                )

            value = prediction[key]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid probability: {key}"
                )

            if not 0 <= value <= 1:
                raise ValueError(
                    f"Probability out of range: {key}"
                )

        total = sum(
            prediction[key]
            for key in cls.REQUIRED_PROBABILITIES
        )

        if not math.isclose(
            total,
            1.0,
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "Prediction probabilities must sum to 1"
            )

    def predict(
        self,
        model_name: str,
        home_team_id: str,
        away_team_id: str,
    ) -> dict:
        model = self.get(model_name)

        prediction = model.predict(
            home_team_id,
            away_team_id,
        )

        self._validate_prediction(prediction)

        result = dict(prediction)
        result["model"] = model_name

        return result

    def predict_all(
        self,
        home_team_id: str,
        away_team_id: str,
    ) -> dict[str, dict]:
        return {
            name: self.predict(
                name,
                home_team_id,
                away_team_id,
            )
            for name in self._models
        }
