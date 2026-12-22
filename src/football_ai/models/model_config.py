from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass
class ModelConfig:
    model_type: str
    params: dict[str, Any] = field(default_factory=dict)
    components: dict[str, "ModelConfig"] = field(default_factory=dict)
    weights: dict[str, float] | None = None

    SUPPORTED_TYPES = {"elo", "poisson", "ensemble"}

    def __post_init__(self):
        if not isinstance(self.model_type, str):
            raise TypeError("model_type must be a string")

        self.model_type = self.model_type.strip().lower()

        if self.model_type not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unsupported model type: {self.model_type}"
            )

        if not isinstance(self.params, dict):
            raise TypeError("params must be a dictionary")

        if not isinstance(self.components, dict):
            raise TypeError("components must be a dictionary")

        if self.model_type == "ensemble":
            if not self.components:
                raise ValueError(
                    "Ensemble requires at least one component"
                )

            for name, config in self.components.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        "Component names must be non-empty strings"
                    )

                if not isinstance(config, ModelConfig):
                    raise TypeError(
                        "Every component must be a ModelConfig"
                    )

            if self.weights is not None:
                self._validate_weights()
        else:
            if self.components:
                raise ValueError(
                    "Only ensemble models can have components"
                )

            if self.weights is not None:
                raise ValueError(
                    "Only ensemble models can have weights"
                )

    def _validate_weights(self):
        if not isinstance(self.weights, dict):
            raise TypeError("weights must be a dictionary")

        if set(self.weights) != set(self.components):
            raise ValueError(
                "Weights must match ensemble component names"
            )

        normalized = {}

        for name, weight in self.weights.items():
            try:
                value = float(weight)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid weight for component: {name}"
                ) from None

            if not isfinite(value) or value < 0:
                raise ValueError(
                    "Weights must be finite and non-negative"
                )

            normalized[name] = value

        if sum(normalized.values()) <= 0:
            raise ValueError("At least one weight must be positive")

        self.weights = normalized