from dataclasses import dataclass, field
import math


@dataclass
class ModelValidationPolicy:
    metric_weights: dict = field(default_factory=lambda: {
        "accuracy": 0.30,
        "log_loss": 0.35,
        "brier_score": 0.35,
    })
    max_regression: float = 0.02
    min_improvement: float = 0.0

    def __post_init__(self):
        if not isinstance(self.metric_weights, dict):
            raise TypeError("metric_weights must be a dictionary")

        if not self.metric_weights:
            raise ValueError("Metric weights cannot be empty")

        supported = {"accuracy", "log_loss", "brier_score"}

        for metric, weight in self.metric_weights.items():
            if metric not in supported:
                raise ValueError(f"Unsupported metric: {metric}")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "Metric weights must be finite and non-negative"
                )

        total = sum(self.metric_weights.values())

        if total <= 0:
            raise ValueError("At least one metric weight must be positive")

        self.metric_weights = {
            metric: weight / total
            for metric, weight in self.metric_weights.items()
        }

        for name, value in (
            ("max_regression", self.max_regression),
            ("min_improvement", self.min_improvement),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")

        if self.max_regression < 0:
            raise ValueError("max_regression cannot be negative")

        if self.min_improvement < 0:
            raise ValueError("min_improvement cannot be negative")