import math

from football_ai.training.model_validation_policy import (
    ModelValidationPolicy,
)
from football_ai.training.model_validation_result import (
    ModelValidationResult,
)


class ModelValidator:
    DIRECTIONS = {
        "accuracy": "higher",
        "log_loss": "lower",
        "brier_score": "lower",
    }

    def __init__(self, policy=None):
        self.policy = policy or ModelValidationPolicy()

    def validate(
        self,
        champion_name,
        champion_metrics,
        challenger_name,
        challenger_metrics,
    ):
        if not isinstance(champion_name, str) or not champion_name.strip():
            raise ValueError("Champion name is required")

        if not isinstance(challenger_name, str) or not challenger_name.strip():
            raise ValueError("Challenger name is required")

        if champion_name == challenger_name:
            raise ValueError("Champion and challenger must be different")

        self._validate_metrics(
            champion_name,
            champion_metrics,
        )
        self._validate_metrics(
            challenger_name,
            challenger_metrics,
        )

        improvements = {}

        for metric in self.policy.metric_weights:
            champion_value = float(champion_metrics[metric])
            challenger_value = float(challenger_metrics[metric])

            denominator = max(abs(champion_value), 1e-12)

            if self.DIRECTIONS[metric] == "higher":
                improvement = (
                    challenger_value - champion_value
                ) / denominator
            else:
                improvement = (
                    champion_value - challenger_value
                ) / denominator

            improvements[metric] = improvement

        weighted_improvement = sum(
            improvements[metric] * weight
            for metric, weight in self.policy.metric_weights.items()
        )

        reasons = []

        for metric, improvement in improvements.items():
            if improvement < -self.policy.max_regression:
                reasons.append(
                    f"{metric} regression exceeds allowed threshold"
                )

        if weighted_improvement <= self.policy.min_improvement:
            reasons.append(
                "Overall improvement does not exceed the required threshold"
            )

        promoted = not reasons

        return ModelValidationResult(
            champion_name=champion_name,
            challenger_name=challenger_name,
            promoted=promoted,
            improvements=improvements,
            weighted_improvement=weighted_improvement,
            reasons=reasons,
        )

    def _validate_metrics(self, model_name, metrics):
        if not isinstance(metrics, dict):
            raise TypeError("Model metrics must be dictionaries")

        for metric in self.policy.metric_weights:
            value = metrics.get(metric)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Missing or invalid metric {metric} for {model_name}"
                )