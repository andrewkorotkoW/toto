import math

from football_ai.training.model_ranking_result import (
    ModelRankingResult,
)


class ModelRanker:
    DEFAULT_WEIGHTS = {
        "accuracy": 0.30,
        "log_loss": 0.35,
        "brier_score": 0.35,
    }

    DIRECTIONS = {
        "accuracy": "higher",
        "log_loss": "lower",
        "brier_score": "lower",
    }

    def __init__(self, metric_weights=None):
        self.metric_weights = dict(
            metric_weights or self.DEFAULT_WEIGHTS
        )

        if not self.metric_weights:
            raise ValueError("Metric weights cannot be empty")

        for metric, weight in self.metric_weights.items():
            if metric not in self.DIRECTIONS:
                raise ValueError(f"Unsupported ranking metric: {metric}")

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError("Metric weights must be finite and non-negative")

        if sum(self.metric_weights.values()) <= 0:
            raise ValueError("At least one metric weight must be positive")

        total = sum(self.metric_weights.values())

        self.metric_weights = {
            metric: weight / total
            for metric, weight in self.metric_weights.items()
        }

    def rank(self, model_metrics):
        if not isinstance(model_metrics, dict):
            raise TypeError("model_metrics must be a dictionary")

        if not model_metrics:
            return ModelRankingResult(
                rankings=[],
                metric_weights=dict(self.metric_weights),
                total_models=0,
            )

        normalized = {}

        for model_name, metrics in model_metrics.items():
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("Model names must be non-empty strings")

            if not isinstance(metrics, dict):
                raise TypeError("Model metrics must be dictionaries")

            normalized[model_name] = {}

            for metric in self.metric_weights:
                value = metrics.get(metric)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Missing or invalid metric {metric} for {model_name}"
                    )

                normalized[model_name][metric] = float(value)

        scores = {
            model_name: 0.0
            for model_name in normalized
        }

        metric_ranks = {
            model_name: {}
            for model_name in normalized
        }

        for metric, weight in self.metric_weights.items():
            ordered = sorted(
                normalized.items(),
                key=lambda item: (
                    -item[1][metric]
                    if self.DIRECTIONS[metric] == "higher"
                    else item[1][metric],
                    item[0],
                ),
            )

            for position, (model_name, _) in enumerate(ordered, start=1):
                points = (
                    1.0
                    if len(ordered) == 1
                    else 1.0 - (position - 1) / (len(ordered) - 1)
                )

                scores[model_name] += weight * points
                metric_ranks[model_name][metric] = position

        rankings = []

        ordered_models = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        for position, (model_name, score) in enumerate(
            ordered_models,
            start=1,
        ):
            rankings.append({
                "rank": position,
                "model": model_name,
                "score": score,
                "metrics": normalized[model_name],
                "metric_ranks": metric_ranks[model_name],
            })

        return ModelRankingResult(
            rankings=rankings,
            metric_weights=dict(self.metric_weights),
            total_models=len(rankings),
        )