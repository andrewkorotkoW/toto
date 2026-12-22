from collections import defaultdict

from football_ai.training.analytics_result import AnalyticsResult
from football_ai.training.training_run import TrainingRun


class TrainingHistoryAnalyzer:
    DEFAULT_DIRECTIONS = {
        "accuracy": "higher",
        "log_loss": "lower",
        "brier_score": "lower",
        "ece": "lower",
        "macro_ece": "lower",
        "macro_brier": "lower",
    }

    def __init__(self, metric_directions=None):
        self.metric_directions = dict(self.DEFAULT_DIRECTIONS)

        if metric_directions:
            self.metric_directions.update(metric_directions)

        for metric, direction in self.metric_directions.items():
            if direction not in {"higher", "lower"}:
                raise ValueError(
                    f"Invalid direction for metric {metric}"
                )

    def analyze(self, runs):
        runs = list(runs)

        for run in runs:
            if not isinstance(run, TrainingRun):
                raise TypeError("All items must be TrainingRun")

        runs.sort(key=lambda run: run.trained_at)

        values = defaultdict(lambda: defaultdict(list))

        for run in runs:
            for model_name, metrics in run.metrics.items():
                if not isinstance(metrics, dict):
                    continue

                for metric, value in metrics.items():
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                    ):
                        continue

                    values[model_name][metric].append(
                        (run.trained_at, float(value))
                    )

        model_statistics = {}
        metric_trends = {}

        for model_name, model_metrics in values.items():
            model_statistics[model_name] = {}
            metric_trends[model_name] = {}

            for metric, observations in model_metrics.items():
                metric_values = [
                    value for _, value in observations
                ]

                model_statistics[model_name][metric] = {
                    "runs": len(metric_values),
                    "average": sum(metric_values) / len(metric_values),
                    "best": self._best_value(metric, metric_values),
                    "worst": self._worst_value(metric, metric_values),
                    "latest": metric_values[-1],
                }

                metric_trends[model_name][metric] = (
                    self._calculate_trend(metric_values)
                )

        best_models = self._find_best_models(model_statistics)

        return AnalyticsResult(
            total_runs=len(runs),
            model_statistics=model_statistics,
            metric_trends=metric_trends,
            best_models=best_models,
            metric_directions=dict(self.metric_directions),
        )

    def _find_best_models(self, statistics):
        candidates = defaultdict(list)

        for model_name, metrics in statistics.items():
            for metric, values in metrics.items():
                candidates[metric].append(
                    (model_name, values["average"])
                )

        best_models = {}

        for metric, models in candidates.items():
            direction = self.metric_directions.get(metric)

            if direction == "higher":
                best = max(models, key=lambda item: item[1])
            elif direction == "lower":
                best = min(models, key=lambda item: item[1])
            else:
                continue

            best_models[metric] = {
                "model": best[0],
                "value": best[1],
            }

        return best_models

    def _best_value(self, metric, values):
        direction = self.metric_directions.get(metric)

        if direction == "higher":
            return max(values)

        if direction == "lower":
            return min(values)

        return None

    def _worst_value(self, metric, values):
        direction = self.metric_directions.get(metric)

        if direction == "higher":
            return min(values)

        if direction == "lower":
            return max(values)

        return None

    @staticmethod
    def _calculate_trend(values):
        if len(values) < 2:
            return {
                "change": 0.0,
                "direction": "insufficient_data",
            }

        change = values[-1] - values[0]

        if change > 0:
            direction = "increasing"
        elif change < 0:
            direction = "decreasing"
        else:
            direction = "stable"

        return {
            "change": change,
            "direction": direction,
        }