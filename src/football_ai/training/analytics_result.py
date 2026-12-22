from dataclasses import dataclass, field


@dataclass
class AnalyticsResult:
    total_runs: int
    model_statistics: dict
    metric_trends: dict
    best_models: dict
    metric_directions: dict = field(default_factory=dict)

    @property
    def total_models(self):
        return len(self.model_statistics)

    def get_model_statistics(self, model_name):
        return self.model_statistics.get(model_name)

    def get_best_model(self, metric):
        return self.best_models.get(metric)

    def get_metric_trend(self, model_name, metric):
        return (
            self.metric_trends
            .get(model_name, {})
            .get(metric)
        )