from football_ai.training.training_history_analyzer import (
    TrainingHistoryAnalyzer,
)


class TrainingHistoryAnalyticsService:
    def __init__(self, repository, analyzer=None):
        self.repository = repository
        self.analyzer = analyzer or TrainingHistoryAnalyzer()

    def analyze_history(self):
        runs = self.repository.get_all()
        return self.analyzer.analyze(runs)

    def analyze_model(self, model_name):
        result = self.analyze_history()

        statistics = result.get_model_statistics(model_name)

        if statistics is None:
            return None

        return {
            "model": model_name,
            "statistics": statistics,
            "trends": result.metric_trends.get(model_name, {}),
        }

    def get_best_model(self, metric):
        result = self.analyze_history()
        return result.get_best_model(metric)

    def get_metric_trend(self, model_name, metric):
        result = self.analyze_history()
        return result.get_metric_trend(model_name, metric)