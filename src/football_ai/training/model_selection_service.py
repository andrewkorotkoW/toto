from football_ai.training.model_ranker import ModelRanker


class ModelSelectionService:
    def __init__(self, history_repository, ranker=None):
        self.history_repository = history_repository
        self.ranker = ranker or ModelRanker()

    def rank_latest_run(self):
        runs = self.history_repository.get_all()

        if not runs:
            return self.ranker.rank({})

        latest = max(runs, key=lambda run: run.trained_at)

        return self.ranker.rank(latest.metrics)

    def rank_average_history(self):
        runs = self.history_repository.get_all()

        accumulated = {}

        for run in runs:
            for model_name, metrics in run.metrics.items():
                if not isinstance(metrics, dict):
                    continue

                accumulated.setdefault(model_name, {})

                for metric in self.ranker.metric_weights:
                    value = metrics.get(metric)

                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                    ):
                        continue

                    accumulated[model_name].setdefault(metric, [])
                    accumulated[model_name][metric].append(float(value))

        averages = {}

        for model_name, metrics in accumulated.items():
            averages[model_name] = {
                metric: sum(values) / len(values)
                for metric, values in metrics.items()
                if values
            }

        return self.ranker.rank(averages)

    def get_best_model(self):
        result = self.rank_average_history()
        return result.best_model

    def get_model_rank(self, model_name):
        result = self.rank_average_history()
        return result.get_rank(model_name)