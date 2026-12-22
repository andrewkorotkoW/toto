from dataclasses import dataclass

from football_ai.prediction.champion_prediction_metrics import (
    ChampionPredictionMetrics,
)


@dataclass(frozen=True)
class ChampionPredictionReport:
    total_predictions: int
    evaluated_predictions: int
    pending_predictions: int
    overall_accuracy: float | None
    champion_metrics: tuple[ChampionPredictionMetrics, ...]

    def get_champion_metrics(
        self,
        champion_name: str,
        generation: int,
    ) -> ChampionPredictionMetrics | None:
        for metrics in self.champion_metrics:
            if (
                metrics.champion_name == champion_name
                and metrics.champion_generation == generation
            ):
                return metrics

        return None