from dataclasses import dataclass


@dataclass(frozen=True)
class ChampionPredictionMetrics:
    champion_name: str
    champion_generation: int
    total_predictions: int
    correct_predictions: int
    incorrect_predictions: int
    accuracy: float
    log_loss: float
    brier_score: float