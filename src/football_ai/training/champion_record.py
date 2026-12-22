from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ChampionRecord:
    model_name: str
    metrics: dict
    appointed_at: datetime
    generation: int

    def __post_init__(self):
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("Champion model name is required")

        if not isinstance(self.metrics, dict):
            raise TypeError("Champion metrics must be a dictionary")

        if self.appointed_at.tzinfo is None:
            raise ValueError("appointed_at must be timezone-aware")

        if self.generation < 1:
            raise ValueError("generation must be positive")

    def get_metric(self, metric):
        return self.metrics.get(metric)