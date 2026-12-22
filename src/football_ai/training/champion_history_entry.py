from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ChampionHistoryEntry:
    previous_model: str
    new_model: str
    previous_metrics: dict
    new_metrics: dict
    weighted_improvement: float
    promoted_at: datetime
    generation: int

    def __post_init__(self):
        if not self.previous_model or not self.new_model:
            raise ValueError("Both model names are required")

        if self.previous_model == self.new_model:
            raise ValueError("Previous and new models must be different")

        if self.promoted_at.tzinfo is None:
            raise ValueError("promoted_at must be timezone-aware")

        if self.generation < 2:
            raise ValueError("Promotion generation must be at least 2")