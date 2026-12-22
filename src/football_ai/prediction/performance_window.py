from dataclasses import dataclass
from datetime import datetime

from football_ai.prediction.performance_metrics import PerformanceMetrics


@dataclass(frozen=True)
class PerformanceWindow:
    window_name: str
    start_at: datetime
    end_at: datetime
    metrics: PerformanceMetrics

    def __post_init__(self):
        if not self.window_name:
            raise ValueError("Window name is required")

        if self.start_at.tzinfo is None or self.end_at.tzinfo is None:
            raise ValueError("Window timestamps must include timezone")

        if self.start_at > self.end_at:
            raise ValueError("Window start cannot be after its end")