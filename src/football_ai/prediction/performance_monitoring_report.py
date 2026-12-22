from dataclasses import dataclass

from football_ai.prediction.performance_alert import PerformanceAlert
from football_ai.prediction.performance_comparison import PerformanceComparison
from football_ai.prediction.performance_window import PerformanceWindow


@dataclass(frozen=True)
class PerformanceMonitoringReport:
    champion_name: str
    champion_generation: int
    total_predictions: int
    evaluated_predictions: int
    pending_predictions: int
    current_window: PerformanceWindow | None
    baseline_window: PerformanceWindow | None
    comparison: PerformanceComparison | None
    alerts: tuple[PerformanceAlert, ...]
    status: str

    def __post_init__(self):
        if self.status not in {"healthy", "warning", "insufficient_data"}:
            raise ValueError("Invalid monitoring status")

        if self.total_predictions != (
            self.evaluated_predictions + self.pending_predictions
        ):
            raise ValueError("Prediction counts do not match")

    @property
    def has_alerts(self) -> bool:
        return bool(self.alerts)

    @property
    def is_monitoring_ready(self) -> bool:
        return self.status != "insufficient_data"