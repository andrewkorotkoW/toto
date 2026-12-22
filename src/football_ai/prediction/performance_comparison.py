from dataclasses import dataclass

from football_ai.prediction.performance_window import PerformanceWindow


@dataclass(frozen=True)
class PerformanceComparison:
    baseline: PerformanceWindow
    current: PerformanceWindow
    accuracy_change: float
    log_loss_change: float
    brier_score_change: float
    accuracy_degraded: bool
    log_loss_degraded: bool
    brier_score_degraded: bool

    @property
    def has_degradation(self) -> bool:
        return (
            self.accuracy_degraded
            or self.log_loss_degraded
            or self.brier_score_degraded
        )

    @classmethod
    def compare(cls, baseline, current):
        old = baseline.metrics
        new = current.metrics

        accuracy_change = new.accuracy - old.accuracy
        log_loss_change = new.log_loss - old.log_loss
        brier_score_change = new.brier_score - old.brier_score

        return cls(
            baseline=baseline,
            current=current,
            accuracy_change=accuracy_change,
            log_loss_change=log_loss_change,
            brier_score_change=brier_score_change,
            accuracy_degraded=accuracy_change < 0,
            log_loss_degraded=log_loss_change > 0,
            brier_score_degraded=brier_score_change > 0,
        )