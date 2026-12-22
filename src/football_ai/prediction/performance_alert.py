from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceAlert:
    metric_name: str
    severity: str
    observed_change: float
    threshold: float
    message: str

    def __post_init__(self):
        if self.severity not in {"warning", "critical"}:
            raise ValueError("Invalid alert severity")

        if not self.metric_name:
            raise ValueError("Metric name is required")

        if not self.message:
            raise ValueError("Alert message is required")

        if self.threshold < 0:
            raise ValueError("Threshold cannot be negative")