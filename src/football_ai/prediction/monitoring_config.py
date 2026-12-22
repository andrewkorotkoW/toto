from dataclasses import dataclass


@dataclass(frozen=True)
class MonitoringConfig:
    window_size: int = 50
    min_samples: int = 10
    accuracy_drop_threshold: float = 0.05
    log_loss_increase_threshold: float = 0.10
    brier_score_increase_threshold: float = 0.05

    def __post_init__(self):
        if (
            not isinstance(self.window_size, int)
            or isinstance(self.window_size, bool)
            or self.window_size < 1
        ):
            raise ValueError("Window size must be a positive integer")

        if (
            not isinstance(self.min_samples, int)
            or isinstance(self.min_samples, bool)
            or self.min_samples < 1
        ):
            raise ValueError("Minimum samples must be a positive integer")

        if self.min_samples > self.window_size:
            raise ValueError("Minimum samples cannot exceed window size")

        for name in (
            "accuracy_drop_threshold",
            "log_loss_increase_threshold",
            "brier_score_increase_threshold",
        ):
            value = getattr(self, name)

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value < 0
                or value != value
                or value == float("inf")
                or value == float("-inf")
            ):
                raise ValueError(f"{name} must be a finite non-negative number")