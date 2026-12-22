from dataclasses import dataclass
from math import isfinite, log


@dataclass(frozen=True)
class PerformanceMetrics:
    total_predictions: int
    correct_predictions: int
    incorrect_predictions: int
    accuracy: float
    log_loss: float
    brier_score: float

    def __post_init__(self):
        if self.total_predictions < 1:
            raise ValueError("Total predictions must be positive")

        if self.correct_predictions + self.incorrect_predictions != self.total_predictions:
            raise ValueError("Prediction counts do not match total")

        for name in ("accuracy", "log_loss", "brier_score"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be finite")

        if not 0 <= self.accuracy <= 1:
            raise ValueError("Accuracy must be between 0 and 1")

        if self.log_loss < 0 or self.brier_score < 0:
            raise ValueError("Loss metrics cannot be negative")

    @classmethod
    def calculate(cls, records):
        records = list(records)

        if not records:
            raise ValueError("Cannot calculate metrics without records")

        if any(not record.is_evaluated for record in records):
            raise ValueError("All records must be evaluated")

        correct = sum(
            record.predicted_result == record.actual_result
            for record in records
        )

        log_loss = 0.0
        brier_score = 0.0

        for record in records:
            actual = record.actual_result
            actual_probability = record.probabilities[actual]

            log_loss -= log(max(actual_probability, 1e-15))

            for outcome in ("1", "X", "2"):
                expected = 1.0 if outcome == actual else 0.0
                difference = record.probabilities[outcome] - expected
                brier_score += difference ** 2

        total = len(records)

        return cls(
            total_predictions=total,
            correct_predictions=correct,
            incorrect_predictions=total - correct,
            accuracy=correct / total,
            log_loss=log_loss / total,
            brier_score=brier_score / total,
        )