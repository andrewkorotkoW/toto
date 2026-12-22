from dataclasses import dataclass
from datetime import datetime
from math import isclose, isfinite


@dataclass(frozen=True)
class PredictionHistoryRecord:
    prediction_id: str
    match_id: str
    home_team_id: str
    away_team_id: str
    champion_name: str
    champion_generation: int
    probabilities: dict[str, float]
    predicted_result: str
    confidence: float
    created_at: datetime
    actual_result: str | None = None
    evaluated_at: datetime | None = None

    def __post_init__(self):
        for field_name in (
            "prediction_id",
            "match_id",
            "home_team_id",
            "away_team_id",
            "champion_name",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} is required")

        if self.home_team_id == self.away_team_id:
            raise ValueError("Teams must be different")

        if (
            not isinstance(self.champion_generation, int)
            or isinstance(self.champion_generation, bool)
            or self.champion_generation < 1
        ):
            raise ValueError("Champion generation must be positive")

        if self.predicted_result not in {"1", "X", "2"}:
            raise ValueError("Invalid predicted result")

        if not isinstance(self.probabilities, dict):
            raise ValueError("Probabilities must be a dictionary")

        if set(self.probabilities) != {"1", "X", "2"}:
            raise ValueError("Probabilities must contain 1, X and 2")

        values = list(self.probabilities.values())

        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(value)
            or not 0 <= value <= 1
            for value in values
        ):
            raise ValueError("Probabilities must be between 0 and 1")

        if not isclose(sum(values), 1.0, abs_tol=1e-6):
            raise ValueError("Probabilities must sum to 1")

        if (
            not isinstance(self.confidence, (int, float))
            or isinstance(self.confidence, bool)
            or not isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Confidence must be between 0 and 1")

        if not isclose(
            self.confidence,
            self.probabilities[self.predicted_result],
            abs_tol=1e-9,
        ):
            raise ValueError("Confidence must match predicted result probability")

        if self.created_at.tzinfo is None:
            raise ValueError("Created at must include timezone")

        if self.actual_result is not None:
            if self.actual_result not in {"1", "X", "2"}:
                raise ValueError("Invalid actual result")
            if self.evaluated_at is None:
                raise ValueError("Evaluated at is required")

        if self.evaluated_at is not None and self.evaluated_at.tzinfo is None:
            raise ValueError("Evaluated at must include timezone")

        object.__setattr__(self, "probabilities", dict(self.probabilities))

    @property
    def is_evaluated(self) -> bool:
        return self.actual_result is not None

    @property
    def is_correct(self) -> bool | None:
        if self.actual_result is None:
            return None
        return self.predicted_result == self.actual_result