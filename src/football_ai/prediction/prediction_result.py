from dataclasses import dataclass
from datetime import datetime, timezone
from math import isclose, isfinite


@dataclass(frozen=True)
class PredictionResult:
    match_id: str
    home_team_id: str
    away_team_id: str
    champion_name: str
    champion_generation: int
    probabilities: dict[str, float]
    predicted_result: str
    confidence: float
    created_at: datetime

    def __post_init__(self):
        if not self.match_id:
            raise ValueError("Match ID is required")

        if not self.champion_name:
            raise ValueError("Champion name is required")

        if self.champion_generation < 1:
            raise ValueError("Champion generation must be positive")

        if self.predicted_result not in {"1", "X", "2"}:
            raise ValueError("Invalid predicted result")

        if set(self.probabilities) != {"1", "X", "2"}:
            raise ValueError("Probabilities must contain 1, X and 2")

        values = list(self.probabilities.values())

        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(value)
            or value < 0
            or value > 1
            for value in values
        ):
            raise ValueError("Probabilities must be finite values between 0 and 1")

        if not isclose(sum(values), 1.0, abs_tol=1e-6):
            raise ValueError("Probabilities must sum to 1")

        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

        if not isclose(
            self.confidence,
            self.probabilities[self.predicted_result],
            abs_tol=1e-9,
        ):
            raise ValueError("Confidence must match the predicted result probability")

        if self.created_at.tzinfo is None:
            raise ValueError("Created at must include timezone")

        object.__setattr__(self, "probabilities", dict(self.probabilities))

    @classmethod
    def create(
        cls,
        request,
        champion_name: str,
        champion_generation: int,
        probabilities: dict[str, float],
    ):
        predicted_result = max(
            ("1", "X", "2"),
            key=lambda result: probabilities[result],
        )

        return cls(
            match_id=request.match_id,
            home_team_id=request.home_team_id,
            away_team_id=request.away_team_id,
            champion_name=champion_name,
            champion_generation=champion_generation,
            probabilities=probabilities,
            predicted_result=predicted_result,
            confidence=probabilities[predicted_result],
            created_at=datetime.now(timezone.utc),
        )