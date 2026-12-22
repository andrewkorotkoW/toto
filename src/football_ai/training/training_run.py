from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass
class TrainingRun:
    model_names: list[str]
    model_configs: dict
    metrics: dict
    train_matches: int
    test_matches: int
    competition: str | None = None
    run_id: str = field(default_factory=lambda: str(uuid4()))
    trained_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self):
        if not self.run_id or not self.run_id.strip():
            raise ValueError("Run ID is required")

        if not self.model_names:
            raise ValueError("At least one model is required")

        if len(self.model_names) != len(set(self.model_names)):
            raise ValueError("Model names must be unique")

        if self.train_matches < 0 or self.test_matches < 0:
            raise ValueError("Match counts cannot be negative")

        if self.trained_at.tzinfo is None:
            raise ValueError("Training date must include timezone")

        if not isinstance(self.model_configs, dict):
            raise TypeError("Model configs must be a dictionary")

        if not isinstance(self.metrics, dict):
            raise TypeError("Metrics must be a dictionary")

        self.trained_at = self.trained_at.astimezone(timezone.utc)

    @property
    def total_matches(self):
        return self.train_matches + self.test_matches

    @property
    def total_models(self):
        return len(self.model_names)