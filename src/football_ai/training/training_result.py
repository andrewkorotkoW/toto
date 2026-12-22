from dataclasses import dataclass, field

import pandas as pd


@dataclass
class TrainingResult:
    models: dict
    predictions: dict
    metrics: dict
    train_matches: int
    test_matches: int
    skipped_matches: int = 0

    def __post_init__(self):
        if self.train_matches < 0 or self.test_matches < 0:
            raise ValueError("Match counts cannot be negative")

        if self.skipped_matches < 0:
            raise ValueError("Skipped matches cannot be negative")

        for name, frame in self.predictions.items():
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(
                    f"Predictions for {name} must be a DataFrame"
                )

    @property
    def total_models(self):
        return len(self.models)

    @property
    def total_predictions(self):
        return sum(len(frame) for frame in self.predictions.values())

    @property
    def model_names(self):
        return list(self.models.keys())