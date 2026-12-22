from copy import deepcopy
from datetime import datetime, timezone
import math

from football_ai.training.champion_record import ChampionRecord
from football_ai.training.champion_history_entry import (
    ChampionHistoryEntry,
)


class ChampionRegistry:
    def __init__(self):
        self._champion = None
        self._history = []

    def initialize(self, model_name, metrics, appointed_at=None):
        if self._champion is not None:
            raise ValueError("Champion is already initialized")

        self._validate_model_name(model_name)
        self._validate_metrics(metrics)

        timestamp = appointed_at or datetime.now(timezone.utc)
        self._validate_timestamp(timestamp)

        self._champion = ChampionRecord(
            model_name=model_name,
            metrics=deepcopy(metrics),
            appointed_at=timestamp,
            generation=1,
        )

        return self.get_champion()

    def promote(
        self,
        validation_result,
        challenger_metrics,
        promoted_at=None,
    ):
        if self._champion is None:
            raise ValueError("Champion is not initialized")

        if validation_result is None:
            raise ValueError("Validation result is required")

        if not getattr(validation_result, "promoted", False):
            raise ValueError("Challenger was not approved for promotion")

        if validation_result.champion_name != self._champion.model_name:
            raise ValueError(
                "Validation champion does not match current champion"
            )

        challenger_name = validation_result.challenger_name

        self._validate_model_name(challenger_name)

        if challenger_name == self._champion.model_name:
            raise ValueError("Challenger is already the current champion")

        self._validate_metrics(challenger_metrics)

        timestamp = promoted_at or datetime.now(timezone.utc)
        self._validate_timestamp(timestamp)

        weighted_improvement = validation_result.weighted_improvement

        if (
            isinstance(weighted_improvement, bool)
            or not isinstance(weighted_improvement, (int, float))
            or not math.isfinite(weighted_improvement)
        ):
            raise ValueError("Invalid weighted improvement")

        previous = self._champion
        generation = previous.generation + 1

        new_record = ChampionRecord(
            model_name=challenger_name,
            metrics=deepcopy(challenger_metrics),
            appointed_at=timestamp,
            generation=generation,
        )

        history_entry = ChampionHistoryEntry(
            previous_model=previous.model_name,
            new_model=challenger_name,
            previous_metrics=deepcopy(previous.metrics),
            new_metrics=deepcopy(challenger_metrics),
            weighted_improvement=float(weighted_improvement),
            promoted_at=timestamp,
            generation=generation,
        )

        self._champion = new_record
        self._history.append(history_entry)

        return self.get_champion()

    def get_champion(self):
        if self._champion is None:
            return None

        return deepcopy(self._champion)

    def get_history(self):
        return deepcopy(self._history)

    def is_champion(self, model_name):
        return (
            self._champion is not None
            and self._champion.model_name == model_name
        )

    @property
    def total_promotions(self):
        return len(self._history)

    @property
    def current_generation(self):
        if self._champion is None:
            return 0

        return self._champion.generation

    @staticmethod
    def _validate_model_name(model_name):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name is required")

    @staticmethod
    def _validate_metrics(metrics):
        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Model metrics must be a non-empty dictionary")

        for metric, value in metrics.items():
            if not isinstance(metric, str) or not metric.strip():
                raise ValueError("Metric names must be non-empty strings")

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid metric value: {metric}")

    @staticmethod
    def _validate_timestamp(timestamp):
        if not isinstance(timestamp, datetime):
            raise TypeError("Timestamp must be a datetime")

        if timestamp.tzinfo is None:
            raise ValueError("Timestamp must be timezone-aware")