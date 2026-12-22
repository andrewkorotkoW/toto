from dataclasses import asdict, is_dataclass
from enum import Enum

import numpy as np

from football_ai.models.model_config import ModelConfig
from football_ai.training.training_run import TrainingRun


class TrainingHistoryService:
    def __init__(self, repository):
        self.repository = repository

    def save_training(
        self,
        result,
        model_configs,
        competition=None,
    ):
        if not isinstance(model_configs, dict) or not model_configs:
            raise ValueError("model_configs must be a non-empty dictionary")

        configs = {
            name: self._serialize_config(config)
            for name, config in model_configs.items()
        }

        metrics = self._to_json_value(result.metrics)

        run = TrainingRun(
            model_names=list(result.models.keys()),
            model_configs=configs,
            metrics=metrics,
            train_matches=result.train_matches,
            test_matches=result.test_matches,
            competition=competition,
        )

        return self.repository.add(run)

    def get_history(self):
        return self.repository.get_all()

    def get_latest(self):
        return self.repository.latest()

    def get_run(self, run_id):
        return self.repository.get_by_id(run_id)

    def compare(self, first_run_id, second_run_id):
        first = self.get_run(first_run_id)
        second = self.get_run(second_run_id)

        if first is None or second is None:
            raise ValueError("Training run not found")

        return {
            "first_run": first,
            "second_run": second,
            "common_models": sorted(
                set(first.model_names) & set(second.model_names)
            ),
            "metrics": {
                name: {
                    "first": first.metrics.get(name),
                    "second": second.metrics.get(name),
                }
                for name in sorted(
                    set(first.metrics) | set(second.metrics)
                )
            },
        }

    @classmethod
    def _serialize_config(cls, config):
        if isinstance(config, ModelConfig):
            return cls._to_json_value({
                "model_type": config.model_type,
                "params": config.params,
                "components": config.components,
                "weights": config.weights,
            })

        return cls._to_json_value(config)

    @classmethod
    def _to_json_value(cls, value):
        if is_dataclass(value):
            return cls._to_json_value(asdict(value))

        if isinstance(value, dict):
            return {
                str(key): cls._to_json_value(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [cls._to_json_value(item) for item in value]

        if isinstance(value, Enum):
            return value.value

        if isinstance(value, np.generic):
            return value.item()

        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        raise TypeError(
            f"Unsupported value for training history: {type(value).__name__}"
        )