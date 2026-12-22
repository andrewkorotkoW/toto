from football_ai.models.model_config import ModelConfig
from football_ai.models.model_factory import ModelFactory
from football_ai.models.model_info import ModelInfo
from football_ai.models.model_registry import ModelRegistry


class ModelManager:
    def __init__(self, registry=None):
        self.registry = registry or ModelRegistry()
        self._models = {}
        self._model_info = {}

    def register(self, name, model, model_type=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Model name is required")

        name = name.strip()

        if name in self._models:
            raise ValueError(f"Model already registered: {name}")

        if not callable(getattr(model, "predict", None)):
            raise ValueError("Model must implement predict()")

        resolved_type = model_type or type(model).__name__

        info = ModelInfo(
            name=name,
            model_type=resolved_type,
        )

        self.registry.register(name, model)

        self._models[name] = model
        self._model_info[name] = info

        return info

    def create(self, name, config):
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")

        model = ModelFactory.create(config)

        return self.register(
            name=name,
            model=model,
            model_type=config.model_type,
        )

    def get(self, name):
        try:
            return self._models[name]
        except KeyError:
            raise KeyError(f"Unknown model: {name}") from None

    def get_info(self, name):
        try:
            return self._model_info[name]
        except KeyError:
            raise KeyError(f"Unknown model: {name}") from None

    def remove(self, name):
        if name not in self._models:
            raise KeyError(f"Unknown model: {name}")

        self.registry.unregister(name)

        del self._models[name]
        del self._model_info[name]

    def list_models(self):
        return list(self._model_info.values())

    def predict(self, name, home_team_id, away_team_id):
        model = self.get(name)

        return model.predict(
            home_team_id,
            away_team_id,
        )

    def predict_all(self, home_team_id, away_team_id):
        return {
            name: model.predict(home_team_id, away_team_id)
            for name, model in self._models.items()
        }

    def clear(self):
        for name in list(self._models):
            self.remove(name)

    @property
    def total_models(self):
        return len(self._models)