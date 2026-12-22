from football_ai.models.model_config import ModelConfig
from football_ai.models.elo.elo_model import EloModel
from football_ai.models.poisson.poisson_model import PoissonModel
from football_ai.models.ensemble.ensemble_model import EnsembleModel


class ModelFactory:

    @staticmethod
    def create(config: ModelConfig):
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")

        if config.model_type == "elo":
            return EloModel(**config.params)

        if config.model_type == "poisson":
            return PoissonModel(**config.params)

        if config.model_type == "ensemble":
            models = {
                name: ModelFactory.create(component_config)
                for name, component_config in config.components.items()
            }

            return EnsembleModel(
                models=models,
                weights=config.weights,
            )

        raise ValueError(
            f"Unsupported model type: {config.model_type}"
        )