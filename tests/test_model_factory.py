import pytest

from football_ai.models import ModelConfig, ModelFactory
from football_ai.models.elo.elo_model import EloModel
from football_ai.models.poisson.poisson_model import PoissonModel
from football_ai.models.ensemble.ensemble_model import EnsembleModel


def test_factory_creates_elo_model():
    config = ModelConfig(
        model_type="elo",
        params={"k_factor": 25},
    )

    model = ModelFactory.create(config)

    assert isinstance(model, EloModel)
    assert model.k_factor == 25


def test_factory_creates_poisson_model():
    config = ModelConfig(
        model_type="poisson",
        params={"smoothing": 3.0},
    )

    model = ModelFactory.create(config)

    assert isinstance(model, PoissonModel)
    assert model.smoothing == 3.0


def test_factory_creates_ensemble():
    config = ModelConfig(
        model_type="ensemble",
        components={
            "elo": ModelConfig("elo"),
            "poisson": ModelConfig("poisson"),
        },
        weights={"elo": 0.4, "poisson": 0.6},
    )

    model = ModelFactory.create(config)

    assert isinstance(model, EnsembleModel)
    assert set(model.models) == {"elo", "poisson"}


def test_factory_creates_nested_ensemble():
    config = ModelConfig(
        model_type="ensemble",
        components={
            "inner": ModelConfig(
                model_type="ensemble",
                components={
                    "elo": ModelConfig("elo"),
                    "poisson": ModelConfig("poisson"),
                },
            ),
            "outer_elo": ModelConfig("elo"),
        },
    )

    model = ModelFactory.create(config)

    assert isinstance(model, EnsembleModel)
    assert isinstance(model.models["inner"], EnsembleModel)


def test_factory_rejects_invalid_config_type():
    with pytest.raises(TypeError, match="ModelConfig"):
        ModelFactory.create({"model_type": "elo"})


def test_factory_preserves_default_elo_parameters():
    model = ModelFactory.create(ModelConfig("elo"))

    assert isinstance(model, EloModel)
    assert model.k_factor == 20


def test_factory_preserves_default_poisson_parameters():
    model = ModelFactory.create(ModelConfig("poisson"))

    assert isinstance(model, PoissonModel)
    assert model.smoothing == 5.0


def test_factory_creates_ensemble_with_equal_weights():
    config = ModelConfig(
        model_type="ensemble",
        components={
            "elo": ModelConfig("elo"),
            "poisson": ModelConfig("poisson"),
        },
    )

    model = ModelFactory.create(config)

    assert model.weights["elo"] == pytest.approx(0.5)
    assert model.weights["poisson"] == pytest.approx(0.5)