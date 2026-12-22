import pytest

from football_ai.models.model_config import ModelConfig


def test_creates_elo_config():
    config = ModelConfig(
        model_type="elo",
        params={"k_factor": 20},
    )

    assert config.model_type == "elo"
    assert config.params["k_factor"] == 20


def test_normalizes_model_type():
    config = ModelConfig(model_type=" ELO ")

    assert config.model_type == "elo"


def test_rejects_unsupported_model_type():
    with pytest.raises(ValueError, match="Unsupported"):
        ModelConfig(model_type="unknown")


def test_creates_ensemble_config():
    config = ModelConfig(
        model_type="ensemble",
        components={
            "elo": ModelConfig("elo"),
            "poisson": ModelConfig("poisson"),
        },
        weights={"elo": 0.4, "poisson": 0.6},
    )

    assert len(config.components) == 2
    assert config.weights["elo"] == 0.4


def test_ensemble_requires_components():
    with pytest.raises(ValueError, match="at least one component"):
        ModelConfig(model_type="ensemble")


def test_ensemble_weights_must_match_components():
    with pytest.raises(ValueError, match="match ensemble"):
        ModelConfig(
            model_type="ensemble",
            components={"elo": ModelConfig("elo")},
            weights={"poisson": 1.0},
        )


def test_ensemble_rejects_negative_weight():
    with pytest.raises(ValueError, match="non-negative"):
        ModelConfig(
            model_type="ensemble",
            components={"elo": ModelConfig("elo")},
            weights={"elo": -1},
        )


def test_ensemble_rejects_zero_weights():
    with pytest.raises(ValueError, match="positive"):
        ModelConfig(
            model_type="ensemble",
            components={"elo": ModelConfig("elo")},
            weights={"elo": 0},
        )


def test_non_ensemble_cannot_have_components():
    with pytest.raises(ValueError, match="Only ensemble"):
        ModelConfig(
            model_type="elo",
            components={"poisson": ModelConfig("poisson")},
        )


def test_non_ensemble_cannot_have_weights():
    with pytest.raises(ValueError, match="Only ensemble"):
        ModelConfig(
            model_type="elo",
            weights={"elo": 1.0},
        )


def test_rejects_invalid_params_type():
    with pytest.raises(TypeError, match="params"):
        ModelConfig(model_type="elo", params=[])