from dataclasses import FrozenInstanceError

import pytest

from football_ai.models.model_info import ModelInfo


def test_creates_model_info():
    info = ModelInfo(
        name="elo",
        model_type="elo",
    )

    assert info.name == "elo"
    assert info.model_type == "elo"


def test_rejects_empty_name():
    with pytest.raises(ValueError, match="name"):
        ModelInfo(name="", model_type="elo")


def test_rejects_empty_model_type():
    with pytest.raises(ValueError, match="type"):
        ModelInfo(name="elo", model_type="")


def test_model_info_is_immutable():
    info = ModelInfo(name="elo", model_type="elo")

    with pytest.raises(FrozenInstanceError):
        info.name = "poisson"