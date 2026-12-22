import pytest

from football_ai.models import ModelConfig, ModelManager


class DummyModel:
    def __init__(self, result=None):
        self.result = result or {
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.2,
        }

    def predict(self, home_team_id, away_team_id):
        return self.result


def test_register_model():
    manager = ModelManager()
    model = DummyModel()

    info = manager.register("test", model)

    assert info.name == "test"
    assert manager.get("test") is model
    assert manager.total_models == 1


def test_register_rejects_empty_name():
    manager = ModelManager()

    with pytest.raises(ValueError, match="name"):
        manager.register("", DummyModel())


def test_register_rejects_model_without_predict():
    manager = ModelManager()

    with pytest.raises(ValueError, match="predict"):
        manager.register("broken", object())


def test_register_rejects_duplicate_name():
    manager = ModelManager()

    manager.register("test", DummyModel())

    with pytest.raises(ValueError, match="already registered"):
        manager.register("test", DummyModel())


def test_create_model_from_config():
    manager = ModelManager()

    info = manager.create(
        "elo",
        ModelConfig("elo"),
    )

    assert info.model_type == "elo"
    assert manager.total_models == 1


def test_create_rejects_invalid_config():
    manager = ModelManager()

    with pytest.raises(TypeError, match="ModelConfig"):
        manager.create("elo", {})


def test_get_unknown_model():
    manager = ModelManager()

    with pytest.raises(KeyError, match="Unknown model"):
        manager.get("unknown")


def test_get_info():
    manager = ModelManager()

    manager.register("test", DummyModel())

    info = manager.get_info("test")

    assert info.name == "test"
    assert info.model_type == "DummyModel"


def test_get_info_unknown_model():
    manager = ModelManager()

    with pytest.raises(KeyError, match="Unknown model"):
        manager.get_info("unknown")


def test_remove_model():
    manager = ModelManager()

    manager.register("test", DummyModel())
    manager.remove("test")

    assert manager.total_models == 0
    assert manager.list_models() == []


def test_remove_unknown_model():
    manager = ModelManager()

    with pytest.raises(KeyError, match="Unknown model"):
        manager.remove("unknown")


def test_list_models():
    manager = ModelManager()

    manager.register("elo", DummyModel())
    manager.register("poisson", DummyModel())

    models = manager.list_models()

    assert [info.name for info in models] == [
        "elo",
        "poisson",
    ]


def test_predict_single_model():
    manager = ModelManager()

    manager.register("elo", DummyModel())

    result = manager.predict("elo", "A", "B")

    assert result["p_home"] == 0.5
    assert result["p_draw"] == 0.3
    assert result["p_away"] == 0.2


def test_predict_all_models():
    manager = ModelManager()

    manager.register("elo", DummyModel())
    manager.register(
        "poisson",
        DummyModel({
            "p_home": 0.4,
            "p_draw": 0.4,
            "p_away": 0.2,
        }),
    )

    results = manager.predict_all("A", "B")

    assert set(results) == {"elo", "poisson"}
    assert results["elo"]["p_home"] == 0.5
    assert results["poisson"]["p_draw"] == 0.4


def test_clear_removes_all_models():
    manager = ModelManager()

    manager.register("elo", DummyModel())
    manager.register("poisson", DummyModel())

    manager.clear()

    assert manager.total_models == 0
    assert manager.list_models() == []