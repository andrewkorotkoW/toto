import pytest

from football_ai.models.ensemble.ensemble_model import EnsembleModel


class DummyModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.fit_calls = []
        self.predict_calls = []

    def fit(self, matches, competition=None):
        self.fit_calls.append((matches, competition))
        return self

    def predict(self, home_team_id, away_team_id):
        self.predict_calls.append((home_team_id, away_team_id))
        return self.prediction


def prediction(home, draw, away):
    return {
        "p_home": home,
        "p_draw": draw,
        "p_away": away,
    }


def make_ensemble(weights=None):
    models = {
        "elo": DummyModel(prediction(0.6, 0.2, 0.2)),
        "poisson": DummyModel(prediction(0.4, 0.3, 0.3)),
    }

    return EnsembleModel(models, weights), models


def test_ensemble_uses_equal_weights_by_default():
    ensemble, _ = make_ensemble()

    assert ensemble.weights == {
        "elo": 0.5,
        "poisson": 0.5,
    }


def test_ensemble_normalizes_weights():
    ensemble, _ = make_ensemble(
        {"elo": 2, "poisson": 3}
    )

    assert ensemble.weights["elo"] == pytest.approx(0.4)
    assert ensemble.weights["poisson"] == pytest.approx(0.6)


def test_ensemble_combines_probabilities():
    ensemble, _ = make_ensemble(
        {"elo": 0.4, "poisson": 0.6}
    )

    result = ensemble.predict("A", "B")

    assert result["p_home"] == pytest.approx(0.48)
    assert result["p_draw"] == pytest.approx(0.26)
    assert result["p_away"] == pytest.approx(0.26)


def test_ensemble_probabilities_sum_to_one():
    ensemble, _ = make_ensemble()

    result = ensemble.predict("A", "B")

    assert sum(result.values()) == pytest.approx(1.0)


def test_ensemble_calls_all_models():
    ensemble, models = make_ensemble()

    ensemble.predict("TEAM_A", "TEAM_B")

    for model in models.values():
        assert model.predict_calls == [
            ("TEAM_A", "TEAM_B")
        ]


def test_ensemble_fit_calls_all_models():
    ensemble, models = make_ensemble()
    matches = ["match-1", "match-2"]

    result = ensemble.fit(
        matches,
        competition="League A",
    )

    assert result is ensemble

    for model in models.values():
        assert model.fit_calls == [
            (matches, "League A")
        ]


def test_ensemble_rejects_empty_models():
    with pytest.raises(ValueError, match="At least one model"):
        EnsembleModel({})


def test_ensemble_rejects_model_without_predict():
    with pytest.raises(ValueError, match="predict"):
        EnsembleModel({"broken": object()})


def test_ensemble_rejects_missing_weights():
    models = {
        "elo": DummyModel(prediction(0.5, 0.3, 0.2)),
        "poisson": DummyModel(prediction(0.4, 0.3, 0.3)),
    }

    with pytest.raises(ValueError, match="exactly"):
        EnsembleModel(models, {"elo": 1.0})


def test_ensemble_rejects_negative_weights():
    models = {
        "elo": DummyModel(prediction(0.5, 0.3, 0.2)),
    }

    with pytest.raises(ValueError, match="non-negative"):
        EnsembleModel(models, {"elo": -1})


def test_ensemble_rejects_zero_total_weight():
    models = {
        "elo": DummyModel(prediction(0.5, 0.3, 0.2)),
    }

    with pytest.raises(ValueError, match="positive"):
        EnsembleModel(models, {"elo": 0})


def test_ensemble_rejects_invalid_probability():
    models = {
        "broken": DummyModel(prediction(1.2, -0.1, -0.1)),
    }

    ensemble = EnsembleModel(models)

    with pytest.raises(ValueError, match="invalid"):
        ensemble.predict("A", "B")


def test_ensemble_rejects_probabilities_not_summing_to_one():
    models = {
        "broken": DummyModel(prediction(0.5, 0.3, 0.3)),
    }

    ensemble = EnsembleModel(models)

    with pytest.raises(ValueError, match="sum to 1"):
        ensemble.predict("A", "B")


def test_ensemble_rejects_missing_probability():
    models = {
        "broken": DummyModel({
            "p_home": 0.5,
            "p_draw": 0.5,
        }),
    }

    ensemble = EnsembleModel(models)

    with pytest.raises(ValueError, match="missing probabilities"):
        ensemble.predict("A", "B")


def test_ensemble_rejects_model_without_fit():
    class PredictionOnlyModel:
        def predict(self, home_team_id, away_team_id):
            return prediction(0.5, 0.3, 0.2)

    ensemble = EnsembleModel({
        "model": PredictionOnlyModel()
    })

    with pytest.raises(ValueError, match="implement fit"):
        ensemble.fit([])