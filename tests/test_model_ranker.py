import pytest

from football_ai.training.model_ranker import ModelRanker


def test_ranker_selects_best_model():
    ranker = ModelRanker()

    result = ranker.rank({
        "elo": {
            "accuracy": 0.60,
            "log_loss": 0.90,
            "brier_score": 0.60,
        },
        "poisson": {
            "accuracy": 0.75,
            "log_loss": 0.65,
            "brier_score": 0.45,
        },
    })

    assert result.best_model["model"] == "poisson"


def test_ranker_assigns_ranks():
    ranker = ModelRanker()

    result = ranker.rank({
        "elo": {
            "accuracy": 0.60,
            "log_loss": 0.90,
            "brier_score": 0.60,
        },
        "poisson": {
            "accuracy": 0.75,
            "log_loss": 0.65,
            "brier_score": 0.45,
        },
    })

    assert result.get_rank("poisson") == 1
    assert result.get_rank("elo") == 2


def test_ranker_normalizes_weights():
    ranker = ModelRanker({
        "accuracy": 2,
        "log_loss": 3,
    })

    assert sum(ranker.metric_weights.values()) == pytest.approx(1.0)


def test_ranker_supports_custom_weights():
    ranker = ModelRanker({
        "accuracy": 1.0,
    })

    result = ranker.rank({
        "elo": {"accuracy": 0.6},
        "poisson": {"accuracy": 0.8},
    })

    assert result.best_model["model"] == "poisson"


def test_ranker_handles_empty_metrics():
    result = ModelRanker().rank({})

    assert result.total_models == 0
    assert result.best_model is None


def test_ranker_rejects_missing_metric():
    ranker = ModelRanker()

    with pytest.raises(ValueError, match="Missing or invalid"):
        ranker.rank({
            "elo": {"accuracy": 0.6},
        })


def test_ranker_rejects_negative_weight():
    with pytest.raises(ValueError, match="non-negative"):
        ModelRanker({"accuracy": -1})


def test_ranker_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unsupported"):
        ModelRanker({"unknown": 1})


def test_ranker_returns_model_details():
    ranker = ModelRanker()

    result = ranker.rank({
        "elo": {
            "accuracy": 0.6,
            "log_loss": 0.9,
            "brier_score": 0.6,
        },
    })

    model = result.get_model("elo")

    assert model["rank"] == 1
    assert "metric_ranks" in model