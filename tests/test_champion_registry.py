from datetime import datetime, timezone

import pytest

from football_ai.training.champion_registry import ChampionRegistry
from football_ai.training.model_validator import ModelValidator


def metrics(accuracy, log_loss, brier_score):
    return {
        "accuracy": accuracy,
        "log_loss": log_loss,
        "brier_score": brier_score,
    }


def validation_result():
    return ModelValidator().validate(
        "elo",
        metrics(0.60, 0.90, 0.60),
        "poisson",
        metrics(0.70, 0.70, 0.50),
    )


def test_registry_initializes_champion():
    registry = ChampionRegistry()

    champion = registry.initialize(
        "elo",
        metrics(0.60, 0.90, 0.60),
        datetime(2025, 1, 1, tzinfo=timezone.utc),
    )

    assert champion.model_name == "elo"
    assert champion.generation == 1


def test_registry_rejects_second_initialization():
    registry = ChampionRegistry()
    registry.initialize("elo", metrics(0.60, 0.90, 0.60))

    with pytest.raises(ValueError, match="already initialized"):
        registry.initialize("poisson", metrics(0.70, 0.70, 0.50))


def test_registry_promotes_approved_challenger():
    registry = ChampionRegistry()
    registry.initialize("elo", metrics(0.60, 0.90, 0.60))

    champion = registry.promote(
        validation_result(),
        metrics(0.70, 0.70, 0.50),
    )

    assert champion.model_name == "poisson"
    assert champion.generation == 2


def test_registry_rejects_unapproved_challenger():
    registry = ChampionRegistry()
    registry.initialize("elo", metrics(0.70, 0.65, 0.45))

    rejected = ModelValidator().validate(
        "elo",
        metrics(0.70, 0.65, 0.45),
        "poisson",
        metrics(0.60, 0.90, 0.60),
    )

    with pytest.raises(ValueError, match="not approved"):
        registry.promote(
            rejected,
            metrics(0.60, 0.90, 0.60),
        )

    assert registry.is_champion("elo")


def test_registry_records_promotion_history():
    registry = ChampionRegistry()
    registry.initialize("elo", metrics(0.60, 0.90, 0.60))

    registry.promote(
        validation_result(),
        metrics(0.70, 0.70, 0.50),
    )

    history = registry.get_history()

    assert len(history) == 1
    assert history[0].previous_model == "elo"
    assert history[0].new_model == "poisson"
    assert history[0].generation == 2


def test_registry_increments_generation():
    registry = ChampionRegistry()
    registry.initialize("elo", metrics(0.60, 0.90, 0.60))

    registry.promote(
        validation_result(),
        metrics(0.70, 0.70, 0.50),
    )

    second_result = ModelValidator().validate(
        "poisson",
        metrics(0.70, 0.70, 0.50),
        "catboost",
        metrics(0.80, 0.60, 0.40),
    )

    champion = registry.promote(
        second_result,
        metrics(0.80, 0.60, 0.40),
    )

    assert champion.generation == 3
    assert registry.total_promotions == 2


def test_registry_returns_none_without_champion():
    registry = ChampionRegistry()

    assert registry.get_champion() is None
    assert registry.current_generation == 0
    assert registry.total_promotions == 0


def test_registry_rejects_promotion_without_champion():
    registry = ChampionRegistry()

    with pytest.raises(ValueError, match="not initialized"):
        registry.promote(
            validation_result(),
            metrics(0.70, 0.70, 0.50),
        )


def test_registry_protects_internal_metrics_from_external_changes():
    registry = ChampionRegistry()

    original = metrics(0.60, 0.90, 0.60)
    registry.initialize("elo", original)

    original["accuracy"] = 0.99

    champion = registry.get_champion()

    assert champion.metrics["accuracy"] == 0.60


def test_registry_checks_current_champion_name():
    registry = ChampionRegistry()
    registry.initialize("catboost", metrics(0.60, 0.90, 0.60))

    with pytest.raises(ValueError, match="does not match"):
        registry.promote(
            validation_result(),
            metrics(0.70, 0.70, 0.50),
        )