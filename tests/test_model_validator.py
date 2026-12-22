import pytest

from football_ai.training.model_validator import ModelValidator
from football_ai.training.model_validation_policy import (
    ModelValidationPolicy,
)


def metrics(accuracy, log_loss, brier_score):
    return {
        "accuracy": accuracy,
        "log_loss": log_loss,
        "brier_score": brier_score,
    }


def test_validator_promotes_better_challenger():
    validator = ModelValidator()

    result = validator.validate(
        "elo",
        metrics(0.60, 0.90, 0.60),
        "poisson",
        metrics(0.70, 0.70, 0.50),
    )

    assert result.promoted is True
    assert result.selected_model == "poisson"
    assert result.status == "promoted"


def test_validator_rejects_worse_challenger():
    validator = ModelValidator()

    result = validator.validate(
        "elo",
        metrics(0.70, 0.65, 0.45),
        "poisson",
        metrics(0.60, 0.90, 0.60),
    )

    assert result.promoted is False
    assert result.selected_model == "elo"
    assert result.status == "rejected"


def test_validator_rejects_excessive_metric_regression():
    validator = ModelValidator()

    result = validator.validate(
        "elo",
        metrics(0.70, 0.65, 0.45),
        "poisson",
        metrics(0.80, 0.90, 0.40),
    )

    assert result.promoted is False
    assert any(
        "log_loss regression" in reason
        for reason in result.reasons
    )


def test_validator_accepts_small_regression_with_overall_improvement():
    policy = ModelValidationPolicy(
        max_regression=0.05,
        min_improvement=0.0,
    )
    validator = ModelValidator(policy)

    result = validator.validate(
        "elo",
        metrics(0.70, 0.70, 0.50),
        "poisson",
        metrics(0.75, 0.72, 0.45),
    )

    assert result.promoted is True


def test_validator_rejects_no_overall_improvement():
    validator = ModelValidator()

    result = validator.validate(
        "elo",
        metrics(0.70, 0.70, 0.50),
        "poisson",
        metrics(0.70, 0.70, 0.50),
    )

    assert result.promoted is False
    assert result.weighted_improvement == pytest.approx(0.0)


def test_validator_returns_metric_improvements():
    validator = ModelValidator()

    result = validator.validate(
        "elo",
        metrics(0.60, 0.90, 0.60),
        "poisson",
        metrics(0.66, 0.81, 0.54),
    )

    assert result.get_improvement("accuracy") == pytest.approx(0.10)
    assert result.get_improvement("log_loss") == pytest.approx(0.10)
    assert result.get_improvement("brier_score") == pytest.approx(0.10)


def test_validator_rejects_same_model_names():
    validator = ModelValidator()

    with pytest.raises(ValueError, match="must be different"):
        validator.validate(
            "elo",
            metrics(0.60, 0.90, 0.60),
            "elo",
            metrics(0.70, 0.70, 0.50),
        )


def test_validator_rejects_missing_metric():
    validator = ModelValidator()

    with pytest.raises(ValueError, match="Missing or invalid"):
        validator.validate(
            "elo",
            {"accuracy": 0.60},
            "poisson",
            metrics(0.70, 0.70, 0.50),
        )


def test_validator_supports_custom_metric_weights():
    policy = ModelValidationPolicy({
        "accuracy": 1.0,
    })
    validator = ModelValidator(policy)

    result = validator.validate(
        "elo",
        {"accuracy": 0.60},
        "poisson",
        {"accuracy": 0.70},
    )

    assert result.promoted is True
    assert result.get_improvement("accuracy") == pytest.approx(
        0.10 / 0.60
    )