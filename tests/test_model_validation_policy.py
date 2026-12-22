import pytest

from football_ai.training.model_validation_policy import (
    ModelValidationPolicy,
)


def test_policy_normalizes_weights():
    policy = ModelValidationPolicy({
        "accuracy": 2,
        "log_loss": 3,
    })

    assert sum(policy.metric_weights.values()) == pytest.approx(1.0)


def test_policy_uses_default_weights():
    policy = ModelValidationPolicy()

    assert policy.metric_weights["accuracy"] == pytest.approx(0.30)
    assert policy.metric_weights["log_loss"] == pytest.approx(0.35)
    assert policy.metric_weights["brier_score"] == pytest.approx(0.35)


def test_policy_rejects_empty_weights():
    with pytest.raises(ValueError, match="cannot be empty"):
        ModelValidationPolicy(metric_weights={})


def test_policy_rejects_negative_weight():
    with pytest.raises(ValueError, match="non-negative"):
        ModelValidationPolicy({
            "accuracy": -1,
        })


def test_policy_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unsupported"):
        ModelValidationPolicy({
            "unknown": 1,
        })


def test_policy_rejects_negative_regression():
    with pytest.raises(ValueError, match="cannot be negative"):
        ModelValidationPolicy(max_regression=-0.1)


def test_policy_rejects_negative_minimum_improvement():
    with pytest.raises(ValueError, match="cannot be negative"):
        ModelValidationPolicy(min_improvement=-0.1)