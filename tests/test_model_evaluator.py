
import math

import pytest

from football_ai.evaluation.model_evaluator import ModelEvaluator


@pytest.fixture
def evaluator():
    return ModelEvaluator()


@pytest.fixture
def predictions():
    return [
        {
            "target": "1",
            "p_home": 0.7,
            "p_draw": 0.2,
            "p_away": 0.1,
        },
        {
            "target": "X",
            "p_home": 0.2,
            "p_draw": 0.6,
            "p_away": 0.2,
        },
        {
            "target": "2",
            "p_home": 0.1,
            "p_draw": 0.2,
            "p_away": 0.7,
        },
    ]


def test_evaluate_returns_all_metrics(evaluator, predictions):
    result = evaluator.evaluate(predictions)

    assert result["matches"] == 3
    assert result["accuracy"] == 1.0
    assert result["correct_predictions"] == 3
    assert result["incorrect_predictions"] == 0
    assert result["log_loss"] > 0
    assert result["brier_score"] > 0


def test_accuracy_calculation(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 0.7,
            "p_draw": 0.2,
            "p_away": 0.1,
        },
        {
            "target": "2",
            "p_home": 0.6,
            "p_draw": 0.2,
            "p_away": 0.2,
        },
    ]

    result = evaluator.evaluate(predictions)

    assert result["accuracy"] == 0.5
    assert result["correct_predictions"] == 1
    assert result["incorrect_predictions"] == 1


def test_log_loss_calculation(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 0.8,
            "p_draw": 0.1,
            "p_away": 0.1,
        }
    ]

    result = evaluator.evaluate(predictions)

    assert result["log_loss"] == pytest.approx(
        -math.log(0.8)
    )


def test_brier_score_calculation(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 0.8,
            "p_draw": 0.1,
            "p_away": 0.1,
        }
    ]

    result = evaluator.evaluate(predictions)

    expected = (
        (0.8 - 1) ** 2
        + (0.1 - 0) ** 2
        + (0.1 - 0) ** 2
    )

    assert result["brier_score"] == pytest.approx(
        expected
    )


def test_empty_predictions_are_rejected(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate([])


def test_invalid_target_is_rejected(evaluator):
    predictions = [
        {
            "target": "INVALID",
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.2,
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(predictions)


def test_probabilities_must_sum_to_one(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 0.5,
            "p_draw": 0.3,
            "p_away": 0.1,
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(predictions)


def test_negative_probability_is_rejected(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 1.1,
            "p_draw": -0.1,
            "p_away": 0.0,
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(predictions)


def test_missing_probability_is_rejected(evaluator):
    predictions = [
        {
            "target": "1",
            "p_home": 0.8,
            "p_draw": 0.2,
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(predictions)


def test_compare_multiple_models(evaluator, predictions):
    results = evaluator.compare({
        "elo": predictions,
        "poisson": predictions,
    })

    assert set(results) == {"elo", "poisson"}
    assert results["elo"]["accuracy"] == 1.0
    assert results["poisson"]["accuracy"] == 1.0
