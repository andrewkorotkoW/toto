import pandas as pd
import pytest

from football_ai.training.training_result import TrainingResult


def test_training_result_counts():
    result = TrainingResult(
        models={"elo": object()},
        predictions={"elo": pd.DataFrame([{"match_id": "1"}])},
        metrics={"elo": {"accuracy": 1.0}},
        train_matches=10,
        test_matches=5,
    )

    assert result.total_models == 1
    assert result.total_predictions == 1
    assert result.model_names == ["elo"]


def test_training_result_rejects_negative_counts():
    with pytest.raises(ValueError, match="negative"):
        TrainingResult(
            models={},
            predictions={},
            metrics={},
            train_matches=-1,
            test_matches=0,
        )


def test_training_result_rejects_non_dataframe_predictions():
    with pytest.raises(TypeError, match="DataFrame"):
        TrainingResult(
            models={},
            predictions={"elo": []},
            metrics={},
            train_matches=1,
            test_matches=1,
        )


def test_training_result_supports_multiple_models():
    result = TrainingResult(
        models={"elo": object(), "poisson": object()},
        predictions={
            "elo": pd.DataFrame([{"match_id": "1"}]),
            "poisson": pd.DataFrame([{"match_id": "1"}]),
        },
        metrics={},
        train_matches=10,
        test_matches=1,
    )

    assert result.total_models == 2
    assert result.total_predictions == 2