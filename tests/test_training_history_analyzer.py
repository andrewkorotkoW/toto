from datetime import datetime, timedelta, timezone

import pytest

from football_ai.training.training_run import TrainingRun
from football_ai.training.training_history_analyzer import (
    TrainingHistoryAnalyzer,
)


def make_run(index, metrics):
    return TrainingRun(
        run_id=f"run-{index}",
        model_names=list(metrics.keys()),
        model_configs={},
        metrics=metrics,
        train_matches=100,
        test_matches=25,
        trained_at=datetime(
            2025, 1, 1, tzinfo=timezone.utc
        ) + timedelta(days=index),
    )


def test_analyzer_counts_runs():
    runs = [
        make_run(1, {"elo": {"accuracy": 0.6}}),
        make_run(2, {"elo": {"accuracy": 0.7}}),
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert result.total_runs == 2
    assert result.total_models == 1


def test_analyzer_calculates_average():
    runs = [
        make_run(1, {"elo": {"accuracy": 0.6}}),
        make_run(2, {"elo": {"accuracy": 0.8}}),
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert result.model_statistics["elo"]["accuracy"]["average"] == pytest.approx(
        0.7
    )


def test_analyzer_finds_best_model():
    runs = [
        make_run(
            1,
            {
                "elo": {"accuracy": 0.6},
                "poisson": {"accuracy": 0.7},
            },
        )
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert result.best_models["accuracy"]["model"] == "poisson"


def test_analyzer_uses_lower_direction_for_log_loss():
    runs = [
        make_run(
            1,
            {
                "elo": {"log_loss": 0.8},
                "poisson": {"log_loss": 0.6},
            },
        )
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert result.best_models["log_loss"]["model"] == "poisson"


def test_analyzer_detects_improvement():
    runs = [
        make_run(1, {"elo": {"accuracy": 0.6}}),
        make_run(2, {"elo": {"accuracy": 0.7}}),
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    trend = result.get_metric_trend("elo", "accuracy")

    assert trend["direction"] == "increasing"
    assert trend["change"] == pytest.approx(0.1)


def test_analyzer_detects_stable_metric():
    runs = [
        make_run(1, {"elo": {"accuracy": 0.7}}),
        make_run(2, {"elo": {"accuracy": 0.7}}),
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert (
        result.get_metric_trend("elo", "accuracy")["direction"]
        == "stable"
    )


def test_analyzer_handles_empty_history():
    result = TrainingHistoryAnalyzer().analyze([])

    assert result.total_runs == 0
    assert result.total_models == 0
    assert result.best_models == {}


def test_analyzer_rejects_invalid_run():
    with pytest.raises(TypeError, match="TrainingRun"):
        TrainingHistoryAnalyzer().analyze([{}])


def test_analyzer_ignores_non_numeric_metrics():
    runs = [
        make_run(
            1,
            {
                "elo": {
                    "accuracy": 0.7,
                    "description": "test",
                }
            },
        )
    ]

    result = TrainingHistoryAnalyzer().analyze(runs)

    assert "accuracy" in result.model_statistics["elo"]
    assert "description" not in result.model_statistics["elo"]


def test_analyzer_rejects_invalid_metric_direction():
    with pytest.raises(ValueError, match="direction"):
        TrainingHistoryAnalyzer(
            metric_directions={"accuracy": "sideways"}
        )