from datetime import datetime, timezone

from football_ai.training.training_history_analytics_service import (
    TrainingHistoryAnalyticsService,
)
from football_ai.training.training_run import TrainingRun


class FakeRepository:
    def __init__(self, runs):
        self.runs = runs

    def get_all(self):
        return self.runs


def make_run(run_id, accuracy):
    return TrainingRun(
        run_id=run_id,
        model_names=["elo"],
        model_configs={},
        metrics={"elo": {"accuracy": accuracy}},
        train_matches=100,
        test_matches=25,
        trained_at=datetime.now(timezone.utc),
    )


def test_service_analyzes_history():
    repository = FakeRepository([
        make_run("run-1", 0.6),
        make_run("run-2", 0.8),
    ])

    service = TrainingHistoryAnalyticsService(repository)

    result = service.analyze_history()

    assert result.total_runs == 2
    assert result.model_statistics["elo"]["accuracy"]["average"] == 0.7


def test_service_analyzes_single_model():
    repository = FakeRepository([
        make_run("run-1", 0.6),
    ])

    service = TrainingHistoryAnalyticsService(repository)

    result = service.analyze_model("elo")

    assert result["model"] == "elo"
    assert result["statistics"]["accuracy"]["latest"] == 0.6


def test_service_returns_none_for_unknown_model():
    service = TrainingHistoryAnalyticsService(
        FakeRepository([])
    )

    assert service.analyze_model("unknown") is None


def test_service_finds_best_model():
    runs = [
        TrainingRun(
            run_id="run-1",
            model_names=["elo", "poisson"],
            model_configs={},
            metrics={
                "elo": {"accuracy": 0.6},
                "poisson": {"accuracy": 0.8},
            },
            train_matches=100,
            test_matches=25,
        )
    ]

    service = TrainingHistoryAnalyticsService(
        FakeRepository(runs)
    )

    result = service.get_best_model("accuracy")

    assert result["model"] == "poisson"


def test_service_returns_metric_trend():
    runs = [
        make_run("run-1", 0.6),
        make_run("run-2", 0.8),
    ]

    service = TrainingHistoryAnalyticsService(
        FakeRepository(runs)
    )

    trend = service.get_metric_trend("elo", "accuracy")

    assert trend["direction"] == "increasing"