from datetime import datetime, timedelta, timezone

from football_ai.training.model_selection_service import (
    ModelSelectionService,
)
from football_ai.training.training_run import TrainingRun


class FakeRepository:
    def __init__(self, runs):
        self.runs = runs

    def get_all(self):
        return self.runs


def make_run(run_id, days, metrics):
    return TrainingRun(
        run_id=run_id,
        model_names=list(metrics.keys()),
        model_configs={},
        metrics=metrics,
        train_matches=100,
        test_matches=25,
        trained_at=datetime(
            2025, 1, 1, tzinfo=timezone.utc
        ) + timedelta(days=days),
    )


def metrics(accuracy, log_loss, brier_score):
    return {
        "accuracy": accuracy,
        "log_loss": log_loss,
        "brier_score": brier_score,
    }


def test_service_ranks_latest_run():
    runs = [
        make_run("old", 1, {
            "elo": metrics(0.6, 0.9, 0.6),
            "poisson": metrics(0.7, 0.7, 0.5),
        }),
        make_run("new", 2, {
            "elo": metrics(0.8, 0.6, 0.4),
            "poisson": metrics(0.7, 0.7, 0.5),
        }),
    ]

    service = ModelSelectionService(FakeRepository(runs))

    result = service.rank_latest_run()

    assert result.best_model["model"] == "elo"


def test_service_ranks_average_history():
    runs = [
        make_run("first", 1, {
            "elo": metrics(0.6, 0.9, 0.6),
            "poisson": metrics(0.7, 0.7, 0.5),
        }),
        make_run("second", 2, {
            "elo": metrics(0.6, 0.9, 0.6),
            "poisson": metrics(0.8, 0.6, 0.4),
        }),
    ]

    service = ModelSelectionService(FakeRepository(runs))

    result = service.rank_average_history()

    assert result.best_model["model"] == "poisson"


def test_service_returns_best_model():
    runs = [
        make_run("first", 1, {
            "elo": metrics(0.6, 0.9, 0.6),
            "poisson": metrics(0.8, 0.6, 0.4),
        })
    ]

    service = ModelSelectionService(FakeRepository(runs))

    assert service.get_best_model()["model"] == "poisson"


def test_service_returns_model_rank():
    runs = [
        make_run("first", 1, {
            "elo": metrics(0.6, 0.9, 0.6),
            "poisson": metrics(0.8, 0.6, 0.4),
        })
    ]

    service = ModelSelectionService(FakeRepository(runs))

    assert service.get_model_rank("poisson") == 1


def test_service_handles_empty_history():
    service = ModelSelectionService(FakeRepository([]))

    result = service.rank_average_history()

    assert result.total_models == 0
    assert result.best_model is None