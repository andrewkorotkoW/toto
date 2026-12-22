import pytest

from football_ai.training.training_run import TrainingRun
from football_ai.training.training_history_repository import (
    TrainingHistoryRepository,
)


def make_run(run_id="run-1"):
    return TrainingRun(
        run_id=run_id,
        model_names=["elo"],
        model_configs={"elo": {"model_type": "elo"}},
        metrics={"elo": {"accuracy": 0.75}},
        train_matches=100,
        test_matches=25,
    )


def test_repository_adds_and_reads_run(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    run = make_run()
    repository.add(run)

    loaded = repository.get_by_id("run-1")

    assert loaded is not None
    assert loaded.run_id == run.run_id
    assert loaded.model_names == ["elo"]
    assert loaded.metrics["elo"]["accuracy"] == 0.75


def test_repository_returns_empty_history(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    assert repository.get_all() == []


def test_repository_rejects_duplicate_run(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    repository.add(make_run())

    with pytest.raises(ValueError, match="already exists"):
        repository.add(make_run())


def test_repository_returns_latest_run(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    first = make_run("first")
    second = make_run("second")

    repository.add(first)
    repository.add(second)

    assert repository.latest() is not None


def test_repository_returns_none_for_unknown_id(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    assert repository.get_by_id("unknown") is None


def test_repository_deletes_run(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    repository.add(make_run())

    assert repository.delete("run-1") is True
    assert repository.get_all() == []


def test_repository_returns_false_when_deleting_unknown(tmp_path):
    repository = TrainingHistoryRepository(
        tmp_path / "history.json"
    )

    assert repository.delete("unknown") is False


def test_repository_persists_runs_between_instances(tmp_path):
    path = tmp_path / "history.json"

    first_repository = TrainingHistoryRepository(path)
    first_repository.add(make_run())

    second_repository = TrainingHistoryRepository(path)

    assert len(second_repository.get_all()) == 1


def test_repository_rejects_invalid_run():
    repository = TrainingHistoryRepository()

    with pytest.raises(TypeError, match="TrainingRun"):
        repository.add({})