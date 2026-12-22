from datetime import datetime, timezone

import pytest

from football_ai.training.training_run import TrainingRun


def make_run(**kwargs):
    values = {
        "model_names": ["elo"],
        "model_configs": {"elo": {"model_type": "elo"}},
        "metrics": {"elo": {"accuracy": 0.7}},
        "train_matches": 100,
        "test_matches": 25,
    }
    values.update(kwargs)
    return TrainingRun(**values)


def test_training_run_counts():
    run = make_run()

    assert run.total_matches == 125
    assert run.total_models == 1


def test_training_run_generates_id():
    first = make_run()
    second = make_run()

    assert first.run_id
    assert first.run_id != second.run_id


def test_training_run_uses_utc():
    run = make_run()

    assert run.trained_at.tzinfo is not None
    assert run.trained_at.utcoffset().total_seconds() == 0


def test_training_run_rejects_empty_models():
    with pytest.raises(ValueError, match="At least one"):
        make_run(model_names=[])


def test_training_run_rejects_duplicate_models():
    with pytest.raises(ValueError, match="unique"):
        make_run(model_names=["elo", "elo"])


def test_training_run_rejects_negative_counts():
    with pytest.raises(ValueError, match="negative"):
        make_run(train_matches=-1)


def test_training_run_rejects_naive_datetime():
    with pytest.raises(ValueError, match="timezone"):
        make_run(trained_at=datetime(2025, 1, 1))


def test_training_run_rejects_invalid_configs():
    with pytest.raises(TypeError, match="dictionary"):
        make_run(model_configs=[])


def test_training_run_rejects_invalid_metrics():
    with pytest.raises(TypeError, match="dictionary"):
        make_run(metrics=[])