import pytest

from football_ai.prediction.monitoring_config import MonitoringConfig


def test_default_config():
    config = MonitoringConfig()

    assert config.window_size == 50
    assert config.min_samples == 10


def test_custom_config():
    config = MonitoringConfig(
        window_size=100,
        min_samples=20,
        accuracy_drop_threshold=0.03,
    )

    assert config.window_size == 100
    assert config.min_samples == 20
    assert config.accuracy_drop_threshold == 0.03


def test_rejects_zero_window_size():
    with pytest.raises(ValueError, match="Window size"):
        MonitoringConfig(window_size=0)


def test_rejects_min_samples_above_window():
    with pytest.raises(ValueError, match="cannot exceed"):
        MonitoringConfig(window_size=10, min_samples=11)


def test_rejects_negative_threshold():
    with pytest.raises(ValueError, match="finite non-negative"):
        MonitoringConfig(accuracy_drop_threshold=-0.1)


def test_rejects_infinite_threshold():
    with pytest.raises(ValueError, match="finite non-negative"):
        MonitoringConfig(log_loss_increase_threshold=float("inf"))