from datetime import datetime, timezone

import pytest

from football_ai.training.champion_record import ChampionRecord
from football_ai.training.champion_history_entry import (
    ChampionHistoryEntry,
)


def test_champion_record_stores_model_information():
    record = ChampionRecord(
        model_name="elo",
        metrics={"accuracy": 0.70},
        appointed_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        generation=1,
    )

    assert record.model_name == "elo"
    assert record.get_metric("accuracy") == 0.70
    assert record.generation == 1


def test_champion_record_rejects_empty_name():
    with pytest.raises(ValueError, match="required"):
        ChampionRecord(
            model_name="",
            metrics={},
            appointed_at=datetime.now(timezone.utc),
            generation=1,
        )


def test_champion_record_rejects_naive_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        ChampionRecord(
            model_name="elo",
            metrics={},
            appointed_at=datetime(2025, 1, 1),
            generation=1,
        )


def test_champion_record_rejects_invalid_generation():
    with pytest.raises(ValueError, match="positive"):
        ChampionRecord(
            model_name="elo",
            metrics={},
            appointed_at=datetime.now(timezone.utc),
            generation=0,
        )


def test_history_entry_stores_promotion():
    entry = ChampionHistoryEntry(
        previous_model="elo",
        new_model="poisson",
        previous_metrics={"accuracy": 0.60},
        new_metrics={"accuracy": 0.70},
        weighted_improvement=0.1,
        promoted_at=datetime.now(timezone.utc),
        generation=2,
    )

    assert entry.previous_model == "elo"
    assert entry.new_model == "poisson"
    assert entry.generation == 2


def test_history_entry_rejects_same_models():
    with pytest.raises(ValueError, match="different"):
        ChampionHistoryEntry(
            previous_model="elo",
            new_model="elo",
            previous_metrics={},
            new_metrics={},
            weighted_improvement=0.1,
            promoted_at=datetime.now(timezone.utc),
            generation=2,
        )


def test_history_entry_rejects_invalid_generation():
    with pytest.raises(ValueError, match="at least 2"):
        ChampionHistoryEntry(
            previous_model="elo",
            new_model="poisson",
            previous_metrics={},
            new_metrics={},
            weighted_improvement=0.1,
            promoted_at=datetime.now(timezone.utc),
            generation=1,
        )