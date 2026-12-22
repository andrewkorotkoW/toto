import pytest

from football_ai.prediction.prediction_history_database import (
    PredictionHistoryDatabase,
)


def test_database_creates_prediction_history_table():
    database = PredictionHistoryDatabase()

    tables = database.connection.execute(
        "SHOW TABLES"
    ).fetchall()

    assert ("prediction_history",) in tables

    database.close()


def test_database_connection_is_available():
    database = PredictionHistoryDatabase()

    result = database.connection.execute(
        "SELECT 1"
    ).fetchone()

    assert result == (1,)

    database.close()


def test_closed_database_rejects_connection():
    database = PredictionHistoryDatabase()
    database.close()

    with pytest.raises(RuntimeError, match="closed"):
        _ = database.connection


def test_database_context_manager_closes_connection():
    with PredictionHistoryDatabase() as database:
        assert database.connection.execute(
            "SELECT 1"
        ).fetchone() == (1,)

    with pytest.raises(RuntimeError, match="closed"):
        _ = database.connection