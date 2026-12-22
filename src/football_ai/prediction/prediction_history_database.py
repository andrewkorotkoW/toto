from pathlib import Path

import duckdb


class PredictionHistoryDatabase:
    def __init__(self, database_path: str | Path = ":memory:"):
        self.database_path = str(database_path)
        self._connection = duckdb.connect(self.database_path)
        self._closed = False
        self._create_tables()

    @property
    def connection(self):
        if self._closed:
            raise RuntimeError("Database is closed")
        return self._connection

    def _create_tables(self):
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id VARCHAR PRIMARY KEY,
                match_id VARCHAR NOT NULL,
                home_team_id VARCHAR NOT NULL,
                away_team_id VARCHAR NOT NULL,
                champion_name VARCHAR NOT NULL,
                champion_generation INTEGER NOT NULL,
                p_home DOUBLE NOT NULL,
                p_draw DOUBLE NOT NULL,
                p_away DOUBLE NOT NULL,
                predicted_result VARCHAR NOT NULL,
                confidence DOUBLE NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                actual_result VARCHAR,
                evaluated_at TIMESTAMPTZ
            )
            """
        )

    def close(self):
        if not self._closed:
            self._connection.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()