from datetime import datetime, timezone

from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)


class PredictionHistoryRepository:
    def __init__(self, database):
        self.database = database

    def save(self, record: PredictionHistoryRecord):
        if not isinstance(record, PredictionHistoryRecord):
            raise TypeError("Record must be a PredictionHistoryRecord")

        self.database.connection.execute(
            """
            INSERT INTO prediction_history (
                prediction_id, match_id, home_team_id, away_team_id,
                champion_name, champion_generation,
                p_home, p_draw, p_away,
                predicted_result, confidence, created_at,
                actual_result, evaluated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.prediction_id,
                record.match_id,
                record.home_team_id,
                record.away_team_id,
                record.champion_name,
                record.champion_generation,
                record.probabilities["1"],
                record.probabilities["X"],
                record.probabilities["2"],
                record.predicted_result,
                record.confidence,
                record.created_at,
                record.actual_result,
                record.evaluated_at,
            ],
        )
        return record

    def get_by_id(self, prediction_id: str):
        row = self.database.connection.execute(
            """
            SELECT * FROM prediction_history
            WHERE prediction_id = ?
            """,
            [prediction_id],
        ).fetchone()

        return self._to_record(row) if row else None

    def get_by_match_id(self, match_id: str):
        rows = self.database.connection.execute(
            """
            SELECT * FROM prediction_history
            WHERE match_id = ?
            ORDER BY created_at, prediction_id
            """,
            [match_id],
        ).fetchall()

        return [self._to_record(row) for row in rows]

    def get_all(self):
        rows = self.database.connection.execute(
            """
            SELECT * FROM prediction_history
            ORDER BY created_at, prediction_id
            """
        ).fetchall()

        return [self._to_record(row) for row in rows]

    def record_actual_result(
        self,
        prediction_id: str,
        actual_result: str,
        evaluated_at: datetime | None = None,
    ):
        if actual_result not in {"1", "X", "2"}:
            raise ValueError("Actual result must be 1, X or 2")

        record = self.get_by_id(prediction_id)

        if record is None:
            raise ValueError("Prediction was not found")

        if record.is_evaluated:
            raise ValueError("Prediction has already been evaluated")

        evaluated_at = evaluated_at or datetime.now(timezone.utc)

        if evaluated_at.tzinfo is None:
            raise ValueError("Evaluated at must include timezone")

        self.database.connection.execute(
            """
            UPDATE prediction_history
            SET actual_result = ?, evaluated_at = ?
            WHERE prediction_id = ?
            """,
            [actual_result, evaluated_at, prediction_id],
        )

        return self.get_by_id(prediction_id)

    @staticmethod
    def _to_record(row):
        return PredictionHistoryRecord(
            prediction_id=row[0],
            match_id=row[1],
            home_team_id=row[2],
            away_team_id=row[3],
            champion_name=row[4],
            champion_generation=row[5],
            probabilities={
                "1": row[6],
                "X": row[7],
                "2": row[8],
            },
            predicted_result=row[9],
            confidence=row[10],
            created_at=row[11],
            actual_result=row[12],
            evaluated_at=row[13],
        )