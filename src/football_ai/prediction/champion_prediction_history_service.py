from uuid import uuid4

from football_ai.prediction.prediction_history_record import (
    PredictionHistoryRecord,
)


class ChampionPredictionHistoryService:
    def __init__(self, prediction_service, history_repository):
        self.prediction_service = prediction_service
        self.history_repository = history_repository

    def predict_and_save(self, prediction_request):
        prediction = self.prediction_service.predict(prediction_request)

        record = PredictionHistoryRecord(
            prediction_id=str(uuid4()),
            match_id=prediction.match_id,
            home_team_id=prediction.home_team_id,
            away_team_id=prediction.away_team_id,
            champion_name=prediction.champion_name,
            champion_generation=prediction.champion_generation,
            probabilities=prediction.probabilities,
            predicted_result=prediction.predicted_result,
            confidence=prediction.confidence,
            created_at=prediction.created_at,
        )

        return self.history_repository.save(record)

    def record_actual_result(self, prediction_id, actual_result):
        return self.history_repository.record_actual_result(
            prediction_id=prediction_id,
            actual_result=actual_result,
        )

    def get_match_history(self, match_id):
        return self.history_repository.get_by_match_id(match_id)

    def get_all_history(self):
        return self.history_repository.get_all()