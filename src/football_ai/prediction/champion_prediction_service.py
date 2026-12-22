from football_ai.prediction.prediction_request import PredictionRequest
from football_ai.prediction.prediction_result import PredictionResult


class ChampionPredictionService:
    def __init__(self, champion_registry, model_manager):
        self.champion_registry = champion_registry
        self.model_manager = model_manager

    def predict(self, request: PredictionRequest) -> PredictionResult:
        if not isinstance(request, PredictionRequest):
            raise TypeError("Request must be a PredictionRequest")

        champion = self.champion_registry.get_champion()

        if champion is None:
            raise RuntimeError("Champion model has not been initialized")

        model = self.model_manager.get(champion.model_name)

        if model is None:
            raise RuntimeError(
                f"Champion model '{champion.model_name}' is not registered"
            )

        raw_prediction = model.predict(
            request.home_team_id,
            request.away_team_id,
        )

        probabilities = self._extract_probabilities(raw_prediction)

        return PredictionResult.create(
            request=request,
            champion_name=champion.model_name,
            champion_generation=champion.generation,
            probabilities=probabilities,
        )

    def predict_many(
        self,
        requests: list[PredictionRequest],
    ) -> list[PredictionResult]:
        if not isinstance(requests, list):
            raise TypeError("Requests must be a list")

        return [self.predict(request) for request in requests]

    @staticmethod
    def _extract_probabilities(prediction: dict) -> dict[str, float]:
        if not isinstance(prediction, dict):
            raise ValueError("Model prediction must be a dictionary")

        required = {
            "1": "p_home",
            "X": "p_draw",
            "2": "p_away",
        }

        missing = [
            key for key in required.values()
            if key not in prediction
        ]

        if missing:
            raise ValueError(
                f"Model prediction is missing probabilities: {missing}"
            )

        return {
            result: prediction[key]
            for result, key in required.items()
        }