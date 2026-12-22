from dataclasses import dataclass, field


@dataclass
class ModelRankingResult:
    rankings: list[dict]
    metric_weights: dict
    total_models: int

    @property
    def best_model(self):
        return self.rankings[0] if self.rankings else None

    def get_rank(self, model_name):
        for item in self.rankings:
            if item["model"] == model_name:
                return item["rank"]
        return None

    def get_model(self, model_name):
        for item in self.rankings:
            if item["model"] == model_name:
                return item
        return None