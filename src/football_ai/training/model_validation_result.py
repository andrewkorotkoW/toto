from dataclasses import dataclass


@dataclass
class ModelValidationResult:
    champion_name: str
    challenger_name: str
    promoted: bool
    improvements: dict
    weighted_improvement: float
    reasons: list[str]

    @property
    def selected_model(self):
        if self.promoted:
            return self.challenger_name

        return self.champion_name

    @property
    def status(self):
        return "promoted" if self.promoted else "rejected"

    def get_improvement(self, metric):
        return self.improvements.get(metric)