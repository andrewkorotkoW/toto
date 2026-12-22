from collections import defaultdict
from math import log

from football_ai.prediction.champion_prediction_metrics import (
    ChampionPredictionMetrics,
)
from football_ai.prediction.champion_prediction_report import (
    ChampionPredictionReport,
)


class ChampionPredictionAnalyzer:
    def analyze(self, records):
        records = list(records)

        groups = defaultdict(list)
        evaluated = []

        for record in records:
            if record.is_evaluated:
                key = (
                    record.champion_name,
                    record.champion_generation,
                )
                groups[key].append(record)
                evaluated.append(record)

        champion_metrics = tuple(
            self._calculate_metrics(name, generation, group)
            for (name, generation), group in sorted(groups.items())
        )

        correct = sum(
            record.predicted_result == record.actual_result
            for record in evaluated
        )

        overall_accuracy = (
            correct / len(evaluated)
            if evaluated
            else None
        )

        return ChampionPredictionReport(
            total_predictions=len(records),
            evaluated_predictions=len(evaluated),
            pending_predictions=len(records) - len(evaluated),
            overall_accuracy=overall_accuracy,
            champion_metrics=champion_metrics,
        )

    @staticmethod
    def _calculate_metrics(champion_name, generation, records):
        total = len(records)

        correct = sum(
            record.predicted_result == record.actual_result
            for record in records
        )

        log_loss = 0.0
        brier_score = 0.0

        for record in records:
            actual = record.actual_result

            actual_probability = record.probabilities[actual]
            log_loss -= log(max(actual_probability, 1e-15))

            for outcome in ("1", "X", "2"):
                expected = 1.0 if outcome == actual else 0.0
                difference = record.probabilities[outcome] - expected
                brier_score += difference ** 2

        return ChampionPredictionMetrics(
            champion_name=champion_name,
            champion_generation=generation,
            total_predictions=total,
            correct_predictions=correct,
            incorrect_predictions=total - correct,
            accuracy=correct / total,
            log_loss=log_loss / total,
            brier_score=brier_score / total,
        )