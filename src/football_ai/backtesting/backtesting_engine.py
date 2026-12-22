
from collections import defaultdict
from typing import Callable, Any

import pandas as pd

from football_ai.match import Match, MatchStatus
from football_ai.evaluation.model_evaluator import ModelEvaluator


class BacktestingEngine:
    def __init__(
        self,
        evaluator: ModelEvaluator | None = None,
    ):
        self.evaluator = evaluator or ModelEvaluator()

    def run(
        self,
        matches: list[Match],
        model_factory: Callable[[], Any],
        competition: str | None = None,
    ) -> dict:
        history = [
            match
            for match in matches
            if match.status == MatchStatus.FINISHED
            and (
                competition is None
                or match.competition == competition
            )
        ]

        competitions = {
            match.competition for match in history
        }

        if competition is None and len(competitions) > 1:
            raise ValueError(
                "Matches from multiple competitions must be "
                "filtered explicitly"
            )

        if len(history) < 2:
            raise ValueError(
                "At least two finished matches are required"
            )

        ordered = sorted(
            history,
            key=lambda match: (match.kickoff, match.match_id),
        )

        previous_matches = []
        predictions = []

        index = 0

        while index < len(ordered):
            kickoff = ordered[index].kickoff
            group = []

            while (
                index < len(ordered)
                and ordered[index].kickoff == kickoff
            ):
                group.append(ordered[index])
                index += 1

            # Для первой временной группы истории ещё нет.
            # Не строим прогноз на пустых данных.
            if previous_matches:
                model = model_factory()

                model.fit(
                    previous_matches,
                    competition=competition,
                )

                # Сначала прогнозируем всю группу.
                # Результаты этой группы пока не добавлены
                # в историю модели.
                for match in group:
                    prediction = model.predict(
                        match.home_team_id,
                        match.away_team_id,
                    )

                    predictions.append({
                        "match_id": match.match_id,
                        "kickoff": match.kickoff,
                        "target": match.result_1x2,
                        "p_home": prediction["p_home"],
                        "p_draw": prediction["p_draw"],
                        "p_away": prediction["p_away"],
                    })

            # Только теперь результаты группы становятся историей.
            previous_matches.extend(group)

        if not predictions:
            raise ValueError(
                "No predictions could be generated"
            )

        metrics = self.evaluator.evaluate(predictions)

        return {
            "predictions": pd.DataFrame(predictions),
            "metrics": metrics,
            "total_history_matches": len(history),
            "evaluated_matches": len(predictions),
            "skipped_initial_matches": (
                len(history) - len(predictions)
            ),
        }
