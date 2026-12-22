
from statistics import pstdev

import pandas as pd

from football_ai.ingestion.match_repository import MatchRepository
from football_ai.match import Match


class ExtendedTeamFormFeatureBuilder:
    def __init__(
        self,
        repository: MatchRepository,
        window: int = 10,
    ):
        if window <= 0:
            raise ValueError("Window must be greater than zero")

        self.repository = repository
        self.window = window

    @staticmethod
    def _team_result(match: Match, team_id: str) -> tuple[str, int, int]:
        if match.home_team_id == team_id:
            goals_for = match.home_goals
            goals_against = match.away_goals
        else:
            goals_for = match.away_goals
            goals_against = match.home_goals

        if goals_for > goals_against:
            result = "W"
        elif goals_for == goals_against:
            result = "D"
        else:
            result = "L"

        return result, goals_for, goals_against

    def _opponent_strength(self, opponent_id: str, cutoff) -> float | None:
        history = self.repository.get_finished_before(cutoff)

        points = 0
        matches_played = 0

        for match in history:
            if opponent_id not in (
                match.home_team_id,
                match.away_team_id,
            ):
                continue

            result, _, _ = self._team_result(match, opponent_id)

            points += {"W": 3, "D": 1, "L": 0}[result]
            matches_played += 1

        if matches_played == 0:
            return None

        return points / matches_played

    def _build_team_features(
        self,
        team_id: str,
        history: list[Match],
    ) -> dict:
        team_matches = [
            match
            for match in history
            if team_id in (match.home_team_id, match.away_team_id)
        ]

        team_matches = team_matches[-self.window:]

        results = []
        goal_differences = []
        goals_for_total = 0
        goals_against_total = 0
        opponent_strengths = []

        for match in team_matches:
            result, goals_for, goals_against = self._team_result(
                match,
                team_id,
            )

            results.append(result)
            goal_differences.append(goals_for - goals_against)
            goals_for_total += goals_for
            goals_against_total += goals_against

            opponent_id = (
                match.away_team_id
                if match.home_team_id == team_id
                else match.home_team_id
            )

            strength = self._opponent_strength(
                opponent_id,
                match.kickoff,
            )

            if strength is not None:
                opponent_strengths.append(strength)

        count = len(team_matches)

        wins = results.count("W")
        draws = results.count("D")
        losses = results.count("L")

        streak_type = results[-1] if results else None
        streak_length = 0

        for result in reversed(results):
            if result != streak_type:
                break
            streak_length += 1

        return {
            "matches": count,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "points": wins * 3 + draws,
            "points_per_match": (
                (wins * 3 + draws) / count if count else None
            ),
            "goals_for_avg": (
                goals_for_total / count if count else None
            ),
            "goals_against_avg": (
                goals_against_total / count if count else None
            ),
            "goal_difference_avg": (
                sum(goal_differences) / count if count else None
            ),
            "goal_difference_std": (
                pstdev(goal_differences)
                if count > 1
                else None
            ),
            "streak_type": streak_type,
            "streak_length": streak_length,
            "opponent_strength_avg": (
                sum(opponent_strengths) / len(opponent_strengths)
                if opponent_strengths
                else None
            ),
            "opponents_with_history": len(opponent_strengths),
        }

    def build(self, matches: list[Match] | None = None) -> pd.DataFrame:
        targets = (
            matches
            if matches is not None
            else self.repository.get_all_matches()
        )

        rows = []

        for target in targets:
            history = self.repository.get_finished_before(
                target.kickoff
            )

            home = self._build_team_features(
                target.home_team_id,
                history,
            )

            away = self._build_team_features(
                target.away_team_id,
                history,
            )

            row = {
                "match_id": target.match_id,
                "kickoff": target.kickoff,
                "target": target.result_1x2,
            }

            for prefix, features in (
                ("home", home),
                ("away", away),
            ):
                for name, value in features.items():
                    row[f"{prefix}_{name}_last{self.window}"] = value

            rows.append(row)

        return pd.DataFrame(rows)
