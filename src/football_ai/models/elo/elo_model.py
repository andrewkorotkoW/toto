
from collections import defaultdict

import pandas as pd

from football_ai.match import Match, MatchStatus


class EloModel:
    def __init__(
        self,
        initial_rating: float = 1500.0,
        k_factor: float = 20.0,
        home_advantage: float = 60.0,
        draw_probability: float = 0.26,
    ):
        if initial_rating <= 0:
            raise ValueError("Initial rating must be positive")

        if k_factor <= 0:
            raise ValueError("K-factor must be positive")

        if home_advantage < 0:
            raise ValueError("Home advantage cannot be negative")

        if not 0 <= draw_probability < 1:
            raise ValueError(
                "Draw probability must be between 0 and 1"
            )

        self.initial_rating = initial_rating
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.draw_probability = draw_probability

        self.ratings = defaultdict(
            lambda: self.initial_rating
        )


    def fit(
        self,
        matches: list[Match],
        competition: str | None = None,
    ):
        # Каждый запуск обучения начинает с чистых рейтингов.
        self.ratings = defaultdict(
            lambda: self.initial_rating
        )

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

        ordered = sorted(
            history,
            key=lambda match: (match.kickoff, match.match_id),
        )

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

            # Все матчи одного времени используют
            # рейтинги, существовавшие до этой группы.
            changes = defaultdict(float)

            for match in group:
                home_rating = self.get_rating(
                    match.home_team_id
                )
                away_rating = self.get_rating(
                    match.away_team_id
                )

                expected = self._expected_score(
                    home_rating,
                    away_rating,
                    self.home_advantage,
                )

                if match.home_goals > match.away_goals:
                    actual = 1.0
                elif match.home_goals == match.away_goals:
                    actual = 0.5
                else:
                    actual = 0.0

                change = self.k_factor * (actual - expected)

                changes[match.home_team_id] += change
                changes[match.away_team_id] -= change

            for team_id, change in changes.items():
                self.ratings[team_id] += change

        return self


    def get_rating(self, team_id: str) -> float:
        return self.ratings[team_id]

    @staticmethod
    def _expected_score(
        home_rating: float,
        away_rating: float,
        home_advantage: float,
    ) -> float:
        difference = (
            home_rating + home_advantage - away_rating
        )

        return 1.0 / (
            1.0 + 10 ** (-difference / 400.0)
        )

    def predict(
        self,
        home_team_id: str,
        away_team_id: str,
    ) -> dict:
        if not home_team_id or not away_team_id:
            raise ValueError("Both team IDs are required")

        if home_team_id == away_team_id:
            raise ValueError("Teams must be different")

        home_rating = self.get_rating(home_team_id)
        away_rating = self.get_rating(away_team_id)

        expected_home_score = self._expected_score(
            home_rating,
            away_rating,
            self.home_advantage,
        )

        expected_home_win = (
            expected_home_score * (1 - self.draw_probability)
        )

        expected_away_win = (
            (1 - expected_home_score)
            * (1 - self.draw_probability)
        )

        return {
            "home_rating": home_rating,
            "away_rating": away_rating,
            "expected_home_score": expected_home_score,
            "p_home": expected_home_win,
            "p_draw": self.draw_probability,
            "p_away": expected_away_win,
        }

    def _update_match(self, match: Match) -> None:
        if match.status != MatchStatus.FINISHED:
            return

        home_rating = self.get_rating(match.home_team_id)
        away_rating = self.get_rating(match.away_team_id)

        expected_home_score = self._expected_score(
            home_rating,
            away_rating,
            self.home_advantage,
        )

        if match.home_goals > match.away_goals:
            actual_home_score = 1.0
        elif match.home_goals == match.away_goals:
            actual_home_score = 0.5
        else:
            actual_home_score = 0.0

        rating_change = self.k_factor * (
            actual_home_score - expected_home_score
        )

        self.ratings[match.home_team_id] = (
            home_rating + rating_change
        )

        self.ratings[match.away_team_id] = (
            away_rating - rating_change
        )

    def predict_matches(
        self,
        matches: list[Match],
    ) -> pd.DataFrame:
        ordered_matches = sorted(
            matches,
            key=lambda match: (match.kickoff, match.match_id),
        )

        rows = []

        index = 0

        while index < len(ordered_matches):
            kickoff = ordered_matches[index].kickoff

            same_time_matches = []

            while (
                index < len(ordered_matches)
                and ordered_matches[index].kickoff == kickoff
            ):
                same_time_matches.append(
                    ordered_matches[index]
                )
                index += 1

            # Сначала прогнозируем все матчи с одинаковым kickoff.
            # Их результаты ещё не должны влиять друг на друга.
            for match in same_time_matches:
                prediction = self.predict(
                    match.home_team_id,
                    match.away_team_id,
                )

                rows.append({
                    "match_id": match.match_id,
                    "kickoff": match.kickoff,
                    "home_rating_before": prediction["home_rating"],
                    "away_rating_before": prediction["away_rating"],
                    "expected_home_score": prediction[
                        "expected_home_score"
                    ],
                    "p_home": prediction["p_home"],
                    "p_draw": prediction["p_draw"],
                    "p_away": prediction["p_away"],
                    "target": match.result_1x2,
                })

            # Только после всех прогнозов обновляем рейтинги.
            for match in same_time_matches:
                self._update_match(match)

        return pd.DataFrame(rows)
