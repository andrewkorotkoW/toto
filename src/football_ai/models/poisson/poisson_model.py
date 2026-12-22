
import math

from collections import defaultdict

from football_ai.match import Match, MatchStatus


class PoissonModel:
    def __init__(
        self,
        smoothing: float = 5.0,
        max_goals: int = 10,
    ):
        if smoothing < 0:
            raise ValueError("Smoothing cannot be negative")

        if max_goals < 1:
            raise ValueError("max_goals must be at least 1")

        self.smoothing = smoothing
        self.max_goals = max_goals

        self.is_fitted = False
        self.competition = None

        self.home_goal_average = 0.0
        self.away_goal_average = 0.0

        self.team_stats = {}

    def fit(
        self,
        matches: list[Match],
        competition: str | None = None,
    ):
        finished = [
            match
            for match in matches
            if match.status == MatchStatus.FINISHED
            and (
                competition is None
                or match.competition == competition
            )
        ]

        if not finished:
            raise ValueError(
                "At least one finished match is required"
            )

        competitions = {
            match.competition for match in finished
        }

        if competition is None and len(competitions) > 1:
            raise ValueError(
                "Matches from multiple competitions must be "
                "filtered explicitly"
            )

        self.competition = (
            competition
            if competition is not None
            else next(iter(competitions))
        )

        total_home_goals = sum(
            match.home_goals for match in finished
        )
        total_away_goals = sum(
            match.away_goals for match in finished
        )

        count = len(finished)

        self.home_goal_average = total_home_goals / count
        self.away_goal_average = total_away_goals / count

        if (
            self.home_goal_average <= 0
            or self.away_goal_average <= 0
        ):
            raise ValueError(
                "League goal averages must be positive"
            )

        stats = defaultdict(
            lambda: {
                "home_scored": 0,
                "home_conceded": 0,
                "home_matches": 0,
                "away_scored": 0,
                "away_conceded": 0,
                "away_matches": 0,
            }
        )

        for match in finished:
            home = stats[match.home_team_id]
            away = stats[match.away_team_id]

            home["home_scored"] += match.home_goals
            home["home_conceded"] += match.away_goals
            home["home_matches"] += 1

            away["away_scored"] += match.away_goals
            away["away_conceded"] += match.home_goals
            away["away_matches"] += 1

        self.team_stats = {}

        for team_id, team in stats.items():
            home_matches = team["home_matches"]
            away_matches = team["away_matches"]

            home_attack_rate = self._smoothed_average(
                team["home_scored"],
                home_matches,
                self.home_goal_average,
            )

            home_defence_rate = self._smoothed_average(
                team["home_conceded"],
                home_matches,
                self.away_goal_average,
            )

            away_attack_rate = self._smoothed_average(
                team["away_scored"],
                away_matches,
                self.away_goal_average,
            )

            away_defence_rate = self._smoothed_average(
                team["away_conceded"],
                away_matches,
                self.home_goal_average,
            )

            self.team_stats[team_id] = {
                "home_attack": (
                    home_attack_rate / self.home_goal_average
                ),
                "home_defence": (
                    home_defence_rate / self.away_goal_average
                ),
                "away_attack": (
                    away_attack_rate / self.away_goal_average
                ),
                "away_defence": (
                    away_defence_rate / self.home_goal_average
                ),
            }

        self.is_fitted = True
        return self

    def _smoothed_average(
        self,
        goals: int,
        matches: int,
        league_average: float,
    ) -> float:
        if matches == 0 and self.smoothing == 0:
            return league_average

        denominator = matches + self.smoothing

        if denominator == 0:
            return league_average

        return (
            goals + self.smoothing * league_average
        ) / denominator

    @staticmethod
    def _poisson_distribution(
        expected_goals: float,
        max_goals: int,
    ) -> list[float]:
        probabilities = []

        for goals in range(max_goals + 1):
            probability = (
                math.exp(-expected_goals)
                * expected_goals ** goals
                / math.factorial(goals)
            )
            probabilities.append(probability)

        total = sum(probabilities)

        return [
            probability / total
            for probability in probabilities
        ]

    def predict(
        self,
        home_team_id: str,
        away_team_id: str,
    ) -> dict:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")

        if not home_team_id or not away_team_id:
            raise ValueError("Both team IDs are required")

        if home_team_id == away_team_id:
            raise ValueError("Teams must be different")

        home = self.team_stats.get(home_team_id, {})
        away = self.team_stats.get(away_team_id, {})

        home_attack = home.get("home_attack", 1.0)
        away_defence = away.get("away_defence", 1.0)

        away_attack = away.get("away_attack", 1.0)
        home_defence = home.get("home_defence", 1.0)

        expected_home_goals = (
            self.home_goal_average
            * home_attack
            * away_defence
        )

        expected_away_goals = (
            self.away_goal_average
            * away_attack
            * home_defence
        )

        home_distribution = self._poisson_distribution(
            expected_home_goals,
            self.max_goals,
        )

        away_distribution = self._poisson_distribution(
            expected_away_goals,
            self.max_goals,
        )

        p_home = 0.0
        p_draw = 0.0
        p_away = 0.0

        for home_goals, home_probability in enumerate(
            home_distribution
        ):
            for away_goals, away_probability in enumerate(
                away_distribution
            ):
                probability = (
                    home_probability * away_probability
                )

                if home_goals > away_goals:
                    p_home += probability
                elif home_goals == away_goals:
                    p_draw += probability
                else:
                    p_away += probability

        return {
            "expected_home_goals": expected_home_goals,
            "expected_away_goals": expected_away_goals,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
        }
