
import pandas as pd

from football_ai.ingestion.match_repository import MatchRepository
from football_ai.match import Match


class TeamFormFeatureBuilder:
    def __init__(
        self,
        repository: MatchRepository,
        window: int = 5,
    ):
        if window <= 0:
            raise ValueError("Window must be greater than zero")

        self.repository = repository
        self.window = window

    def _calculate_form(
        self,
        team_id: str,
        history: list[Match],
        venue: str | None = None,
    ) -> dict:
        team_matches = []

        for match in history:
            if match.home_team_id == team_id:
                if venue is None or venue == "home":
                    goals_for = match.home_goals
                    goals_against = match.away_goals
                else:
                    continue

            elif match.away_team_id == team_id:
                if venue is None or venue == "away":
                    goals_for = match.away_goals
                    goals_against = match.home_goals
                else:
                    continue
            else:
                continue

            team_matches.append(
                (match, goals_for, goals_against)
            )

        team_matches = team_matches[-self.window:]

        wins = 0
        draws = 0
        losses = 0

        goals_for_total = 0
        goals_against_total = 0

        for _, goals_for, goals_against in team_matches:
            goals_for_total += goals_for
            goals_against_total += goals_against

            if goals_for > goals_against:
                wins += 1
            elif goals_for == goals_against:
                draws += 1
            else:
                losses += 1

        count = len(team_matches)

        return {
            "matches": count,
            "goals_for_avg": (
                goals_for_total / count if count else None
            ),
            "goals_against_avg": (
                goals_against_total / count if count else None
            ),
            "wins": wins,
            "draws": draws,
            "losses": losses,
        }

    def build(self, matches: list[Match] | None = None) -> pd.DataFrame:
        target_matches = (
            matches
            if matches is not None
            else self.repository.get_all_matches()
        )

        rows = []

        for target in target_matches:
            history = self.repository.get_finished_before(
                target.kickoff
            )

            home_form = self._calculate_form(
                target.home_team_id,
                history,
            )

            away_form = self._calculate_form(
                target.away_team_id,
                history,
            )

            home_venue_form = self._calculate_form(
                target.home_team_id,
                history,
                venue="home",
            )

            away_venue_form = self._calculate_form(
                target.away_team_id,
                history,
                venue="away",
            )

            row = {
                "match_id": target.match_id,
                "kickoff": target.kickoff,
                "competition": target.competition,
                "season": target.season,
                "target": target.result_1x2,
            }

            for prefix, form in (
                ("home", home_form),
                ("away", away_form),
                ("home_at_home", home_venue_form),
                ("away_away", away_venue_form),
            ):
                for name, value in form.items():
                    row[f"{prefix}_{name}_last{self.window}"] = value

            rows.append(row)

        return pd.DataFrame(rows)
