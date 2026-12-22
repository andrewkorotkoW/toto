
from datetime import datetime

from football_ai.match import Match, MatchStatus
from football_ai.normalization.team_normalizer import TeamNormalizer


class MatchNormalizer:
    def __init__(self, team_normalizer: TeamNormalizer):
        self.team_normalizer = team_normalizer

    def normalize(self, data: dict) -> Match:
        required_fields = [
            "match_id",
            "competition",
            "season",
            "kickoff",
            "home_team",
            "away_team",
            "status",
        ]

        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")

        home_team = self.team_normalizer.resolve(data["home_team"])
        away_team = self.team_normalizer.resolve(data["away_team"])

        if home_team is None:
            raise ValueError(
                f"Unknown home team: {data['home_team']}"
            )

        if away_team is None:
            raise ValueError(
                f"Unknown away team: {data['away_team']}"
            )

        kickoff = data["kickoff"]

        if isinstance(kickoff, str):
            kickoff = datetime.fromisoformat(
                kickoff.replace("Z", "+00:00")
            )

        try:
            status = MatchStatus(data["status"])
        except ValueError as error:
            raise ValueError(
                f"Unknown match status: {data['status']}"
            ) from error

        return Match(
            match_id=str(data["match_id"]),
            competition=data["competition"],
            season=data["season"],
            kickoff=kickoff,
            home_team_id=home_team.team_id,
            away_team_id=away_team.team_id,
            status=status,
            home_goals=data.get("home_goals"),
            away_goals=data.get("away_goals"),
            source=data.get("source"),
        )
