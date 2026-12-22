from dataclasses import dataclass


@dataclass(frozen=True)
class PredictionRequest:
    match_id: str
    home_team_id: str
    away_team_id: str

    def __post_init__(self):
        if not isinstance(self.match_id, str) or not self.match_id.strip():
            raise ValueError("Match ID is required")

        if not isinstance(self.home_team_id, str) or not self.home_team_id.strip():
            raise ValueError("Home team ID is required")

        if not isinstance(self.away_team_id, str) or not self.away_team_id.strip():
            raise ValueError("Away team ID is required")

        if self.home_team_id == self.away_team_id:
            raise ValueError("Teams must be different")