from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class MatchStatus(str, Enum):
    SCHEDULED = "scheduled"
    FINISHED = "finished"
    POSTPONED = "postponed"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


@dataclass
class Match:
    match_id: str
    competition: str
    season: str
    kickoff: datetime
    home_team_id: str
    away_team_id: str
    status: MatchStatus

    home_goals: int | None = None
    away_goals: int | None = None
    source: str | None = None

    def __post_init__(self):
        if not self.match_id:
            raise ValueError("Match ID is required")

        if not self.home_team_id or not self.away_team_id:
            raise ValueError("Both team IDs are required")

        if self.home_team_id == self.away_team_id:
            raise ValueError("Teams must be different")

        if self.kickoff.tzinfo is None:
            raise ValueError("Kickoff must include timezone")

        if self.status == MatchStatus.FINISHED:
            if self.home_goals is None or self.away_goals is None:
                raise ValueError("Finished match must have a score")

        for goals in (self.home_goals, self.away_goals):
            if goals is not None and goals < 0:
                raise ValueError("Goals cannot be negative")

    @property
    def result_1x2(self) -> str | None:
        if self.status != MatchStatus.FINISHED:
            return None

        if self.home_goals > self.away_goals:
            return "1"

        if self.home_goals < self.away_goals:
            return "2"

        return "X"