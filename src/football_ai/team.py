from dataclasses import dataclass


@dataclass
class Team:
    team_id: str
    name: str
    country: str | None = None
    short_name: str | None = None
    source: str | None = None

    def __post_init__(self):
        if not self.team_id:
            raise ValueError("Team ID is required")

        if not self.name or not self.name.strip():
            raise ValueError("Team name is required")

        self.name = self.name.strip()

        if self.short_name is not None:
            self.short_name = self.short_name.strip()