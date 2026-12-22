
import re
import unicodedata

from football_ai.team import Team


class TeamNormalizer:
    def __init__(self):
        self._teams: dict[str, Team] = {}
        self._names: dict[str, str] = {}

    @staticmethod
    def normalize_name(name: str) -> str:
        if not name or not name.strip():
            raise ValueError("Team name cannot be empty")

        name = unicodedata.normalize("NFKD", name)
        name = "".join(
            char for char in name
            if not unicodedata.combining(char)
        )

        name = name.casefold()
        name = re.sub(r"[^\w\s]", " ", name)
        name = re.sub(r"\s+", " ", name)

        return name.strip()

    def register(
        self,
        team: Team,
        aliases: list[str] | None = None,
    ) -> None:
        if team.team_id in self._teams:
            raise ValueError(
                f"Team ID already registered: {team.team_id}"
            )

        names = [team.name, *(aliases or [])]

        normalized_names = {
            self.normalize_name(name)
            for name in names
        }

        for name in normalized_names:
            if name in self._names:
                existing_id = self._names[name]
                raise ValueError(
                    f"Name '{name}' already belongs to "
                    f"team {existing_id}"
                )

        self._teams[team.team_id] = team

        for name in normalized_names:
            self._names[name] = team.team_id

    def resolve(self, name: str) -> Team | None:
        normalized_name = self.normalize_name(name)
        team_id = self._names.get(normalized_name)

        if team_id is None:
            return None

        return self._teams[team_id]
