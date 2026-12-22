from datetime import datetime

from football_ai.match import Match, MatchStatus
from football_ai.ingestion.database import FootballDatabase


class MatchRepository:
    def __init__(self, database: FootballDatabase):
        self.database = database

    @staticmethod
    def _to_match(row: tuple) -> Match:
        return Match(
            match_id=row[0],
            competition=row[1],
            season=row[2],
            kickoff=row[3],
            home_team_id=row[4],
            away_team_id=row[5],
            status=MatchStatus(row[6]),
            home_goals=row[7],
            away_goals=row[8],
            source=row[9],
        )

    def get_all_matches(self) -> list[Match]:
        rows = self.database.connection.execute("""
            SELECT *
            FROM matches
            ORDER BY kickoff, match_id
        """).fetchall()

        return [self._to_match(row) for row in rows]

    def get_finished_matches(
        self,
        competition: str | None = None,
        season: str | None = None,
    ) -> list[Match]:
        query = """
            SELECT *
            FROM matches
            WHERE status = ?
        """
        params = [MatchStatus.FINISHED.value]

        if competition is not None:
            query += " AND competition = ?"
            params.append(competition)

        if season is not None:
            query += " AND season = ?"
            params.append(season)

        query += " ORDER BY kickoff, match_id"

        rows = self.database.connection.execute(
            query, params
        ).fetchall()

        return [self._to_match(row) for row in rows]

    def get_finished_before(
        self,
        cutoff: datetime,
        competition: str | None = None,
        season: str | None = None,
    ) -> list[Match]:
        if cutoff.tzinfo is None:
            raise ValueError("Cutoff must include timezone")

        query = """
            SELECT *
            FROM matches
            WHERE status = ?
              AND kickoff < ?
        """
        params = [MatchStatus.FINISHED.value, cutoff]

        if competition is not None:
            query += " AND competition = ?"
            params.append(competition)

        if season is not None:
            query += " AND season = ?"
            params.append(season)

        query += " ORDER BY kickoff, match_id"

        rows = self.database.connection.execute(
            query, params
        ).fetchall()

        return [self._to_match(row) for row in rows]