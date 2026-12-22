
import duckdb

from football_ai.match import Match
from football_ai.team import Team


class FootballDatabase:
    def __init__(self, database_path: str = "data/football.duckdb"):
        self.connection = duckdb.connect(database_path)
        self.initialize()

    def initialize(self) -> None:
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS teams (
                team_id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                country VARCHAR,
                short_name VARCHAR,
                source VARCHAR
            )
        """)

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                match_id VARCHAR PRIMARY KEY,
                competition VARCHAR NOT NULL,
                season VARCHAR NOT NULL,
                kickoff TIMESTAMPTZ NOT NULL,
                home_team_id VARCHAR NOT NULL,
                away_team_id VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                home_goals INTEGER,
                away_goals INTEGER,
                source VARCHAR
            )
        """)


    def save_team(self, team: Team) -> None:
        self.connection.execute("""
            INSERT INTO teams
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (team_id) DO NOTHING
        """, [
            team.team_id,
            team.name,
            team.country,
            team.short_name,
            team.source,
        ])


    def save_match(self, match: Match) -> None:
        self.connection.execute("""
            INSERT INTO matches
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (match_id) DO NOTHING
        """, [
            match.match_id,
            match.competition,
            match.season,
            match.kickoff,
            match.home_team_id,
            match.away_team_id,
            match.status.value,
            match.home_goals,
            match.away_goals,
            match.source,
        ])


    def save_matches(self, matches: list[Match]) -> None:
        if not matches:
            return

        self.connection.executemany("""
            INSERT INTO matches
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (match_id) DO NOTHING
        """, [
            (
                match.match_id,
                match.competition,
                match.season,
                match.kickoff,
                match.home_team_id,
                match.away_team_id,
                match.status.value,
                match.home_goals,
                match.away_goals,
                match.source,
            )
            for match in matches
        ])


    def close(self) -> None:
        self.connection.close()
