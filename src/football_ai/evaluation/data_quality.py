
from football_ai.ingestion.database import FootballDatabase


class DataQualityChecker:
    def __init__(self, database: FootballDatabase):
        self.database = database

    def check_orphan_teams(self) -> list[tuple]:
        return self.database.connection.execute("""
            SELECT match_id, home_team_id, away_team_id
            FROM matches
            WHERE
                home_team_id NOT IN (
                    SELECT team_id FROM teams
                )
                OR
                away_team_id NOT IN (
                    SELECT team_id FROM teams
                )
        """).fetchall()

    def check_finished_without_score(self) -> list[tuple]:
        return self.database.connection.execute("""
            SELECT match_id
            FROM matches
            WHERE status = 'finished'
                AND (home_goals IS NULL OR away_goals IS NULL)
        """).fetchall()

    def check_negative_goals(self) -> list[tuple]:
        return self.database.connection.execute("""
            SELECT match_id, home_goals, away_goals
            FROM matches
            WHERE home_goals < 0 OR away_goals < 0
        """).fetchall()

    def check_same_team(self) -> list[tuple]:
        return self.database.connection.execute("""
            SELECT match_id, home_team_id, away_team_id
            FROM matches
            WHERE home_team_id = away_team_id
        """).fetchall()

    def check_empty_competition_or_season(self) -> list[tuple]:
        return self.database.connection.execute("""
            SELECT match_id
            FROM matches
            WHERE
                competition IS NULL
                OR TRIM(competition) = ''
                OR season IS NULL
                OR TRIM(season) = ''
        """).fetchall()

    def run_all_checks(self) -> dict:
        return {
            "orphan_teams": self.check_orphan_teams(),
            "finished_without_score": self.check_finished_without_score(),
            "negative_goals": self.check_negative_goals(),
            "same_team": self.check_same_team(),
            "empty_competition_or_season": (
                self.check_empty_competition_or_season()
            ),
        }
