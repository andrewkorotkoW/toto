from football_ai.ingestion.database import FootballDatabase


class DatabaseStats:
    def __init__(self, database: FootballDatabase):
        self.database = database

    def generate(self) -> dict:
        connection = self.database.connection

        total_teams = connection.execute(
            "SELECT COUNT(*) FROM teams"
        ).fetchone()[0]

        total_matches = connection.execute(
            "SELECT COUNT(*) FROM matches"
        ).fetchone()[0]

        finished_matches = connection.execute("""
            SELECT COUNT(*)
            FROM matches
            WHERE status = 'finished'
        """).fetchone()[0]

        scheduled_matches = connection.execute("""
            SELECT COUNT(*)
            FROM matches
            WHERE status = 'scheduled'
        """).fetchone()[0]

        matches_by_season = connection.execute("""
            SELECT season, COUNT(*)
            FROM matches
            GROUP BY season
            ORDER BY season
        """).fetchall()

        matches_by_competition = connection.execute("""
            SELECT competition, COUNT(*)
            FROM matches
            GROUP BY competition
            ORDER BY competition
        """).fetchall()

        return {
            "total_teams": total_teams,
            "total_matches": total_matches,
            "finished_matches": finished_matches,
            "scheduled_matches": scheduled_matches,
            "matches_by_season": dict(matches_by_season),
            "matches_by_competition": dict(
                matches_by_competition
            ),
        }