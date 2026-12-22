from football_ai.evaluation.data_quality import DataQualityChecker
from football_ai.ingestion.database import FootballDatabase


class DataQualityReport:
    def __init__(self, database: FootballDatabase):
        self.database = database
        self.checker = DataQualityChecker(database)

    def generate(self) -> dict:
        results = self.checker.run_all_checks()

        total_matches = self.database.connection.execute(
            "SELECT COUNT(*) FROM matches"
        ).fetchone()[0]

        total_errors = sum(
            len(issues)
            for issues in results.values()
        )

        return {
            "total_matches": total_matches,
            "checked_matches": total_matches,
            "total_errors": total_errors,
            "status": "passed" if total_errors == 0 else "failed",
            "errors_by_type": {
                error_type: len(issues)
                for error_type, issues in results.items()
            },
            "details": results,
        }