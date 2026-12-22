from football_ai.evaluation.database_stats import DatabaseStats
from football_ai.evaluation.data_quality_report import DataQualityReport
from football_ai.ingestion.database import FootballDatabase


class DatabaseAnalyzer:
    def __init__(self, database: FootballDatabase):
        self.database = database
        self.stats = DatabaseStats(database)
        self.quality_report = DataQualityReport(database)

    def generate(self) -> dict:
        return {
            "statistics": self.stats.generate(),
            "quality": self.quality_report.generate(),
        }