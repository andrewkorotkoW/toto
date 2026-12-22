from datetime import datetime, timezone

from football_ai.ingestion.database import FootballDatabase
from football_ai.evaluation.data_quality_report import DataQualityReport


def create_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "report.duckdb"))

    db.connection.execute("""
        INSERT INTO teams VALUES
        ('team-001', 'Arsenal', 'England', 'ARS', NULL),
        ('team-002', 'Chelsea', 'England', 'CHE', NULL)
    """)

    db.connection.execute("""
        INSERT INTO matches VALUES (
            'match-001',
            'Premier League',
            '2026/27',
            ?,
            'team-001',
            'team-002',
            'finished',
            2,
            1,
            NULL
        )
    """, [datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)])

    return db


def test_report_for_valid_database(tmp_path):
    db = create_database(tmp_path)

    report = DataQualityReport(db).generate()

    assert report["total_matches"] == 1
    assert report["checked_matches"] == 1
    assert report["total_errors"] == 0
    assert report["status"] == "passed"

    db.close()


def test_report_counts_errors(tmp_path):
    db = create_database(tmp_path)

    db.connection.execute("""
        INSERT INTO matches VALUES (
            'match-002',
            'Premier League',
            '2026/27',
            TIMESTAMPTZ '2026-12-22 19:00:00+00:00',
            'unknown-team',
            'team-002',
            'finished',
            2,
            1,
            NULL
        )
    """)

    report = DataQualityReport(db).generate()

    assert report["total_matches"] == 2
    assert report["total_errors"] == 1
    assert report["status"] == "failed"
    assert report["errors_by_type"]["orphan_teams"] == 1

    db.close()