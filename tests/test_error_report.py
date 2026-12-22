
from datetime import timezone

from football_ai.ingestion.error_report import (
    ImportErrorRecord,
    ImportErrorReport,
)


def test_add_error():
    report = ImportErrorReport()

    report.add(
        record_id="match-001",
        error_type="unknown_team",
        message="Team Arsenal not found",
        source="football-data",
        raw_data={"home_team": "Arsenal"},
    )

    assert report.total_errors == 1
    assert report.errors[0].record_id == "match-001"
    assert report.errors[0].error_type == "unknown_team"


def test_get_errors_by_type():
    report = ImportErrorReport()

    report.add("1", "unknown_team", "Team not found")
    report.add("2", "invalid_date", "Invalid date")
    report.add("3", "unknown_team", "Another team not found")

    assert len(report.get_by_type("unknown_team")) == 2
    assert len(report.get_by_type("invalid_date")) == 1


def test_clear_report():
    report = ImportErrorReport()

    report.add("1", "unknown_team", "Team not found")
    report.clear()

    assert report.total_errors == 0
    assert report.errors == []


def test_error_has_timezone():
    record = ImportErrorRecord(
        record_id="match-001",
        error_type="invalid_date",
        message="Invalid kickoff",
    )

    assert record.created_at.tzinfo == timezone.utc
