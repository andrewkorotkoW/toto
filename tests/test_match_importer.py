
from football_ai.team import Team
from football_ai.normalization.team_normalizer import TeamNormalizer
from football_ai.normalization.match_normalizer import MatchNormalizer
from football_ai.ingestion.error_report import ImportErrorReport
from football_ai.ingestion.match_importer import MatchImporter
from football_ai.ingestion.database import FootballDatabase


def create_importer(database=None):
    teams = TeamNormalizer()

    teams.register(
        Team(team_id="team-001", name="Arsenal")
    )

    teams.register(
        Team(team_id="team-002", name="Chelsea")
    )

    normalizer = MatchNormalizer(teams)
    error_report = ImportErrorReport()

    return MatchImporter(
        normalizer,
        error_report,
        database,
    ), error_report


def create_record(match_id, home_team="Arsenal", away_team="Chelsea"):
    return {
        "match_id": match_id,
        "competition": "Premier League",
        "season": "2026/27",
        "kickoff": "2026-12-22T18:00:00+00:00",
        "home_team": home_team,
        "away_team": away_team,
        "status": "finished",
        "home_goals": 2,
        "away_goals": 1,
    }


def test_import_valid_matches():
    importer, report = create_importer()

    records = [
        create_record("match-001"),
        create_record("match-002"),
    ]

    matches = importer.import_matches(records)

    assert len(matches) == 2
    assert report.total_errors == 0


def test_import_skips_invalid_matches():
    importer, report = create_importer()

    records = [
        create_record("match-001"),
        create_record("match-002", home_team="Unknown FC"),
    ]

    matches = importer.import_matches(records)

    assert len(matches) == 1
    assert matches[0].match_id == "match-001"
    assert report.total_errors == 1


def test_import_continues_after_error():
    importer, report = create_importer()

    records = [
        create_record("match-001", home_team="Unknown FC"),
        create_record("match-002"),
        create_record("match-003"),
    ]

    matches = importer.import_matches(records)

    assert len(matches) == 2
    assert report.total_errors == 1
    assert matches[0].match_id == "match-002"
    assert matches[1].match_id == "match-003"


def test_import_records_error_details():
    importer, report = create_importer()

    record = create_record("match-001", home_team="Unknown FC")
    record["source"] = "test-source"

    importer.import_matches([record])

    error = report.errors[0]

    assert error.record_id == "match-001"
    assert error.error_type == "ValueError"
    assert error.source == "test-source"
    assert error.raw_data["home_team"] == "Unknown FC"



def test_import_matches_saves_to_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))
    importer, report = create_importer(db)

    records = [
        create_record("match-001"),
        create_record("match-002"),
    ]

    matches = importer.import_matches(records)

    count = db.connection.execute(
        "SELECT COUNT(*) FROM matches"
    ).fetchone()[0]

    assert len(matches) == 2
    assert count == 2
    assert report.total_errors == 0

    db.close()


def test_invalid_matches_are_not_saved(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))
    importer, report = create_importer(db)

    records = [
        create_record("match-001"),
        create_record("match-002", home_team="Unknown FC"),
    ]

    matches = importer.import_matches(records)

    count = db.connection.execute(
        "SELECT COUNT(*) FROM matches"
    ).fetchone()[0]

    assert len(matches) == 1
    assert count == 1
    assert report.total_errors == 1

    db.close()

