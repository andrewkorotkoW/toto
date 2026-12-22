
from datetime import datetime, timezone

from football_ai.ingestion.database import FootballDatabase
from football_ai.evaluation.data_quality import DataQualityChecker


def create_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "quality.duckdb"))

    db.connection.execute("""
        INSERT INTO teams VALUES
        ('team-001', 'Arsenal', 'England', 'ARS', NULL),
        ('team-002', 'Chelsea', 'England', 'CHE', NULL)
    """)

    return db


def insert_match(
    db,
    match_id="match-001",
    home_team="team-001",
    away_team="team-002",
    status="finished",
    home_goals=2,
    away_goals=1,
    competition="Premier League",
    season="2026/27",
):
    db.connection.execute("""
        INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        match_id,
        competition,
        season,
        datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
        home_team,
        away_team,
        status,
        home_goals,
        away_goals,
        None,
    ])


def test_valid_database_has_no_quality_issues(tmp_path):
    db = create_database(tmp_path)
    insert_match(db)

    checker = DataQualityChecker(db)
    results = checker.run_all_checks()

    assert all(len(issues) == 0 for issues in results.values())

    db.close()


def test_detect_orphan_teams(tmp_path):
    db = create_database(tmp_path)
    insert_match(db, home_team="unknown-team")

    checker = DataQualityChecker(db)

    assert len(checker.check_orphan_teams()) == 1

    db.close()


def test_detect_finished_without_score(tmp_path):
    db = create_database(tmp_path)
    insert_match(db, home_goals=None, away_goals=None)

    checker = DataQualityChecker(db)

    assert len(checker.check_finished_without_score()) == 1

    db.close()


def test_detect_negative_goals(tmp_path):
    db = create_database(tmp_path)
    insert_match(db, home_goals=-1)

    checker = DataQualityChecker(db)

    assert len(checker.check_negative_goals()) == 1

    db.close()


def test_detect_same_team(tmp_path):
    db = create_database(tmp_path)
    insert_match(db, home_team="team-001", away_team="team-001")

    checker = DataQualityChecker(db)

    assert len(checker.check_same_team()) == 1

    db.close()


def test_detect_empty_competition_and_season(tmp_path):
    db = create_database(tmp_path)
    insert_match(db, competition="", season="")

    checker = DataQualityChecker(db)

    assert len(checker.check_empty_competition_or_season()) == 1

    db.close()
