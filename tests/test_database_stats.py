from datetime import datetime, timezone

from football_ai.ingestion.database import FootballDatabase
from football_ai.evaluation.database_stats import DatabaseStats


def create_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "stats.duckdb"))

    db.connection.execute("""
        INSERT INTO teams VALUES
        ('team-001', 'Arsenal', 'England', 'ARS', NULL),
        ('team-002', 'Chelsea', 'England', 'CHE', NULL)
    """)

    return db


def insert_match(
    db,
    match_id,
    season="2026/27",
    competition="Premier League",
    status="finished",
    home_goals=2,
    away_goals=1,
):
    db.connection.execute("""
        INSERT INTO matches VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    """, [
        match_id,
        competition,
        season,
        datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
        "team-001",
        "team-002",
        status,
        home_goals,
        away_goals,
        None,
    ])


def test_database_stats_counts(tmp_path):
    db = create_database(tmp_path)

    insert_match(db, "match-001")
    insert_match(
        db,
        "match-002",
        status="scheduled",
        home_goals=None,
        away_goals=None,
    )

    stats = DatabaseStats(db).generate()

    assert stats["total_teams"] == 2
    assert stats["total_matches"] == 2
    assert stats["finished_matches"] == 1
    assert stats["scheduled_matches"] == 1

    db.close()


def test_database_stats_by_season(tmp_path):
    db = create_database(tmp_path)

    insert_match(db, "match-001", season="2025/26")
    insert_match(db, "match-002", season="2025/26")
    insert_match(db, "match-003", season="2026/27")

    stats = DatabaseStats(db).generate()

    assert stats["matches_by_season"] == {
        "2025/26": 2,
        "2026/27": 1,
    }

    db.close()


def test_database_stats_by_competition(tmp_path):
    db = create_database(tmp_path)

    insert_match(db, "match-001", competition="Premier League")
    insert_match(db, "match-002", competition="La Liga")
    insert_match(db, "match-003", competition="La Liga")

    stats = DatabaseStats(db).generate()

    assert stats["matches_by_competition"] == {
        "La Liga": 2,
        "Premier League": 1,
    }

    db.close()


def test_empty_database_stats(tmp_path):
    db = create_database(tmp_path)

    stats = DatabaseStats(db).generate()

    assert stats["total_teams"] == 2
    assert stats["total_matches"] == 0
    assert stats["finished_matches"] == 0
    assert stats["scheduled_matches"] == 0
    assert stats["matches_by_season"] == {}
    assert stats["matches_by_competition"] == {}

    db.close()