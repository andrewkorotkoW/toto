from datetime import datetime, timezone

from football_ai.ingestion.database import FootballDatabase
from football_ai.team import Team
from football_ai.match import Match, MatchStatus
from football_ai.evaluation.database_analyzer import DatabaseAnalyzer


def create_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "analyzer.duckdb"))

    db.save_team(Team(team_id="1", name="Team A"))
    db.save_team(Team(team_id="2", name="Team B"))

    return db


def create_match(match_id="match-1"):
    return Match(
        match_id=match_id,
        competition="Premier League",
        season="2025/2026",
        kickoff=datetime(2025, 10, 1, tzinfo=timezone.utc),
        home_team_id="1",
        away_team_id="2",
        status=MatchStatus.FINISHED,
        home_goals=2,
        away_goals=1,
    )


def test_analyzer_valid_database(tmp_path):
    db = create_database(tmp_path)
    db.save_match(create_match())

    report = DatabaseAnalyzer(db).generate()

    assert report["statistics"]["total_teams"] == 2
    assert report["statistics"]["total_matches"] == 1
    assert report["quality"]["status"] == "passed"
    assert report["quality"]["total_errors"] == 0

    db.close()


def test_analyzer_detects_quality_errors(tmp_path):
    db = create_database(tmp_path)

    db.connection.execute("""
        INSERT INTO matches VALUES (
            'bad-match',
            'Premier League',
            '2025/2026',
            TIMESTAMPTZ '2025-10-01 00:00:00+00',
            'unknown-team',
            '2',
            'finished',
            2,
            1,
            NULL
        )
    """)

    report = DatabaseAnalyzer(db).generate()

    assert report["statistics"]["total_matches"] == 1
    assert report["quality"]["status"] == "failed"
    assert report["quality"]["total_errors"] == 1

    db.close()


def test_analyzer_empty_database(tmp_path):
    db = FootballDatabase(str(tmp_path / "empty.duckdb"))

    report = DatabaseAnalyzer(db).generate()

    assert report["statistics"]["total_matches"] == 0
    assert report["statistics"]["total_teams"] == 0
    assert report["statistics"]["matches_by_season"] == {}
    assert report["statistics"]["matches_by_competition"] == {}

    assert report["quality"]["status"] == "passed"
    assert report["quality"]["total_errors"] == 0

    db.close()