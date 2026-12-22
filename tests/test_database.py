
from datetime import datetime, timezone

from football_ai.team import Team
from football_ai.match import Match, MatchStatus
from football_ai.ingestion.database import FootballDatabase


def create_match():
    return Match(
        match_id="match-001",
        competition="Premier League",
        season="2026/27",
        kickoff=datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc),
        home_team_id="team-001",
        away_team_id="team-002",
        status=MatchStatus.FINISHED,
        home_goals=2,
        away_goals=1,
    )


def test_database_initialization(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    tables = db.connection.execute(
        "SHOW TABLES"
    ).fetchall()

    table_names = [table[0] for table in tables]

    assert "teams" in table_names
    assert "matches" in table_names

    db.close()


def test_save_team(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    team = Team(
        team_id="team-001",
        name="Arsenal",
        country="England",
    )

    db.save_team(team)

    result = db.connection.execute(
        "SELECT team_id, name, country FROM teams"
    ).fetchone()

    assert result == ("team-001", "Arsenal", "England")

    db.close()


def test_save_match(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    db.save_match(create_match())

    result = db.connection.execute(
        "SELECT match_id, home_team_id, away_team_id, "
        "status, home_goals, away_goals FROM matches"
    ).fetchone()

    assert result == (
        "match-001",
        "team-001",
        "team-002",
        "finished",
        2,
        1,
    )

    db.close()


def test_database_persistence(tmp_path):
    database_path = str(tmp_path / "test.duckdb")

    db = FootballDatabase(database_path)

    db.save_team(
        Team(team_id="team-001", name="Arsenal")
    )

    db.close()

    db = FootballDatabase(database_path)

    result = db.connection.execute(
        "SELECT name FROM teams WHERE team_id = 'team-001'"
    ).fetchone()

    assert result == ("Arsenal",)

    db.close()


def test_duplicate_team_does_not_overwrite(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    db.save_team(
        Team(team_id="team-001", name="Arsenal")
    )

    db.save_team(
        Team(team_id="team-001", name="Different Arsenal")
    )

    result = db.connection.execute(
        "SELECT name FROM teams WHERE team_id = 'team-001'"
    ).fetchone()

    assert result == ("Arsenal",)

    db.close()


def test_duplicate_match_does_not_overwrite(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    db.save_match(create_match())

    changed_match = Match(
        match_id="match-001",
        competition="Premier League",
        season="2026/27",
        kickoff=datetime(
            2026, 12, 22, 18, 0, tzinfo=timezone.utc
        ),
        home_team_id="team-001",
        away_team_id="team-002",
        status=MatchStatus.FINISHED,
        home_goals=0,
        away_goals=3,
    )

    db.save_match(changed_match)

    result = db.connection.execute(
        "SELECT home_goals, away_goals FROM matches "
        "WHERE match_id = 'match-001'"
    ).fetchone()

    assert result == (2, 1)

    db.close()

    def test_save_multiple_matches(tmp_path):
        db = FootballDatabase(str(tmp_path / "test.duckdb"))

        match_1 = create_match()

        match_2 = Match(
            match_id="match-002",
            competition="La Liga",
            season="2026/27",
            kickoff=datetime(
                2026, 12, 23, 18, 0, tzinfo=timezone.utc
            ),
            home_team_id="team-003",
            away_team_id="team-004",
            status=MatchStatus.FINISHED,
            home_goals=3,
            away_goals=2,
        )

        db.save_matches([match_1, match_2])

        count = db.connection.execute(
            "SELECT COUNT(*) FROM matches"
        ).fetchone()[0]

        assert count == 2

        db.close()


def test_save_multiple_matches(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    match_1 = create_match()

    match_2 = Match(
        match_id="match-002",
        competition="La Liga",
        season="2026/27",
        kickoff=datetime(
            2026, 12, 23, 18, 0, tzinfo=timezone.utc
        ),
        home_team_id="team-003",
        away_team_id="team-004",
        status=MatchStatus.FINISHED,
        home_goals=3,
        away_goals=2,
    )

    db.save_matches([match_1, match_2])

    count = db.connection.execute(
        "SELECT COUNT(*) FROM matches"
    ).fetchone()[0]

    assert count == 2

    db.close()

def test_save_empty_matches(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    db.save_matches([])

    count = db.connection.execute(
        "SELECT COUNT(*) FROM matches"
    ).fetchone()[0]

    assert count == 0

    db.close()

def test_save_matches_does_not_overwrite(tmp_path):
    db = FootballDatabase(str(tmp_path / "test.duckdb"))

    original = create_match()
    db.save_match(original)

    changed = Match(
        match_id="match-001",
        competition="Premier League",
        season="2026/27",
        kickoff=datetime(
            2026, 12, 22, 18, 0, tzinfo=timezone.utc
        ),
        home_team_id="team-001",
        away_team_id="team-002",
        status=MatchStatus.FINISHED,
        home_goals=0,
        away_goals=3,
    )

    db.save_matches([changed])

    result = db.connection.execute(
        "SELECT home_goals, away_goals FROM matches "
        "WHERE match_id = 'match-001'"
    ).fetchone()

    assert result == (2, 1)

    db.close()
