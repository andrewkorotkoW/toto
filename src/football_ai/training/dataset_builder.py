import pandas as pd

from football_ai.ingestion.match_repository import MatchRepository


class TrainingDatasetBuilder:
    COLUMNS = [
        "match_id",
        "kickoff",
        "competition",
        "season",
        "home_team_id",
        "away_team_id",
        "home_goals",
        "away_goals",
        "target",
    ]

    def __init__(self, repository: MatchRepository):
        self.repository = repository

    def build(
        self,
        competition: str | None = None,
        season: str | None = None,
    ) -> pd.DataFrame:

        matches = self.repository.get_finished_matches(
            competition=competition,
            season=season,
        )

        rows = []

        for match in matches:
            if match.result_1x2 is None:
                continue

            rows.append({
                "match_id": match.match_id,
                "kickoff": match.kickoff,
                "competition": match.competition,
                "season": match.season,
                "home_team_id": match.home_team_id,
                "away_team_id": match.away_team_id,
                "home_goals": match.home_goals,
                "away_goals": match.away_goals,
                "target": match.result_1x2,
            })

        dataset = pd.DataFrame(rows, columns=self.COLUMNS)

        if not dataset.empty:
            dataset = dataset.sort_values(
                ["kickoff", "match_id"]
            ).reset_index(drop=True)

        return dataset