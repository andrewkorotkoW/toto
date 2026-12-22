
import pandas as pd

from football_ai.features.team_form import TeamFormFeatureBuilder
from football_ai.features.extended_team_form import (
    ExtendedTeamFormFeatureBuilder,
)
from football_ai.match import Match


class MatchFeatureBuilder:
    def __init__(
        self,
        team_form_builder: TeamFormFeatureBuilder,
        extended_form_builder: ExtendedTeamFormFeatureBuilder,
    ):
        self.team_form_builder = team_form_builder
        self.extended_form_builder = extended_form_builder

    @staticmethod
    def _validate_unique_match_ids(
        dataset: pd.DataFrame,
        name: str,
    ) -> None:
        if dataset["match_id"].duplicated().any():
            raise ValueError(
                f"{name} contains duplicate match IDs"
            )

    def build(
        self,
        matches: list[Match] | None = None,
    ) -> pd.DataFrame:
        team_form = self.team_form_builder.build(matches)
        extended_form = self.extended_form_builder.build(matches)

        if team_form.empty and extended_form.empty:
            return pd.DataFrame()

        self._validate_unique_match_ids(
            team_form,
            "Team form dataset",
        )
        self._validate_unique_match_ids(
            extended_form,
            "Extended form dataset",
        )

        team_ids = set(team_form["match_id"])
        extended_ids = set(extended_form["match_id"])

        if team_ids != extended_ids:
            raise ValueError(
                "Feature datasets contain different match IDs"
            )

        metadata_columns = [
            column
            for column in (
                "match_id",
                "kickoff",
                "competition",
                "season",
                "target",
            )
            if column in team_form.columns
        ]

        base = team_form[metadata_columns].copy()

        team_features = team_form.drop(
            columns=[
                column
                for column in metadata_columns
                if column != "match_id"
            ],
            errors="ignore",
        )

        extended_features = extended_form.drop(
            columns=[
                column
                for column in (
                    "kickoff",
                    "target",
                )
                if column in extended_form.columns
            ],
            errors="ignore",
        )

        result = base.merge(
            team_features,
            on="match_id",
            how="inner",
            validate="one_to_one",
        )

        result = result.merge(
            extended_features,
            on="match_id",
            how="inner",
            validate="one_to_one",
        )

        return result.sort_values(
            ["kickoff", "match_id"]
        ).reset_index(drop=True)
