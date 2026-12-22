import pandas as pd

from football_ai.evaluation.model_evaluator import ModelEvaluator
from football_ai.match import Match, MatchStatus
from football_ai.models.model_config import ModelConfig
from football_ai.models.model_manager import ModelManager
from football_ai.training.temporal_splitter import TemporalDatasetSplitter
from football_ai.training.training_result import TrainingResult


class ModelTrainingPipeline:
    def __init__(
        self,
        test_size=0.2,
        manager=None,
        evaluator=None,
        splitter=None,
    ):
        self.manager = manager or ModelManager()
        self.evaluator = evaluator or ModelEvaluator()
        self.splitter = splitter or TemporalDatasetSplitter(
            test_size=test_size
        )

    def run(
        self,
        matches,
        model_configs,
        competition=None,
    ):
        if not isinstance(model_configs, dict) or not model_configs:
            raise ValueError("model_configs must be a non-empty dictionary")

        for name, config in model_configs.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Model names must be non-empty strings")

            if not isinstance(config, ModelConfig):
                raise TypeError(
                    f"Config for model {name} must be a ModelConfig"
                )

        finished = [
            match
            for match in matches
            if isinstance(match, Match)
            and match.status == MatchStatus.FINISHED
            and (
                competition is None
                or match.competition == competition
            )
        ]

        if len(finished) < 2:
            raise ValueError("At least two finished matches are required")

        finished.sort(key=lambda match: (match.kickoff, match.match_id))

        match_ids = [match.match_id for match in finished]

        if len(match_ids) != len(set(match_ids)):
            raise ValueError("Match IDs must be unique")

        dataset = pd.DataFrame(
            [
                {
                    "match_id": match.match_id,
                    "kickoff": match.kickoff,
                    "target": match.result_1x2,
                }
                for match in finished
            ]
        )

        split = self.splitter.split(dataset)

        train_ids = set(split.train["match_id"])
        test_ids = set(split.test["match_id"])

        train_matches = [
            match for match in finished
            if match.match_id in train_ids
        ]

        test_matches = [
            match for match in finished
            if match.match_id in test_ids
        ]

        if not train_matches or not test_matches:
            raise ValueError("Training and test sets must not be empty")

        if max(match.kickoff for match in train_matches) > min(
            match.kickoff for match in test_matches
        ):
            raise ValueError("Temporal data leakage detected")

        predictions_by_model = {}
        metrics_by_model = {}
        models = {}

        for name, config in model_configs.items():
            self.manager.create(name, config)
            model = self.manager.get(name)

            model.fit(
                train_matches,
                competition=competition,
            )

            rows = []

            for match in test_matches:
                prediction = model.predict(
                    match.home_team_id,
                    match.away_team_id,
                )

                rows.append(
                    {
                        "match_id": match.match_id,
                        "kickoff": match.kickoff,
                        "target": match.result_1x2,
                        "p_home": prediction["p_home"],
                        "p_draw": prediction["p_draw"],
                        "p_away": prediction["p_away"],
                    }
                )

            prediction_frame = pd.DataFrame(rows)

            predictions_by_model[name] = prediction_frame
            metrics_by_model[name] = self.evaluator.evaluate(rows)
            models[name] = model

        return TrainingResult(
            models=models,
            predictions=predictions_by_model,
            metrics=metrics_by_model,
            train_matches=len(train_matches),
            test_matches=len(test_matches),
            skipped_matches=(
                len(finished)
                - len(train_matches)
                - len(test_matches)
            ),
        )