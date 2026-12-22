from dataclasses import dataclass

import pandas as pd

from football_ai.evaluation.calibration_report import CalibrationReport
from football_ai.evaluation.model_evaluator import ModelEvaluator
from football_ai.evaluation.probability_calibrator import ProbabilityCalibrator


@dataclass
class CalibrationPipeline:
    test_fraction: float = 0.3
    method: str = "platt"

    def __post_init__(self):
        if not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1")

        if self.method not in {"platt", "isotonic"}:
            raise ValueError("method must be 'platt' or 'isotonic'")

        self.evaluator = ModelEvaluator()
        self.calibration_report = CalibrationReport()

    def _validate_predictions(self, predictions: pd.DataFrame) -> None:
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError("predictions must be a pandas DataFrame")

        required = {
            "match_id",
            "kickoff",
            "target",
            "p_home",
            "p_draw",
            "p_away",
        }

        missing = required - set(predictions.columns)
        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if predictions.empty:
            raise ValueError("predictions cannot be empty")

        if predictions["match_id"].duplicated().any():
            raise ValueError("Duplicate match IDs are not allowed")

        if predictions["kickoff"].isna().any():
            raise ValueError("Kickoff cannot contain missing values")

        kickoff = pd.to_datetime(predictions["kickoff"], errors="coerce")

        if kickoff.isna().any():
            raise ValueError("Invalid kickoff values")

        if kickoff.dt.tz is None:
            raise ValueError("Kickoff must contain timezone information")

    def _split(
        self,
        predictions: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ordered = predictions.copy()
        ordered["_kickoff_utc"] = pd.to_datetime(
            ordered["kickoff"],
            utc=True,
        )

        ordered = ordered.sort_values(
            ["_kickoff_utc", "match_id"]
        ).reset_index(drop=True)

        unique_kickoffs = ordered["_kickoff_utc"].drop_duplicates().tolist()

        if len(unique_kickoffs) < 2:
            raise ValueError(
                "At least two different kickoff times are required"
            )

        split_index = int(
            len(unique_kickoffs) * (1 - self.test_fraction)
        )
        split_index = max(1, min(split_index, len(unique_kickoffs) - 1))

        calibration_kickoffs = set(unique_kickoffs[:split_index])

        calibration_data = ordered[
            ordered["_kickoff_utc"].isin(calibration_kickoffs)
        ].copy()

        test_data = ordered[
            ~ordered["_kickoff_utc"].isin(calibration_kickoffs)
        ].copy()

        calibration_data = calibration_data.drop(
            columns=["_kickoff_utc"]
        )
        test_data = test_data.drop(columns=["_kickoff_utc"])

        return calibration_data, test_data

    def run(self, predictions: pd.DataFrame) -> dict:
        self._validate_predictions(predictions)

        calibration_data, test_data = self._split(predictions)

        calibrator = ProbabilityCalibrator(method=self.method)
        calibrator.fit(calibration_data)

        calibrated_test = calibrator.transform(test_data)

        raw_metrics = self.evaluator.evaluate(
            test_data.to_dict(orient="records")
        )

        calibrated_metrics = self.evaluator.evaluate(
            calibrated_test.to_dict(orient="records")
        )

        calibration_report = self.calibration_report.generate(
            {
                "raw": {"predictions": test_data},
                "calibrated": {"predictions": calibrated_test},
            }
        )

        return {
            "method": self.method,
            "calibration_matches": len(calibration_data),
            "test_matches": len(test_data),
            "calibration_predictions": calibration_data,
            "raw_predictions": test_data,
            "calibrated_predictions": calibrated_test,
            "raw_metrics": raw_metrics,
            "calibrated_metrics": calibrated_metrics,
            "calibration_report": calibration_report,
        }