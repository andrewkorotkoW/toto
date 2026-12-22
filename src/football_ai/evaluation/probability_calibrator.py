
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    OUTCOMES = {
        "1": "p_home",
        "X": "p_draw",
        "2": "p_away",
    }

    def __init__(self, method: str = "platt"):
        if method not in {"platt", "isotonic"}:
            raise ValueError(
                "Method must be 'platt' or 'isotonic'"
            )

        self.method = method
        self.calibrators = {}
        self.is_fitted = False

    def fit(self, predictions: pd.DataFrame):
        self._validate_predictions(predictions)

        if len(predictions) < 3:
            raise ValueError(
                "At least 3 calibration predictions are required"
            )

        targets = predictions["target"].astype(str)

        if set(targets.unique()) != set(self.OUTCOMES):
            raise ValueError(
                "Calibration data must contain all outcomes: 1, X, 2"
            )

        self.calibrators = {}

        for outcome, column in self.OUTCOMES.items():
            probabilities = predictions[column].to_numpy(
                dtype=float
            )

            actual = (
                targets == outcome
            ).astype(int).to_numpy()

            if self.method == "platt":
                calibrator = LogisticRegression(
                    solver="lbfgs",
                    max_iter=1000,
                )

                # Логистическая регрессия получает исходную
                # вероятность как единственный признак.
                calibrator.fit(
                    probabilities.reshape(-1, 1),
                    actual,
                )

            else:
                calibrator = IsotonicRegression(
                    y_min=0.0,
                    y_max=1.0,
                    out_of_bounds="clip",
                )

                calibrator.fit(
                    probabilities,
                    actual,
                )

            self.calibrators[outcome] = calibrator

        self.is_fitted = True
        return self

    def transform(
        self,
        predictions: pd.DataFrame,
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError(
                "Calibrator must be fitted before transform"
            )

        self._validate_predictions(predictions)

        result = predictions.copy()

        calibrated = []

        for outcome, column in self.OUTCOMES.items():
            probabilities = result[column].to_numpy(
                dtype=float
            )

            calibrator = self.calibrators[outcome]

            if self.method == "platt":
                values = calibrator.predict_proba(
                    probabilities.reshape(-1, 1)
                )[:, 1]
            else:
                values = calibrator.predict(probabilities)

            calibrated.append(values)

        calibrated = np.column_stack(calibrated)

        # После независимой калибровки трёх исходов
        # нормализуем вероятности, чтобы сумма была равна 1.
        row_sums = calibrated.sum(axis=1)

        zero_rows = row_sums <= 0

        if zero_rows.any():
            original = result[
                ["p_home", "p_draw", "p_away"]
            ].to_numpy(dtype=float)

            calibrated[zero_rows] = original[zero_rows]
            row_sums = calibrated.sum(axis=1)

        calibrated = calibrated / row_sums[:, None]

        result["p_home"] = calibrated[:, 0]
        result["p_draw"] = calibrated[:, 1]
        result["p_away"] = calibrated[:, 2]

        return result

    def fit_transform(
        self,
        predictions: pd.DataFrame,
    ) -> pd.DataFrame:
        return self.fit(predictions).transform(predictions)

    def _validate_predictions(
        self,
        predictions: pd.DataFrame,
    ) -> None:
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError("Predictions must be a DataFrame")

        required = {
            "target",
            "p_home",
            "p_draw",
            "p_away",
        }

        missing = required - set(predictions.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        if predictions.empty:
            raise ValueError("Predictions cannot be empty")

        if predictions["target"].isna().any():
            raise ValueError("Targets cannot be empty")

        if not predictions["target"].astype(str).isin(
            self.OUTCOMES
        ).all():
            raise ValueError("Targets must be 1, X or 2")

        probabilities = predictions[
            ["p_home", "p_draw", "p_away"]
        ].to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Probabilities must be finite numbers"
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
        ):
            raise ValueError(
                "Probabilities must sum to 1"
            )
