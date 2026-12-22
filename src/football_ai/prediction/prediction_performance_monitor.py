from football_ai.prediction.monitoring_config import MonitoringConfig
from football_ai.prediction.performance_alert import PerformanceAlert
from football_ai.prediction.performance_comparison import PerformanceComparison
from football_ai.prediction.performance_metrics import PerformanceMetrics
from football_ai.prediction.performance_monitoring_report import (
    PerformanceMonitoringReport,
)
from football_ai.prediction.performance_window import PerformanceWindow


class PredictionPerformanceMonitor:
    def __init__(self, config=None):
        self.config = config or MonitoringConfig()

    def monitor(self, records, champion_name, champion_generation):
        if not isinstance(champion_name, str) or not champion_name.strip():
            raise ValueError("Champion name is required")

        if (
            not isinstance(champion_generation, int)
            or isinstance(champion_generation, bool)
            or champion_generation < 1
        ):
            raise ValueError("Champion generation must be positive")

        records = list(records)

        selected = [
            record
            for record in records
            if (
                record.champion_name == champion_name
                and record.champion_generation == champion_generation
            )
        ]

        evaluated = sorted(
            [record for record in selected if record.is_evaluated],
            key=lambda record: (record.created_at, record.prediction_id),
        )

        pending_count = len(selected) - len(evaluated)
        window_size = self.config.window_size
        min_samples = self.config.min_samples

        if len(evaluated) < 2 * min_samples:
            return self._insufficient_report(
                champion_name,
                champion_generation,
                len(selected),
                len(evaluated),
                pending_count,
            )

        current_records = evaluated[-window_size:]
        baseline_records = evaluated[-2 * window_size:-window_size]

        if (
            len(current_records) < min_samples
            or len(baseline_records) < min_samples
        ):
            return self._insufficient_report(
                champion_name,
                champion_generation,
                len(selected),
                len(evaluated),
                pending_count,
            )

        current = self._create_window("current", current_records)
        baseline = self._create_window("baseline", baseline_records)

        comparison = PerformanceComparison.compare(baseline, current)
        alerts = self._create_alerts(comparison)

        return PerformanceMonitoringReport(
            champion_name=champion_name,
            champion_generation=champion_generation,
            total_predictions=len(selected),
            evaluated_predictions=len(evaluated),
            pending_predictions=pending_count,
            current_window=current,
            baseline_window=baseline,
            comparison=comparison,
            alerts=tuple(alerts),
            status="warning" if alerts else "healthy",
        )

    @staticmethod
    def _create_window(name, records):
        metrics = PerformanceMetrics.calculate(records)

        return PerformanceWindow(
            window_name=name,
            start_at=records[0].created_at,
            end_at=records[-1].created_at,
            metrics=metrics,
        )

    def _create_alerts(self, comparison):
        alerts = []
        config = self.config

        checks = [
            (
                "accuracy",
                -comparison.accuracy_change,
                config.accuracy_drop_threshold,
                "Accuracy has decreased",
            ),
            (
                "log_loss",
                comparison.log_loss_change,
                config.log_loss_increase_threshold,
                "Log Loss has increased",
            ),
            (
                "brier_score",
                comparison.brier_score_change,
                config.brier_score_increase_threshold,
                "Brier Score has increased",
            ),
        ]

        for metric_name, change, threshold, message in checks:
            if change > threshold:
                alerts.append(
                    PerformanceAlert(
                        metric_name=metric_name,
                        severity="warning",
                        observed_change=change,
                        threshold=threshold,
                        message=message,
                    )
                )

        return alerts

    @staticmethod
    def _insufficient_report(
        champion_name,
        generation,
        total,
        evaluated,
        pending,
    ):
        return PerformanceMonitoringReport(
            champion_name=champion_name,
            champion_generation=generation,
            total_predictions=total,
            evaluated_predictions=evaluated,
            pending_predictions=pending,
            current_window=None,
            baseline_window=None,
            comparison=None,
            alerts=(),
            status="insufficient_data",
        )