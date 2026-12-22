import json
from pathlib import Path

from football_ai.training.training_run import TrainingRun


class TrainingHistoryRepository:
    def __init__(self, path="data/training_history.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self):
        if not self.path.exists():
            return []

        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError("Training history must contain a list")

        return data

    def _write(self, records):
        temporary_path = self.path.with_suffix(
            self.path.suffix + ".tmp"
        )

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                records,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(self.path)

    def add(self, run: TrainingRun):
        if not isinstance(run, TrainingRun):
            raise TypeError("Expected TrainingRun")

        records = self._read()

        if any(record["run_id"] == run.run_id for record in records):
            raise ValueError("Training run already exists")

        records.append(self._serialize(run))
        self._write(records)

        return run

    def get_all(self):
        return [
            self._deserialize(record)
            for record in self._read()
        ]

    def get_by_id(self, run_id):
        for record in self._read():
            if record["run_id"] == run_id:
                return self._deserialize(record)

        return None

    def latest(self):
        runs = self.get_all()

        if not runs:
            return None

        return max(runs, key=lambda run: run.trained_at)

    def delete(self, run_id):
        records = self._read()

        filtered = [
            record
            for record in records
            if record["run_id"] != run_id
        ]

        if len(filtered) == len(records):
            return False

        self._write(filtered)
        return True

    @staticmethod
    def _serialize(run):
        return {
            "run_id": run.run_id,
            "trained_at": run.trained_at.isoformat(),
            "model_names": run.model_names,
            "model_configs": run.model_configs,
            "metrics": run.metrics,
            "train_matches": run.train_matches,
            "test_matches": run.test_matches,
            "competition": run.competition,
        }

    @staticmethod
    def _deserialize(record):
        return TrainingRun(
            run_id=record["run_id"],
            trained_at=__import__("datetime").datetime.fromisoformat(
                record["trained_at"]
            ),
            model_names=record["model_names"],
            model_configs=record["model_configs"],
            metrics=record["metrics"],
            train_matches=record["train_matches"],
            test_matches=record["test_matches"],
            competition=record.get("competition"),
        )