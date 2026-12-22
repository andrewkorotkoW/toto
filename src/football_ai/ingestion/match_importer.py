
from typing import Any

from football_ai.match import Match
from football_ai.normalization.match_normalizer import MatchNormalizer
from football_ai.ingestion.error_report import ImportErrorReport
from football_ai.ingestion.database import FootballDatabase


class MatchImporter:
    def __init__(
        self,
        normalizer: MatchNormalizer,
        error_report: ImportErrorReport,
        database: FootballDatabase | None = None,
    ):
        self.normalizer = normalizer
        self.error_report = error_report
        self.database = database

    def import_matches(
        self,
        records: list[dict[str, Any]],
    ) -> list[Match]:
        imported_matches = []

        for index, record in enumerate(records):
            try:
                match = self.normalizer.normalize(record)
                imported_matches.append(match)

            except (ValueError, TypeError, KeyError) as error:
                record_id = (
                    str(record.get("match_id", f"record-{index}"))
                    if isinstance(record, dict)
                    else f"record-{index}"
                )

                source = (
                    record.get("source")
                    if isinstance(record, dict)
                    else None
                )

                self.error_report.add(
                    record_id=record_id,
                    error_type=type(error).__name__,
                    message=str(error),
                    source=source,
                    raw_data=record if isinstance(record, dict) else {},
                )

        if self.database is not None and imported_matches:
            self.database.save_matches(imported_matches)

        return imported_matches
