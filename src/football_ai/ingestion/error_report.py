
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ImportErrorRecord:
    record_id: str
    error_type: str
    message: str
    source: str | None = None
    raw_data: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ImportErrorReport:
    def __init__(self):
        self.errors: list[ImportErrorRecord] = []

    def add(
        self,
        record_id: str,
        error_type: str,
        message: str,
        source: str | None = None,
        raw_data: dict[str, Any] | None = None,
    ) -> None:
        self.errors.append(
            ImportErrorRecord(
                record_id=record_id,
                error_type=error_type,
                message=message,
                source=source,
                raw_data=raw_data or {},
            )
        )

    @property
    def total_errors(self) -> int:
        return len(self.errors)

    def get_by_type(
        self,
        error_type: str,
    ) -> list[ImportErrorRecord]:
        return [
            error
            for error in self.errors
            if error.error_type == error_type
        ]

    def clear(self) -> None:
        self.errors.clear()
