"""Incremental CSV logging for long training runs."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


class CSVLogger:
    """Append-only CSV logger that flushes every row."""

    def __init__(self, path: str | Path, fieldnames: Iterable[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._fh,
            fieldnames=self.fieldnames,
            extrasaction="ignore",
        )
        self._writer.writeheader()
        self._fh.flush()

    @property
    def closed(self) -> bool:
        return self._fh.closed

    def log(self, row: dict) -> None:
        if self.closed:
            return
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()