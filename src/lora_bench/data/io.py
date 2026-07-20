"""JSONL read/write helpers (pure stdlib)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from lora_bench.data.schema import Ticket


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows as JSONL. Returns the number of rows written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> tuple[dict, ...]:
    """Read a JSONL file into a tuple of dicts."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f if line.strip())


def write_tickets(path: str | Path, tickets: Iterable[Ticket]) -> int:
    """Persist raw Ticket records as JSONL."""
    return write_jsonl(path, (t.model_dump() for t in tickets))


def read_tickets(path: str | Path) -> tuple[Ticket, ...]:
    """Load Ticket records from JSONL, validating each row."""
    return tuple(Ticket(**row) for row in read_jsonl(path))
