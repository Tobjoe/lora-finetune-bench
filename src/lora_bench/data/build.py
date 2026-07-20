"""End-to-end dataset build: generate -> split -> write all artifacts to data/."""

from __future__ import annotations

from pathlib import Path

from lora_bench.data.formats import to_chat_example, to_classification_example
from lora_bench.data.generate import generate_dataset
from lora_bench.data.io import write_jsonl, write_tickets
from lora_bench.data.schema import Ticket
from lora_bench.data.split import stratified_split

SPLIT_NAMES = ("train", "val", "test")


def build_dataset(out_dir: str | Path, n_per_intent: int = 50, seed: int = 13) -> dict[str, int]:
    """Generate the dataset and write raw / chat / classification JSONL per split.

    Returns a dict mapping ``"<split>"`` -> row count.
    """
    out = Path(out_dir)
    tickets = generate_dataset(n_per_intent=n_per_intent, seed=seed)
    splits = dict(zip(SPLIT_NAMES, stratified_split(tickets), strict=True))

    counts: dict[str, int] = {}
    for name, rows in splits.items():
        _write_split(out, name, rows)
        counts[name] = len(rows)
    return counts


def _write_split(out: Path, name: str, rows: tuple[Ticket, ...]) -> None:
    write_tickets(out / f"{name}.jsonl", rows)
    write_jsonl(out / f"{name}.chat.jsonl", (to_chat_example(t) for t in rows))
    write_jsonl(
        out / f"{name}.cls.jsonl", (to_classification_example(t) for t in rows)
    )
