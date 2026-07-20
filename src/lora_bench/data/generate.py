"""Deterministic synthetic dataset generation.

Given a seed, produces the SAME dataset every run (no wall-clock, no global random
state). Uses an explicit ``random.Random`` instance so tests are reproducible.
"""

from __future__ import annotations

import random
import re

from lora_bench.data.schema import INTENTS, Ticket
from lora_bench.data.templates import SLOTS, TEMPLATES

_SLOT_RE = re.compile(r"\{(\w+)\}")


def _fill_slots(template: str, rng: random.Random) -> str:
    """Replace every {slot} in a template with a deterministically chosen fill."""

    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        options = SLOTS.get(key)
        if options is None:
            raise KeyError(f"template references unknown slot {key!r}")
        return rng.choice(options)

    return _SLOT_RE.sub(repl, template)


def generate_dataset(n_per_intent: int = 50, seed: int = 13) -> tuple[Ticket, ...]:
    """Generate a balanced dataset of ``n_per_intent`` tickets for each intent.

    Deterministic for a given (n_per_intent, seed). Returns an immutable tuple.
    """
    if n_per_intent <= 0:
        raise ValueError("n_per_intent must be positive")

    rng = random.Random(seed)
    tickets: list[Ticket] = []
    for intent in INTENTS:
        templates = TEMPLATES[intent]
        for i in range(n_per_intent):
            template = templates[i % len(templates)]
            text = _fill_slots(template, rng)
            tickets.append(Ticket(id=f"{intent}-{i:04d}", text=text, intent=intent))
    return tuple(tickets)
