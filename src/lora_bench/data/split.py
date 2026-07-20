"""Deterministic, stratified train/val/test split."""

from __future__ import annotations

import random
from collections import defaultdict

from lora_bench.data.schema import Ticket

Split = tuple[tuple[Ticket, ...], tuple[Ticket, ...], tuple[Ticket, ...]]


def stratified_split(
    tickets: tuple[Ticket, ...],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 7,
) -> Split:
    """Split per-intent so every split keeps the class balance.

    Deterministic for a given seed. Returns (train, val, test) tuples.
    """
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac must be in (0, 1)")

    by_intent: dict[str, list[Ticket]] = defaultdict(list)
    for t in tickets:
        by_intent[t.intent].append(t)

    rng = random.Random(seed)
    train: list[Ticket] = []
    val: list[Ticket] = []
    test: list[Ticket] = []
    for intent in sorted(by_intent):
        group = sorted(by_intent[intent], key=lambda t: t.id)
        rng.shuffle(group)
        n = len(group)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test.extend(group[:n_test])
        val.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])
    return tuple(train), tuple(val), tuple(test)
