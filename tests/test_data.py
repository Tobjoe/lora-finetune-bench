import pytest

from lora_bench.data.formats import (
    classification_prompt,
    to_chat_example,
    to_classification_example,
)
from lora_bench.data.generate import generate_dataset
from lora_bench.data.io import read_jsonl, read_tickets, write_jsonl, write_tickets
from lora_bench.data.schema import INTENTS, Ticket
from lora_bench.data.split import stratified_split


def test_generation_is_deterministic():
    a = generate_dataset(n_per_intent=20, seed=13)
    b = generate_dataset(n_per_intent=20, seed=13)
    assert [t.model_dump() for t in a] == [t.model_dump() for t in b]


def test_generation_is_balanced_and_valid():
    data = generate_dataset(n_per_intent=30)
    assert len(data) == 30 * len(INTENTS)
    counts = {i: sum(t.intent == i for t in data) for i in INTENTS}
    assert set(counts.values()) == {30}
    assert all(t.text and "{" not in t.text for t in data)


def test_different_seed_changes_slot_fills():
    a = generate_dataset(n_per_intent=30, seed=1)
    b = generate_dataset(n_per_intent=30, seed=2)
    assert [t.text for t in a] != [t.text for t in b]


def test_ticket_rejects_bad_intent():
    with pytest.raises(ValueError):
        Ticket(id="x", text="hallo", intent="nonsense")


def test_ticket_rejects_empty_text():
    with pytest.raises(ValueError):
        Ticket(id="x", text="  ", intent="rechnung")


def test_split_is_stratified_and_disjoint():
    data = generate_dataset(n_per_intent=40)
    train, val, test = stratified_split(data, val_frac=0.15, test_frac=0.15)
    ids = [{t.id for t in s} for s in (train, val, test)]
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    total = len(train) + len(val) + len(test)
    assert total == len(data)
    for intent in INTENTS:
        assert any(t.intent == intent for t in test)


def test_split_is_deterministic():
    data = generate_dataset(n_per_intent=40)
    s1 = stratified_split(data, seed=7)
    s2 = stratified_split(data, seed=7)
    assert [t.id for t in s1[0]] == [t.id for t in s2[0]]


def test_chat_format_shape():
    t = Ticket(id="a", text="Ich kann mich nicht einloggen.", intent="konto_zugang")
    ex = to_chat_example(t)
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ex["messages"][-1]["content"] == "konto_zugang"


def test_classification_format_and_prompt():
    t = Ticket(id="a", text="Rechnung falsch", intent="rechnung")
    ex = to_classification_example(t)
    assert ex["label"] == "rechnung"
    assert "Ticket: Rechnung falsch" in ex["prompt"]
    assert classification_prompt("x").endswith("Kategorie:")


def test_jsonl_roundtrip(tmp_path):
    data = generate_dataset(n_per_intent=5)
    p = tmp_path / "t.jsonl"
    n = write_tickets(p, data)
    assert n == len(data)
    back = read_tickets(p)
    assert [t.model_dump() for t in back] == [t.model_dump() for t in data]


def test_write_jsonl_unicode_preserved(tmp_path):
    p = tmp_path / "u.jsonl"
    write_jsonl(p, [{"t": "Kündigung März"}])
    assert read_jsonl(p)[0]["t"] == "Kündigung März"
