"""Converters between Ticket records and the two training/eval formats.

1. Chat / instruction format for SFT (list of role/content messages).
2. Plain classification format (prompt string + expected label).

Both are pure functions with no heavy deps.
"""

from __future__ import annotations

from lora_bench.data.schema import INTENTS, Ticket

SYSTEM_PROMPT = (
    "Du bist ein Klassifikator für deutschsprachige Support-Tickets. "
    "Ordne jedes Ticket genau einer der folgenden Kategorien zu und antworte "
    "ausschliesslich mit dem Kategorie-Namen (keine Erklärung).\n"
    f"Kategorien: {', '.join(INTENTS)}."
)


def classification_prompt(text: str) -> str:
    """Plain-text prompt used for prompting baselines and inference."""
    return f"{SYSTEM_PROMPT}\n\nTicket: {text}\nKategorie:"


def to_chat_example(ticket: Ticket) -> dict:
    """Instruction-tuning chat example (SFT target = the intent label)."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Ticket: {ticket.text}"},
            {"role": "assistant", "content": ticket.intent},
        ]
    }


def to_classification_example(ticket: Ticket) -> dict:
    """Flat record: prompt + gold label. Used by the eval harness."""
    return {
        "id": ticket.id,
        "prompt": classification_prompt(ticket.text),
        "text": ticket.text,
        "label": ticket.intent,
    }
