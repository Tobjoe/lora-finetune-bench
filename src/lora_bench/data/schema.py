"""Dataset schema and label space for German support-ticket intent classification."""

from __future__ import annotations

from pydantic import BaseModel, field_validator

# Fixed, ordered label space (6 intents). Order is stable for deterministic reports.
INTENTS: tuple[str, ...] = (
    "rechnung",           # billing / invoices
    "technisches_problem",  # technical problems / bugs
    "kuendigung",         # cancellation / contract termination
    "lieferung",          # shipping / delivery
    "konto_zugang",       # account / login access
    "produkt_frage",      # product questions / pre-sales
)

INTENT_SET = frozenset(INTENTS)


class Ticket(BaseModel, frozen=True):
    """A single labeled support ticket. Immutable."""

    id: str
    text: str
    intent: str

    @field_validator("intent")
    @classmethod
    def _valid_intent(cls, v: str) -> str:
        if v not in INTENT_SET:
            raise ValueError(f"unknown intent {v!r}; must be one of {INTENTS}")
        return v

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket text must not be empty")
        return v
