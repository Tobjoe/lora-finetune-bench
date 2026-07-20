"""Illustrative cost/latency comparison: local small model vs. hosted API prompting.

All numbers are ORDER-OF-MAGNITUDE ESTIMATES for the README's economic argument,
not measurements. They are clearly labeled as such in the rendered report.
"""

from __future__ import annotations

from dataclasses import dataclass

# Rough public figures (2025-era) used only to illustrate the tradeoff.
API_USD_PER_1K_TICKETS = 1.50  # large hosted model, ~1k tokens/ticket incl. few-shot
LOCAL_USD_PER_1K_TICKETS = 0.02  # amortized GPU/CPU inference of a 0.5B model
API_LATENCY_MS = 900  # network + large-model decode
LOCAL_LATENCY_MS = 40  # on-box 0.5B decode of a single label


@dataclass(frozen=True)
class CostComparison:
    monthly_tickets: int

    def api_cost(self) -> float:
        return self.monthly_tickets / 1000 * API_USD_PER_1K_TICKETS

    def local_cost(self) -> float:
        return self.monthly_tickets / 1000 * LOCAL_USD_PER_1K_TICKETS

    def savings_factor(self) -> float:
        return API_USD_PER_1K_TICKETS / LOCAL_USD_PER_1K_TICKETS

    def as_dict(self) -> dict:
        return {
            "monthly_tickets": self.monthly_tickets,
            "api_cost_usd": round(self.api_cost(), 2),
            "local_cost_usd": round(self.local_cost(), 2),
            "savings_factor": round(self.savings_factor(), 1),
            "api_latency_ms": API_LATENCY_MS,
            "local_latency_ms": LOCAL_LATENCY_MS,
        }
