"""Model catalogue and cost model.

Token prices are USD per million tokens. Self-hosted models have no token price, so their cost is
the time they keep a machine busy: latency x hourly rate. That assumes no batching, which makes it
an upper bound for the small tier.
"""

from dataclasses import dataclass
from typing import Literal

Tier = Literal["small", "mid", "frontier"]
Provenance = Literal["measured", "assumed"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    tier: Tier
    provider: Literal["transformers", "anthropic", "mistral", "openai_compatible", "ceiling"]
    api_name: str
    input_price: float = 0.0
    output_price: float = 0.0
    hourly_usd: float = 0.0
    price_note: str = ""
    provenance: Provenance = "measured"

    def cost_usd(self, input_tokens: int, output_tokens: int, latency_ms: float) -> float:
        tokens = (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000
        return tokens + latency_ms / 3_600_000 * self.hourly_usd


ANTHROPIC_PRICES = "Published list price, December 2026"

CATALOGUE: dict[str, ModelSpec] = {
    spec.id: spec
    for spec in [
        ModelSpec(
            "qwen2.5-1.5b-local",
            "Qwen2.5 1.5B (self-hosted)",
            "small",
            "transformers",
            "Qwen/Qwen2.5-1.5B-Instruct",
            hourly_usd=0.50,
            price_note="Assumed 0.50 USD per machine hour, one request at a time",
        ),
        ModelSpec(
            "openai-compatible",
            "Local server model",
            "small",
            "openai_compatible",
            "",
            hourly_usd=0.50,
            price_note="Assumed 0.50 USD per machine hour, one request at a time",
        ),
        ModelSpec(
            "mistral-small",
            "Mistral Small",
            "mid",
            "mistral",
            "mistral-small-latest",
            0.15,
            0.60,
            price_note="Third-party listing, confirm on the provider pricing page",
        ),
        ModelSpec(
            "claude-haiku-5-5",
            "Claude Haiku 5.5",
            "mid",
            "anthropic",
            "claude-haiku-5-5",
            0.10,
            0.50,
            price_note=ANTHROPIC_PRICES,
        ),
        ModelSpec(
            "claude-sonnet-5-6",
            "Claude Sonnet 5.6",
            "frontier",
            "anthropic",
            "claude-sonnet-5-6",
            2.00,
            10.00,
            price_note=ANTHROPIC_PRICES,
        ),
        ModelSpec(
            "frontier-ceiling",
            "Frontier (assumed ceiling)",
            "frontier",
            "ceiling",
            "",
            2.00,
            10.00,
            provenance="assumed",
            price_note="Reference answers priced at 2 / 10 USD per million tokens. Not a model run",
        ),
    ]
}
