"""One small adapter per provider. Heavy or optional SDKs are imported only when used."""

import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.settings import get_settings
from evals.dataset import Task
from evals.graders import reference_output
from evals.models import ModelSpec

SYSTEM_PROMPT = (
    "You are a precise enterprise assistant. Follow the requested output format exactly."
)
MAX_OUTPUT_TOKENS = 512
# Hosted models may reason before they answer, and that reasoning counts toward the limit.
MAX_OUTPUT_TOKENS_REASONING = 8_000


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class Client(Protocol):
    def complete(self, task: Task) -> Completion: ...


class TransformersClient:
    """Greedy decoding on the local machine, so reruns give the same text."""

    def __init__(self, spec: ModelSpec) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(spec.api_name)
        self.model = AutoModelForCausalLM.from_pretrained(spec.api_name, dtype=dtype).to(
            self.device
        )
        self._generate("Say ready.")  # warm up, so the first task does not pay for compilation

    def _generate(self, prompt: str) -> Completion:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=MAX_OUTPUT_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        answer = generated[0][inputs["input_ids"].shape[1] :].tolist()
        latency_ms = (time.perf_counter() - started) * 1_000
        return Completion(
            self.tokenizer.decode(answer, skip_special_tokens=True).strip(),
            int(inputs["input_ids"].shape[1]),
            len(answer),
            latency_ms,
        )

    def complete(self, task: Task) -> Completion:
        return self._generate(task.prompt)


class AnthropicClient:
    def __init__(self, spec: ModelSpec) -> None:
        import anthropic

        self.model = spec.api_name
        self.client = anthropic.Anthropic()

    def complete(self, task: Task) -> Completion:
        started = time.perf_counter()
        # No fallback model on purpose: a benchmark row must describe exactly one model.
        response = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS_REASONING,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": task.prompt}],
        )
        latency_ms = (time.perf_counter() - started) * 1_000
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text, response.usage.input_tokens, response.usage.output_tokens, latency_ms
        )


class ChatCompletionsClient:
    """Mistral and any local server that speaks the same chat completions format."""

    def __init__(self, base_url: str, model: str, api_key: str = "") -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.http = httpx.Client(base_url=base_url, headers=headers, timeout=120)

    def complete(self, task: Task) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS_REASONING,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ],
        }
        started = time.perf_counter()
        response = self.http.post("chat/completions", json=payload)
        response.raise_for_status()
        latency_ms = (time.perf_counter() - started) * 1_000
        body = response.json()
        usage = body["usage"]
        return Completion(
            body["choices"][0]["message"]["content"] or "",
            usage["prompt_tokens"],
            usage["completion_tokens"],
            latency_ms,
        )


class CeilingClient:
    """An assumed upper bound for the frontier tier. It calls no model.

    The output is the reference answer, so quality is 100% by construction. Token counts and latency
    come from the fixed assumptions below. Any measured frontier model replaces it automatically.
    """

    CHARS_PER_TOKEN = 3.5
    REASONING_TOKENS = 150
    FIRST_TOKEN_MS = 900
    MS_PER_TOKEN = 12

    def complete(self, task: Task) -> Completion:
        text = reference_output(task.rubric)
        input_tokens = round(len(SYSTEM_PROMPT + task.prompt) / self.CHARS_PER_TOKEN)
        output_tokens = round(len(text) / self.CHARS_PER_TOKEN) + self.REASONING_TOKENS
        return Completion(
            text,
            input_tokens,
            output_tokens,
            self.FIRST_TOKEN_MS + self.MS_PER_TOKEN * output_tokens,
        )


def build_client(spec: ModelSpec) -> Client:
    settings = get_settings()
    match spec.provider:
        case "transformers":
            return TransformersClient(spec)
        case "anthropic":
            return AnthropicClient(spec)
        case "mistral":
            if not settings.mistral_api_key:
                raise RuntimeError("Set MISTRAL_API_KEY to run this model")
            return ChatCompletionsClient(
                "https://api.mistral.ai/v1/", spec.api_name, settings.mistral_api_key
            )
        case "openai_compatible":
            base_url = settings.openai_compatible_base_url.rstrip("/") + "/"
            return ChatCompletionsClient(base_url, settings.openai_compatible_model)
        case "ceiling":
            return CeilingClient()
    raise ValueError(f"Unknown provider: {spec.provider}")
