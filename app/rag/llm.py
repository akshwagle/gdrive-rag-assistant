"""LLM providers: Claude (default) or a local Ollama model (no API key, fully offline)."""
import re
from typing import Protocol

import httpx

from app.config import Settings


class LLMError(Exception):
    pass


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class ClaudeLLM:
    def __init__(self, s: Settings):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        self.model = s.llm_model

    def complete(self, system: str, user: str) -> str:
        a = self.anthropic
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low"},  # grounded short answers; low effort keeps latency down
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # if a safety classifier declines, the API retries on a fallback model
            )
        except a.AuthenticationError as e:
            raise LLMError("Claude authentication failed: set ANTHROPIC_API_KEY") from e
        except a.RateLimitError as e:
            raise LLMError("Claude rate limit reached, try again later") from e
        except a.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError("cannot reach the Claude API") from e
        if resp.stop_reason == "refusal":
            raise LLMError("the model declined to answer this request")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class OllamaLLM:
    def __init__(self, s: Settings):
        self.url, self.model = s.ollama_url.rstrip("/"), s.ollama_model

    def complete(self, system: str, user: str) -> str:
        try:
            r = httpx.post(f"{self.url}/api/chat", timeout=300, json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            })
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        text = r.json()["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def make_llm(s: Settings) -> LLM:
    return OllamaLLM(s) if s.llm_provider == "ollama" else ClaudeLLM(s)
