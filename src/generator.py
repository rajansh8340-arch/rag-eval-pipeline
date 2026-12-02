"""LLM response generation with strict context grounding.

Supported providers:
  * **mock** — deterministic, zero-cost; ideal for ``pytest`` / CI.
  * **openai** — any OpenAI-compatible chat endpoint (``OPENAI_API_KEY``).
  * **ollama** — local Ollama server via OpenAI-compat shim.
  * **gemini** — Google Gemini API (``GEMINI_API_KEY``).

Each generator also exposes ``judge_faithfulness`` and ``judge_relevancy``
methods that implement **LLM-as-a-judge** scoring.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
})

_PRICE_PER_1K_TOKENS = {
    "mock": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    "gemini": (0.00015, 0.00060),
    "openai": (0.00015, 0.00060),
}


def estimate_tokens(text: str) -> int:
    """Approximate token count (~0.75 words/token heuristic)."""
    words = len(text.split())
    return max(1, int(words * 1.33)) if words else 0


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, provider: str) -> float:
    """Estimate USD cost from token counts and provider pricing."""
    in_rate, out_rate = _PRICE_PER_1K_TOKENS.get(provider, (0.0, 0.0))
    return (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class LLMGenerator(ABC):
    """Base class every generator must implement."""

    @abstractmethod
    def generate(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Return a grounded answer given *question* and *context*."""

    @abstractmethod
    def judge_faithfulness(self, question: str, answer: str, context: str) -> float:
        """Score faithfulness of *answer* w.r.t. *context* (0 → 1)."""

    @abstractmethod
    def judge_relevancy(self, question: str, answer: str) -> float:
        """Score relevancy of *answer* w.r.t. *question* (0 → 1)."""


# ---------------------------------------------------------------------------
# Mock (zero-cost, deterministic)
# ---------------------------------------------------------------------------

class MockLLMGenerator(LLMGenerator):
    """Deterministic mock for testing without API tokens."""

    def generate(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        abstention_msg = (
            "I cannot find the answer to this question in the uploaded document."
            if system_prompt and "uploaded document" in system_prompt.lower()
            else "I cannot answer based on the provided context."
        )
        q_terms = {
            t for t in re.findall(r"[a-z0-9]+", question.lower())
            if t not in _STOPWORDS and len(t) >= 3
        }
        c_terms = set(re.findall(r"[a-z0-9]+", context.lower()))
        overlap = len(q_terms & c_terms) / max(len(q_terms), 1)
        if not context.strip() or overlap < 0.25:
            return abstention_msg

        sentences = [s.strip() for s in context.split(".") if s.strip()]
        relevant = sentences[:3]
        if relevant:
            return f"Based on the provided context: {'. '.join(relevant)}."
        return abstention_msg

    def judge_faithfulness(self, question: str, answer: str, context: str) -> float:
        a_words = set(answer.lower().split())
        c_words = set(context.lower().split())
        if not a_words:
            return 0.0
        return min(1.0, len(a_words & c_words) / len(a_words))

    def judge_relevancy(self, question: str, answer: str) -> float:
        a_words = set(answer.lower().split())
        q_words = set(question.lower().split())
        if not a_words:
            return 0.0
        overlap = len(a_words & q_words) / len(a_words)
        return min(1.0, max(0.3, overlap * 2))


# ---------------------------------------------------------------------------
# OpenAI-compatible
# ---------------------------------------------------------------------------

_SYSTEM_GENERATE = (
    "You are a precise question-answering assistant. Answer ONLY based on "
    "the provided context. If the context does not contain the answer, say "
    "'I cannot answer based on the provided context.'"
)

UPLOADED_DOC_SYSTEM_PROMPT = (
    "You are a strict document-grounded assistant. Answer ONLY using the "
    "provided context from the uploaded document and NEVER rely on outside "
    "knowledge. If the answer is not explicitly present in the retrieved "
    "chunks, reply exactly: "
    "\"I cannot find the answer to this question in the uploaded document.\""
)

_SYSTEM_FAITH = (
    "You are an evaluation judge. Score how faithful the answer is to the "
    "context. Return ONLY a single number between 0.0 and 1.0."
)

_SYSTEM_REL = (
    "You are an evaluation judge. Score how relevant the answer is to the "
    "question. Return ONLY a single number between 0.0 and 1.0."
)


class OpenAIGenerator(LLMGenerator):
    """OpenAI (or any compatible) chat-completions endpoint."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        from openai import OpenAI  # type: ignore[import-untyped]

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env or environment variables.")
        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _chat(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content.strip()

    def generate(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        return self._chat(
            system_prompt or _SYSTEM_GENERATE,
            f"Context:\n{context}\n\nQuestion: {question}",
        )

    def judge_faithfulness(self, question: str, answer: str, context: str) -> float:
        try:
            return float(self._chat(_SYSTEM_FAITH, f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5

    def judge_relevancy(self, question: str, answer: str) -> float:
        try:
            return float(self._chat(_SYSTEM_REL, f"Question: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

class OllamaGenerator(LLMGenerator):
    """Ollama local LLM via its OpenAI-compatible ``/v1`` endpoint."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        from openai import OpenAI  # type: ignore[import-untyped]

        self._client = OpenAI(base_url=f"{base_url}/v1", api_key="ollama")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _chat(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content.strip()

    def generate(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        return self._chat(
            system_prompt or _SYSTEM_GENERATE,
            f"Context:\n{context}\n\nQuestion: {question}",
        )

    def judge_faithfulness(self, question: str, answer: str, context: str) -> float:
        try:
            return float(self._chat(_SYSTEM_FAITH, f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5

    def judge_relevancy(self, question: str, answer: str) -> float:
        try:
            return float(self._chat(_SYSTEM_REL, f"Question: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------

class GeminiGenerator(LLMGenerator):
    """Google Gemini generative-AI endpoint (SDK with REST fallback)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.model = model or "gemini-2.5-flash"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env or environment variables.")
        self._sdk_model = None

        try:
            import google.generativeai as genai  # type: ignore[import-untyped]

            genai.configure(api_key=self._api_key)
            self._sdk_model = genai.GenerativeModel(self.model)
        except (ImportError, OSError):
            self._sdk_model = None

    def _gen(self, prompt: str) -> str:
        if self._sdk_model is not None:
            resp = self._sdk_model.generate_content(
                prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                },
            )
            return resp.text.strip()

        import requests

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self._api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    def generate(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        prompt = system_prompt or _SYSTEM_GENERATE
        return self._gen(
            f"{prompt}\n\nContext:\n{context}\n\nQuestion: {question}"
        )

    def judge_faithfulness(self, question: str, answer: str, context: str) -> float:
        try:
            return float(self._gen(f"{_SYSTEM_FAITH}\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5

    def judge_relevancy(self, question: str, answer: str) -> float:
        try:
            return float(self._gen(f"{_SYSTEM_REL}\n\nQuestion: {question}\n\nAnswer: {answer}"))
        except (ValueError, TypeError):
            return 0.5


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_generator(config: dict) -> LLMGenerator:
    """Instantiate an :class:`LLMGenerator` from a config dict.

    Recognised ``provider`` values: ``mock``, ``openai``, ``ollama``, ``gemini``.
    """
    provider = config.get("provider", "mock")
    model = config.get("model", "")
    temp = config.get("temperature", 0.0)
    maxt = config.get("max_tokens", 512)

    if provider == "mock":
        return MockLLMGenerator()
    if provider == "openai":
        return OpenAIGenerator(model=model, temperature=temp, max_tokens=maxt)
    if provider == "ollama":
        return OllamaGenerator(
            model=model,
            base_url=config.get("base_url", "http://localhost:11434"),
            temperature=temp,
            max_tokens=maxt,
        )
    if provider == "gemini":
        return GeminiGenerator(model=model, temperature=temp, max_tokens=maxt)
    raise ValueError(f"Unknown LLM provider: {provider}")
