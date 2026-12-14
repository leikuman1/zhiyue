"""OpenAI-compatible embedding/chat and SiliconFlow/Jina rerank adapters."""
from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
from typing import Any

import httpx

from app.core.errors import ModelUnavailable
from app.providers.base import (
    BaseClient, elapsed, json_event, model_of, number, sse_data, status_error,
    transport_error, usage_of,
)
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


class EmbeddingClient(BaseClient):
    ENV_PREFIX = "EMBEDDING"
    STAGE = "embed"

    def embed(self, texts: list[str], *, stage: str | None = None) -> EmbedResult:
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise ValueError("texts must be a list of strings")
        with self._operation(stage) as start:
            vectors: list[list[float]] = []
            usage: dict[str, int] = {}
            model = self.model
            dimension = None
            for offset in range(0, len(texts), self.batch_size):
                batch = texts[offset:offset + self.batch_size]
                raw = self._post("embeddings", {"model": self.model, "input": batch})
                try:
                    rows = raw["data"]
                    if not isinstance(rows, list) or len(rows) != len(batch):
                        raise ValueError("Invalid embedding count")
                    ordered: dict[int, list[float]] = {}
                    batch_model = model_of(raw, self.model)
                    if offset and model != batch_model:
                        raise ValueError("Inconsistent embedding model")
                    model = batch_model
                    for row in rows:
                        index = row["index"]
                        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(batch) or index in ordered:
                            raise ValueError("Invalid embedding index")
                        vector = row["embedding"]
                        if not isinstance(vector, list) or not vector:
                            raise ValueError("Invalid embedding")
                        vector = [number(value) for value in vector]
                        if dimension is None:
                            dimension = len(vector)
                        if len(vector) != dimension:
                            raise ValueError("Inconsistent vector dimensions")
                        ordered[index] = vector
                    vectors.extend(ordered[index] for index in range(len(batch)))
                    for key, value in usage_of(raw).items():
                        usage[key] = usage.get(key, 0) + value
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise ModelUnavailable("Invalid embedding response") from None
            return EmbedResult(vectors, model, usage, elapsed(start))


class RerankClient(BaseClient):
    ENV_PREFIX = "RERANK"
    STAGE = "rerank"

    def rerank(self, query: str, docs: list[str], top_k: int, *, stage: str | None = None) -> RerankResult:
        if not isinstance(query, str) or not isinstance(docs, list) or any(not isinstance(doc, str) for doc in docs):
            raise ValueError("query and documents must be strings")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        with self._operation(stage) as start:
            limit = min(top_k, len(docs))
            if limit == 0:
                return RerankResult([], self.model, {}, elapsed(start))
            raw = self._post("rerank", {
                "model": self.model, "query": query, "documents": docs,
                "top_n": limit, "return_documents": False,
            })
            try:
                rows = raw["results"]
                if not isinstance(rows, list) or len(rows) != limit:
                    raise ValueError("Invalid rerank count")
                results = []
                seen = set()
                for row in rows:
                    index = row["index"]
                    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(docs) or index in seen:
                        raise ValueError("Invalid rerank index")
                    seen.add(index)
                    results.append((index, number(row["relevance_score"])))
                results.sort(key=lambda item: item[1], reverse=True)
                # Some compatible endpoints report usage under meta.tokens.
                usage_payload = raw
                if raw.get("usage") is None and isinstance(raw.get("meta"), dict):
                    usage_payload = {"usage": raw["meta"].get("tokens")}
                return RerankResult(results, model_of(raw, self.model), usage_of(usage_payload), elapsed(start))
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ModelUnavailable("Invalid rerank response") from None


class LLMClient(BaseClient):
    ENV_PREFIX = "LLM"
    STAGE = "generate"

    def __init__(self, *args, disable_thinking: bool = False, **kwargs):
        if not isinstance(disable_thinking, bool):
            raise ValueError("disable_thinking must be a boolean")
        super().__init__(*args, **kwargs)
        self.disable_thinking = disable_thinking

    @classmethod
    def env_kwargs(cls, dotenv_path: str | Path | None = None, **overrides) -> dict[str, Any]:
        kwargs = super().env_kwargs(dotenv_path, **overrides)
        if "disable_thinking" not in overrides:
            raw = os.getenv(f"{cls.ENV_PREFIX}_DISABLE_THINKING", "")
            kwargs["disable_thinking"] = raw.strip().lower() in _TRUE_VALUES
        return kwargs

    def _payload(self, messages: list[dict[str, Any]], params: dict, *, stream: bool) -> dict:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        if any(key in params for key in ("model", "messages", "stream", "stream_options")):
            raise ValueError("model, messages and stream options are controlled by the client")
        if params.get("n", 1) != 1:
            raise ValueError("Only one completion is supported")
        options = dict(params)
        if "max_output_tokens" in options:
            if "max_tokens" in options or "max_completion_tokens" in options:
                raise ValueError("Use only one output token limit")
            options["max_tokens"] = options.pop("max_output_tokens")
        if self.disable_thinking and "thinking" not in options:
            options["thinking"] = {"type": "disabled"}
        payload = {**options, "model": self.model, "messages": messages, "stream": stream}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def complete(self, messages: list[dict[str, Any]], *, stage: str | None = None, **params) -> LLMResult:
        payload = self._payload(messages, params, stream=False)
        with self._operation(stage) as start:
            raw = self._post("chat/completions", payload)
            try:
                choice = raw["choices"][0]
                text = choice["message"]["content"]
                reason = choice.get("finish_reason")
                if not isinstance(text, str) or (reason is not None and not isinstance(reason, str)):
                    raise ValueError("Invalid completion")
                return LLMResult(text, model_of(raw, self.model), usage_of(raw), reason, elapsed(start))
            except (KeyError, IndexError, TypeError, ValueError):
                raise ModelUnavailable("Invalid completion response") from None

    def stream(self, messages: list[dict[str, Any]], *, stage: str | None = None, **params) -> Iterator[LLMChunk]:
        """Yield deltas and one final metadata chunk. Close when abandoning early."""
        payload = self._payload(messages, params, stream=True)
        with self._operation(stage) as start:
            emitted = False
            for attempt in range(self.retries + 1):
                model = self.model
                usage: dict[str, int] = {}
                reason = None
                done = False
                try:
                    with self._limiter.slot():
                        with self._http.stream("POST", "chat/completions", json=payload) as response:
                            if not 200 <= response.status_code < 300:
                                error, retry = status_error(response.status_code)
                            else:
                                for data in sse_data(response):
                                    if data.strip() == "[DONE]":
                                        done = True
                                        break
                                    event = json_event(data)
                                    try:
                                        if "error" in event:
                                            raise ValueError("Error event")
                                        model = model_of(event, model)
                                        # Usage in streaming responses is cumulative, not additive.
                                        if event.get("usage") is not None:
                                            usage = usage_of(event)
                                        choices = event["choices"]
                                        if not isinstance(choices, list) or len(choices) > 1:
                                            raise ValueError("Invalid choices")
                                        if not choices:
                                            continue
                                        choice = choices[0]
                                        delta = choice["delta"]
                                        if not isinstance(delta, dict):
                                            raise ValueError("Invalid delta")
                                        text = delta.get("content")
                                        finish = choice.get("finish_reason")
                                        if finish is not None:
                                            if not isinstance(finish, str):
                                                raise ValueError("Invalid finish reason")
                                            reason = finish
                                        if text is not None and not isinstance(text, str):
                                            raise ValueError("Invalid content")
                                    except (KeyError, IndexError, TypeError, ValueError):
                                        raise ModelUnavailable("Invalid model stream event") from None
                                    if text:
                                        emitted = True
                                        yield LLMChunk(text, model, duration_ms=elapsed(start))
                                if not done:
                                    raise ModelUnavailable("Model stream ended before completion")
                                if reason is None:
                                    raise ModelUnavailable("Model stream missing finish reason")
                                # Leave both response and concurrency contexts before final metadata.
                    if done:
                        yield LLMChunk("", model, usage, reason, elapsed(start), is_final=True)
                        return
                except httpx.HTTPError as exc:
                    error, retry = transport_error(exc)
                if emitted or not retry or attempt >= self.retries:
                    raise error from None
                self._pause(attempt)
