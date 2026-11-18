"""Real model smoke calls, loaded from .env and skipped per missing key.

SMOKE_TIMEOUT_SECONDS (default 10, maximum 60) bounds each network phase;
SMOKE_MAX_DURATION_SECONDS (default 30, maximum 120) bounds stream consumption.
No retries are used, so unavailable services fail promptly rather than replaying.
"""
import os
import time
from contextlib import closing
from pathlib import Path

import pytest
from dotenv import load_dotenv

from app.providers import EmbeddingClient, LLMClient, RerankClient

pytestmark = pytest.mark.smoke
ROOT = Path(__file__).resolve().parents[1]


def real_client(cls):
    load_dotenv(ROOT / ".env", override=False)
    prefix = cls.ENV_PREFIX
    if not os.getenv(f"{prefix}_API_KEY", "").strip():
        pytest.skip(f"{prefix}_API_KEY is not configured in environment or .env; real {prefix.lower()} call skipped")
    for suffix in ("BASE_URL", "MODEL"):
        if not os.getenv(f"{prefix}_{suffix}", "").strip():
            pytest.fail(f"{prefix}_API_KEY exists but {prefix}_{suffix} is not configured")
    timeout = float(os.getenv("SMOKE_TIMEOUT_SECONDS", "10"))
    if not 0 < timeout <= 60:
        pytest.fail("SMOKE_TIMEOUT_SECONDS must be in (0, 60]")
    return cls.from_env(timeout=timeout, retries=0)


def assert_usage(result):
    assert result.model
    assert result.duration_ms >= 0
    assert isinstance(result.usage, dict)
    assert all(isinstance(value, int) and value >= 0 for value in result.usage.values())


def test_real_embedding():
    with real_client(EmbeddingClient) as model:
        result = model.embed(["智阅是一款论文知识库工具。", "A paper knowledge base."])
    assert len(result.vectors) == 2
    assert len(result.vectors[0]) == len(result.vectors[1]) > 0
    assert_usage(result)
    assert result.usage, "Embedding provider should return token usage"


def test_real_rerank():
    with real_client(RerankClient) as model:
        result = model.rerank("论文知识库", ["论文检索与阅读", "天气预报"], 1)
    assert len(result.results) == 1 and result.results[0][0] in (0, 1)
    assert_usage(result)
    assert result.usage, "Rerank provider should return token usage"


def test_real_llm_complete():
    with real_client(LLMClient) as model:
        result = model.complete([{"role": "user", "content": "Reply with OK."}], max_output_tokens=16, temperature=0)
    assert result.text.strip()
    assert result.finish_reason
    assert_usage(result)
    assert result.usage, "Completion provider should return token usage"


def test_real_llm_stream():
    with real_client(LLMClient) as model:
        duration = float(os.getenv("SMOKE_MAX_DURATION_SECONDS", "30"))
        if not 0 < duration <= 120:
            pytest.fail("SMOKE_MAX_DURATION_SECONDS must be in (0, 120]")
        start = time.monotonic()
        chunks = []
        with closing(model.stream([{"role": "user", "content": "Reply with OK."}], max_output_tokens=16, temperature=0)) as stream:
            for chunk in stream:
                chunks.append(chunk)
                if time.monotonic() - start > duration:
                    pytest.fail("Real LLM stream exceeded SMOKE_MAX_DURATION_SECONDS")
    assert "".join(chunk.text for chunk in chunks).strip()
    assert chunks[-1].is_final and chunks[-1].finish_reason
    assert_usage(chunks[-1])
    assert chunks[-1].usage, "Streaming provider should return token usage with include_usage"
