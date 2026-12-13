"""Optional real external model smoke checks; skipped per missing API key.

SMOKE_TIMEOUT_SECONDS (default 10, max 60) bounds each network phase;
SMOKE_MAX_DURATION_SECONDS (default 30, max 120) bounds stream consumption.
No retries are used so unavailable services fail promptly.
"""
from __future__ import annotations

from contextlib import closing
import json
import os
import time

from dotenv import load_dotenv
import pytest

from app.core.config import load_config
from app.core.settings import ROOT, Settings
from app.evaluation.judge import judge_case, load_judge
from app.providers import EmbeddingClient, LLMClient, RerankClient
from app.qa.rewrite import rewrite_messages, validate_rewrite

pytestmark = pytest.mark.smoke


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


def test_real_llm_complete_and_stream():
    with real_client(LLMClient) as model:
        complete = model.complete([{"role": "user", "content": "Reply with OK."}], max_output_tokens=16, temperature=0)
        assert complete.text.strip() and complete.finish_reason
        assert_usage(complete)
        assert complete.usage, "Completion provider should return token usage"

        duration = float(os.getenv("SMOKE_MAX_DURATION_SECONDS", "30"))
        if not 0 < duration <= 120:
            pytest.fail("SMOKE_MAX_DURATION_SECONDS must be in (0, 120]")
        start = time.monotonic()
        chunks = []
        with closing(
            model.stream([{"role": "user", "content": "Reply with OK."}], max_output_tokens=16, temperature=0)
        ) as stream:
            for chunk in stream:
                chunks.append(chunk)
                if time.monotonic() - start > duration:
                    pytest.fail("Real LLM stream exceeded SMOKE_MAX_DURATION_SECONDS")
    assert "".join(chunk.text for chunk in chunks).strip()
    assert chunks[-1].is_final and chunks[-1].finish_reason
    assert_usage(chunks[-1])
    assert chunks[-1].usage, "Streaming provider should return token usage with include_usage"


def test_real_rewrite_and_sufficiency():
    with real_client(LLMClient) as client:
        settings = Settings.from_env()
        config = load_config(ROOT / "configs/default.yaml", settings=settings)

        # Rewrite connectivity.
        documents = [{"document_id": "doc_synthetic", "title": "Synthetic Alpha"}]
        history = [
            {"role": "user", "content": "What is the method in Synthetic Alpha?"},
            {"role": "assistant", "content": "Synthetic Alpha uses Method A."},
        ]
        messages = rewrite_messages(config.prompts["rewrite"], "What training data does it use?", history, documents)
        client.model = settings.rewrite_model
        rewrite_res = client.complete(messages, stage="rewrite", temperature=0, max_output_tokens=200)
        assert_usage(rewrite_res)
        assert rewrite_res.usage
        question, ids, changed = validate_rewrite(rewrite_res.text, "What training data does it use?", documents)
        assert question.strip() and changed and ids == ["doc_synthetic"] and "Synthetic Alpha" in question

        # Sufficiency three-tier connectivity.
        sufficiency = config.content["sufficiency"]
        assert sufficiency["temperature"] == 0 and sufficiency["max_output_tokens"] == 512
        client.model = sufficiency["model"]
        evidence = (
            "[1] 论文：Synthetic Alpha\n章节：3 Training　页码：2-2\n"
            "The training dataset contains exactly 1200 samples. "
            "This excerpt contains no information about a source code license."
        )
        cases = [
            ("What training dataset size does Synthetic Alpha report?", "sufficient"),
            ("What training dataset size and source code license does Synthetic Alpha report?", "partial"),
            ("What source code license does Synthetic Alpha report?", "insufficient"),
        ]
        for q, expected in cases:
            res = client.complete(
                [
                    {"role": "system", "content": config.prompts["sufficiency"]},
                    {"role": "user", "content": json.dumps({"question": q, "evidence": evidence})},
                ],
                stage="sufficiency",
                temperature=sufficiency["temperature"],
                max_output_tokens=sufficiency["max_output_tokens"],
            )
            assert_usage(res)
            assert res.usage and res.finish_reason
            value = json.loads(res.text)
            assert isinstance(value, dict) and value["verdict"] == expected, f"unexpected verdict for {expected}: {value}"
            for key in ("covered", "missing"):
                assert isinstance(value[key], list) and all(isinstance(item, str) for item in value[key])
            cite_ids = value["supporting_cite_ids"]
            assert isinstance(cite_ids, list) and all(type(cid) is int and cid == 1 for cid in cite_ids)
            if expected in {"sufficient", "partial"}:
                assert value["covered"] and cite_ids == [1]
            if expected in {"partial", "insufficient"}:
                assert value["missing"]


def test_real_independent_judge():
    with real_client(LLMClient) as client:
        model = os.getenv("JUDGE_MODEL", "").strip()
        generation_model = Settings.from_env().llm_model
        if not model or model.casefold() == generation_model.strip().casefold():
            pytest.skip("No independent JUDGE_MODEL configured; independent judge smoke skipped")
        config = load_judge(ROOT / "eval/judge.yaml", generation_model)
        client.model = config["model"]
        result = judge_case(
            {"question": "How many samples?", "key_points": ["The dataset has 1200 samples."], "compare_matrix": None},
            "The dataset has 1200 samples.",
            config,
            client,
        )
    assert result["key_points"][0]["verdict"] == "yes"
    assert result["cells"] == []
