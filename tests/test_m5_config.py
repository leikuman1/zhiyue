"""M5 settings、配置快照和 Prompt 契约；不调用模型、不加载本地 .env。"""
from dataclasses import replace

import pytest
import yaml

from app.core.config import load_config
from app.core.settings import ROOT, Settings


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in ("LLM_MODEL", "REWRITE_MODEL", "SUFFICIENCY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return Settings.from_env()


@pytest.mark.parametrize("llm,rewrite,sufficiency,expected", [
    (None, None, None, "gpt-4o-mini"),
    ("generation-test", None, None, "generation-test"),
    ("generation-test", "rewrite-test", None, "rewrite-test"),
    ("generation-test", "rewrite-test", "", "rewrite-test"),
    ("generation-test", "", "", "generation-test"),
    ("generation-test", "rewrite-test", "sufficiency-test", "sufficiency-test"),
])
def test_sufficiency_model_environment_fallback(settings, monkeypatch, llm, rewrite, sufficiency, expected):
    for name, value in (("LLM_MODEL", llm), ("REWRITE_MODEL", rewrite), ("SUFFICIENCY_MODEL", sufficiency)):
        if value is not None:
            monkeypatch.setenv(name, value)
    resolved = Settings.from_env()
    assert resolved.sufficiency_model == expected
    snapshot = load_config(ROOT / "configs/default.yaml", settings=resolved)
    assert snapshot.content["sufficiency"]["model"] == expected


def test_m5_default_config_and_shared_connection(settings, monkeypatch):
    snapshot = load_config(ROOT / "configs/default.yaml", settings=settings)
    assert snapshot.content["sufficiency"] == {
        "provider": "openai-compatible", "model": settings.rewrite_model,
        "temperature": 0, "max_output_tokens": 512,
    }
    assert snapshot.content["refusal"] == {
        "rerank_score_threshold": 0.1, "llm_sufficiency_check": True,
    }
    # Connection details stay in the existing LLM transport, outside the business snapshot.
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "unit-test-placeholder")
    monkeypatch.setenv("LLM_TIMEOUT", "12")
    other = load_config(ROOT / "configs/default.yaml", settings=Settings.from_env())
    assert other.id == snapshot.id
    assert other.content == snapshot.content


def test_sufficiency_model_is_independent_and_hashed(settings):
    first = load_config(ROOT / "configs/default.yaml", settings=settings)
    second = load_config(ROOT / "configs/default.yaml", settings=replace(settings, sufficiency_model="judge-test"))
    assert second.id != first.id
    assert second.content["sufficiency"]["model"] == "judge-test"
    for section in ("generation", "rewrite"):
        assert second.content[section] == first.content[section]
    # Explicitly selected sufficiency model no longer follows a rewrite-model change.
    third = load_config(ROOT / "configs/default.yaml", settings=replace(
        settings, sufficiency_model="judge-test", rewrite_model="other-rewrite"))
    assert third.content["sufficiency"] == second.content["sufficiency"]


@pytest.mark.parametrize("section,key,value", [
    ("sufficiency", "provider", "other-provider"),
    ("sufficiency", "model", "other-model"),
    ("sufficiency", "temperature", 0.1),
    ("sufficiency", "max_output_tokens", 256),
    ("refusal", "rerank_score_threshold", 0.2),
    ("refusal", "llm_sufficiency_check", False),
])
def test_m5_parameters_participate_in_hash(settings, tmp_path, section, key, value):
    first = load_config(ROOT / "configs/default.yaml", settings=settings)
    first.content[section][key] = value
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(first.content), encoding="utf-8")
    assert load_config(path, settings=settings).id != first.id


def test_sufficiency_prompt_contract_and_hash(settings, tmp_path):
    first = load_config(ROOT / "configs/default.yaml", settings=settings)
    prompt = first.prompts["sufficiency"]
    assert "question" in prompt and "evidence" in prompt
    assert "{question}" not in prompt and "{context}" not in prompt
    for key in ("verdict", "covered", "missing", "supporting_cite_ids",
                "sufficient", "partial", "insufficient"):
        assert key in prompt
    assert '"supporting_cite_ids":[1]' in prompt
    for name in first.content["prompts"].values():
        source = ROOT / "prompts" / f"{name}.txt"
        (tmp_path / source.name).write_bytes(source.read_bytes())
    path = tmp_path / "sufficiency-v1.txt"
    path.write_text(prompt + "\n额外判断规则。\n", encoding="utf-8")
    assert load_config(ROOT / "configs/default.yaml", prompts_dir=tmp_path, settings=settings).id != first.id


def test_explicit_historical_model_stays_unchanged(settings, tmp_path):
    # Loading an old config must not inject new defaults or replace its explicit model.
    content = {
        "embedding": {"dim": settings.embedding_dim},
        "sufficiency": {"provider": "openai-compatible", "model": "legacy-model", "temperature": 0},
        "refusal": {"rerank_score_threshold": None}, "prompts": {},
    }
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    first = load_config(path, settings=settings)
    second = load_config(path, settings=replace(settings, sufficiency_model="new-model"))
    assert first.id == second.id
    assert first.content == content
