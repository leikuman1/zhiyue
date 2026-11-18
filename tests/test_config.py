from dataclasses import replace
from pathlib import Path

import psycopg
import pytest
import yaml

from app.core.config import load_config
from app.core.settings import ROOT, Settings


def test_hash_normalization_and_changes(tmp_path):
    settings = Settings.from_env()
    settings = replace(settings, embedding_dim=3)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    prompt = prompts / "test-v1.txt"
    prompt.write_bytes("café\r\n{question}\r\n".encode())
    config = {"embedding": {"dim": 3, "model": "${EMBEDDING_MODEL}"}, "prompts": {"answer": "test-v1"}, "n": 6}
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    first = load_config(path, prompts, settings)
    assert first.id == load_config(path, prompts, settings).id
    path.write_text("# comment\n" + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    prompt.write_bytes("café\n{question}\n".encode())
    assert first.id == load_config(path, prompts, settings).id
    config["n"] = 7
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert first.id != load_config(path, prompts, settings).id
    config["n"] = 6
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    prompt.write_text("changed", encoding="utf-8")
    assert first.id != load_config(path, prompts, settings).id
    assert "API_KEY" not in str(first.content)


def test_default_snapshot_archive(db):
    settings = replace(Settings.from_env(), embedding_dim=3)
    snapshot = load_config(ROOT / "configs/default.yaml", settings=settings)
    snapshot.save(db)
    snapshot.save(db)
    assert db.execute("SELECT count(*) FROM config").fetchone() == (1,)
    content, prompts = db.execute("SELECT content,prompts FROM config").fetchone()
    assert content == snapshot.content
    assert prompts == snapshot.prompts
    with pytest.raises(psycopg.Error, match="immutable"):
        db.execute("UPDATE config SET content='{}'")
    with pytest.raises(psycopg.Error, match="immutable"):
        db.execute("DELETE FROM config")


def test_dimension_and_prompt_path_rejected(tmp_path):
    settings = Settings.from_env()
    path = tmp_path / "test.yaml"
    path.write_text("embedding: {dim: 0}\nprompts: {}", encoding="utf-8")
    with pytest.raises(ValueError, match="dimension"):
        load_config(path, settings=settings)
    path.write_text(f"embedding: {{dim: {settings.embedding_dim}}}\nprompts: {{answer: ../secret}}", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt"):
        load_config(path, settings=settings)
