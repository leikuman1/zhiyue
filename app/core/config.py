"""完整配置与引用 Prompt 规范化后寻址，存储不可变快照。"""
import argparse
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import psycopg
import yaml
from psycopg.types.json import Jsonb

from app.core.settings import ROOT, Settings


def normalize(value):
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("Configuration keys must be strings")
        result = {normalize(k): normalize(v) for k, v in value.items()}
        if len(result) != len(value):
            raise ValueError("Duplicate normalized keys")
        return result
    if value is None or isinstance(value, (int, float, bool)):
        return value
    raise ValueError("Configuration must contain only JSON data")


@dataclass(frozen=True)
class ConfigSnapshot:
    id: str
    content: dict
    prompts: dict[str, str]

    def save(self, conn):
        conn.execute(
            "INSERT INTO config(id,content,prompts) VALUES (%s,%s,%s) ON CONFLICT(id) DO NOTHING",
            (self.id, Jsonb(self.content), Jsonb(self.prompts)),
        )


def load_config(path: Path, prompts_dir: Path = ROOT / "prompts", settings: Settings | None = None):
    settings = settings or Settings.from_env()
    values = {
        "EMBEDDING_MODEL": settings.embedding_model,
        "EMBEDDING_DIM": settings.embedding_dim,
        "RERANK_MODEL": settings.rerank_model,
        "LLM_MODEL": settings.llm_model,
        "REWRITE_MODEL": settings.rewrite_model,
        "SUFFICIENCY_MODEL": settings.sufficiency_model or settings.rewrite_model,
    }
    content = yaml.safe_load(path.read_text(encoding="utf-8"))

    def resolve(value):
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, str) and re.fullmatch(r"\$\{[A-Z_]+\}", value):
            name = value[2:-1]
            if name not in values:
                raise ValueError(f"Unsupported config environment reference: {name}")
            return values[name]
        return value

    content = normalize(resolve(content))
    if not isinstance(content, dict) or not isinstance(content.get("prompts"), dict):
        raise ValueError("Configuration requires a prompts mapping")
    if content.get("embedding", {}).get("dim") != settings.embedding_dim:
        raise ValueError("Configuration embedding dimension differs from database dimension")
    prompts = {}
    for role, name in content["prompts"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid prompt name")
        prompts[role] = normalize((prompts_dir / f"{name}.txt").read_text(encoding="utf-8"))
    canonical = json.dumps({"config": content, "prompts": prompts}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return ConfigSnapshot("cfg_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest(), content, prompts)


def main():
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Load and archive versioned config")
    parser.add_argument("name", nargs="?", default=settings.default_config)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        parser.error("invalid config name")
    snapshot = load_config(ROOT / "configs" / f"{args.name}.yaml", settings=settings)
    with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
        snapshot.save(conn)
    print(snapshot.id)


if __name__ == "__main__":
    main()
