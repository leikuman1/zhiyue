"""环境仅承载连接、凭据与运行参数；业务配置另行版本化。"""
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
_DOTENV_LOCK = threading.Lock()
_DOTENV_LOADED = False


def _load_dotenv_once() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    with _DOTENV_LOCK:
        if not _DOTENV_LOADED:
            load_dotenv(ROOT / ".env")
            _DOTENV_LOADED = True


def _resolve_data_dir(raw: str | None) -> Path:
    if not raw or not raw.strip():
        return ROOT / "data/files"
    candidate = Path(raw.strip())
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


@dataclass(frozen=True)
class Settings:
    database_url: str
    default_config: str
    embedding_model: str
    embedding_dim: int
    rerank_model: str
    llm_model: str
    rewrite_model: str = "gpt-4o-mini"
    sufficiency_model: str | None = None
    data_dir: Path = ROOT / "data/files"

    @classmethod
    def from_env(cls):
        _load_dotenv_once()
        dim = int(os.getenv("EMBEDDING_DIM", "1024"))
        if not 1 <= dim <= 2000:
            raise ValueError("EMBEDDING_DIM must be 1..2000 for vector HNSW")
        llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        rewrite_model = os.getenv("REWRITE_MODEL") or llm_model
        return cls(
            database_url=os.getenv("DATABASE_URL", "postgresql://zhiyue:zhiyue@localhost:55432/zhiyue"),
            default_config=os.getenv("DEFAULT_CONFIG", "default"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
            embedding_dim=dim,
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            llm_model=llm_model,
            rewrite_model=rewrite_model,
            sufficiency_model=os.getenv("SUFFICIENCY_MODEL") or rewrite_model,
            data_dir=_resolve_data_dir(os.getenv("DATA_DIR")),
        )
