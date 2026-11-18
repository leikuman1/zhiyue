"""Public results; usage keeps provider token counters without inventing counts."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EmbedResult:
    vectors: list[list[float]]
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass(frozen=True)
class RerankResult:
    results: list[tuple[int, float]]
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    duration_ms: float = 0.0


@dataclass(frozen=True)
class LLMChunk:
    """Text delta or terminal metadata; terminal usage is the call total.

    Intermediate chunks have empty usage. The final chunk has is_final=True,
    empty text and the total elapsed duration, including retries and backoff.
    Consumers ending iteration early must close the iterator (contextlib.closing).
    """

    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    duration_ms: float = 0.0
    is_final: bool = False
