"""M0 synchronous external-model API.

Clients accept base_url/api_key/model and keyword timeout, concurrency, retries
(0..3 additional attempts), backoff and batch_size. from_env() loads the project
.env without overriding existing environment variables. Use clients as context
managers, and close stream iterators when stopping consumption early.

Same base_url clients share a concurrency bound (the strictest configured bound).
Result duration_ms covers queueing, batching, retries and backoff. Stream usage
is returned once, in the is_final chunk; intermediate usage is empty.
"""
from app.providers.clients import EmbeddingClient, LLMClient, RerankClient
from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult

__all__ = [
    "EmbeddingClient", "RerankClient", "LLMClient", "EmbedResult", "RerankResult",
    "LLMResult", "LLMChunk",
]
