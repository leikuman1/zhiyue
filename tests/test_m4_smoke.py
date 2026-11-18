"""Optional real M4 rewrite smoke; never replaces manual 15-dialogue review."""
import pytest

from app.core.config import load_config
from app.core.settings import ROOT, Settings
from app.qa.rewrite import rewrite_messages, validate_rewrite
from test_smoke import assert_usage, real_client
from app.providers import LLMClient

pytestmark = pytest.mark.smoke


def test_real_rewrite_complete():
    settings = Settings.from_env()
    config = load_config(ROOT / "configs/default.yaml", settings=settings)
    documents = [{"document_id": "doc_synthetic", "title": "Synthetic Alpha"}]
    history = [{"role": "user", "content": "What is the method in Synthetic Alpha?"},
               {"role": "assistant", "content": "Synthetic Alpha uses Method A."}]
    messages = rewrite_messages(config.prompts["rewrite"], "What training data does it use?", history, documents)
    # Same transport and credentials as generation; independently resolved model.
    with real_client(LLMClient) as client:
        client.model = settings.rewrite_model
        client.STAGE = "rewrite"
        result = client.complete(messages, temperature=0, max_output_tokens=200)
    assert_usage(result)
    question, ids, changed = validate_rewrite(result.text, "What training data does it use?", documents)
    assert question.strip() and changed
    assert ids == ["doc_synthetic"]
    assert "Synthetic Alpha" in question
    assert result.usage
