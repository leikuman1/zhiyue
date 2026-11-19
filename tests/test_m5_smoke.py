"""Optional real sufficiency smoke, skipped when LLM_API_KEY is missing.

Uses the existing bounded/no-retry provider smoke transport and the production
sufficiency prompt/config. Three tiny synthetic cases check protocol connectivity;
they do not establish real-paper refusal or partial-answer quality thresholds.
"""
import json

import pytest

from app.core.config import load_config
from app.core.settings import ROOT, Settings
from app.providers import LLMClient
from test_smoke import assert_usage, real_client

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("question,expected", [
    ("What training dataset size does Synthetic Alpha report?", "sufficient"),
    ("What training dataset size and source code license does Synthetic Alpha report?", "partial"),
    ("What source code license does Synthetic Alpha report?", "insufficient"),
])
def test_real_sufficiency_complete(question, expected):
    # real_client loads .env and skips on the same credential boundary as the
    # existing smoke suite; missing credentials must never skip DB regressions.
    with real_client(LLMClient) as client:
        config = load_config(ROOT / "configs/default.yaml", settings=Settings.from_env())
        sufficiency = config.content["sufficiency"]
        client.model = sufficiency["model"]
        client.STAGE = "sufficiency"
        evidence = ("[1] 论文：Synthetic Alpha\n章节：3 Training　页码：2-2\n"
                    "The training dataset contains exactly 1200 samples. "
                    "This excerpt contains no information about a source code license.")
        messages = [{"role": "system", "content": config.prompts["sufficiency"]},
                    {"role": "user", "content": json.dumps({"question": question, "evidence": evidence})}]
        assert sufficiency["temperature"] == 0
        assert sufficiency["max_output_tokens"] == 512
        result = client.complete(messages, temperature=sufficiency["temperature"],
                                 max_output_tokens=sufficiency["max_output_tokens"])
    assert_usage(result)
    assert result.usage and result.finish_reason
    value = json.loads(result.text)
    assert isinstance(value, dict)
    assert value["verdict"] == expected
    for key in ("covered", "missing"):
        assert isinstance(value[key], list)
        assert all(isinstance(item, str) for item in value[key])
    ids = value["supporting_cite_ids"]
    assert isinstance(ids, list)
    assert all(type(cite_id) is int and 1 <= cite_id <= 1 for cite_id in ids)
    if expected in {"sufficient", "partial"}:
        assert value["covered"] and ids == [1]
    if expected in {"partial", "insufficient"}:
        assert value["missing"]
