"""Optional independent judge connectivity; never substitutes for human review."""
import os
import pytest

from app.core.settings import ROOT,Settings
from app.evaluation.judge import judge_case,load_judge
from app.providers import LLMClient
from test_smoke import real_client


@pytest.mark.smoke
def test_real_independent_judge():
    # Load credentials through the shared smoke boundary, with bounded timeout/no retry.
    with real_client(LLMClient) as client:
        model = os.getenv('JUDGE_MODEL', '').strip()
        generation_model = Settings.from_env().llm_model
        if not model or model.casefold() == generation_model.strip().casefold():
            pytest.skip('No independent JUDGE_MODEL configured; independent judge smoke skipped')
        config = load_judge(ROOT/'eval/judge.yaml', generation_model)
        client.model = config['model']
        result = judge_case({'question':'How many samples?', 'key_points':['The dataset has 1200 samples.'],
                             'compare_matrix':None},'The dataset has 1200 samples.',config,client)
    assert result['key_points'][0]['verdict'] == 'yes'
    assert result['cells'] == []
