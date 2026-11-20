"""Executable M7 acceptance workflows. Synthetic oracles are not human review."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from time import perf_counter

import pytest

from app.core.config import ConfigSnapshot,load_config
from app.core.settings import ROOT,Settings
from app.evaluation import corpus, judge
from app.evaluation.mock import Client,Providers
from app.evaluation.reports import calibrate,compare,score_review
from app.evaluation.runner import run
from app.ingest.service import LocalFileStore
from test_ingest_api import api  # noqa: F401


def snapshot_with(snapshot,change):
    content = deepcopy(snapshot.content)
    change(content)
    canonical = json.dumps({'config':content,'prompts':snapshot.prompts},sort_keys=True,
                           ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return ConfigSnapshot('cfg_'+hashlib.sha256(canonical.encode()).hexdigest(),content,snapshot.prompts)


@pytest.fixture
def evaluation(api,tmp_path):
    _,_,_,connect,_ = api
    manifest = corpus.prepare(tmp_path/'corpus')
    settings = replace(Settings.from_env(),embedding_dim=3,embedding_model='mock-embedding',
        rerank_model='mock-rerank',llm_model='mock-generation',rewrite_model='mock-rewrite',sufficiency_model='mock-sufficiency')
    snapshot = load_config(ROOT/'configs/default.yaml',settings=settings)
    judge_config = {'model':'mock-judge','prompt_version':'judge-v1','temperature':0,
                    'max_output_tokens':3000,'prompt':'Return structured judgments.','hash':'a'*64}
    def execute(selected=snapshot, *, no_judge=False):
        return run(connect,selected,manifest_path=manifest,
                   judge_config=None if no_judge else judge_config,
                   clients=Providers(3),judge_client=None if no_judge else Client('mock-judge'),
                   reports_dir=tmp_path/'reports',store=LocalFileStore(tmp_path/'files'),
                   no_judge=no_judge)
    return execute,snapshot,connect,tmp_path


def test_m7_acceptance_full_repeat_compare_review_calibrate(evaluation):
    execute,snapshot,connect,tmp_path = evaluation
    start = perf_counter()
    first,second = execute(),execute()
    assert len(first['results']) == len(second['results']) == 30
    assert perf_counter()-start < 900
    assert first['summary']['within_15_minutes']
    assert first['config_id'] == second['config_id'] and first['git_commit'] == second['git_commit']
    for name in ('recall_at_30','hit_at_6','mrr'):
        assert first['summary']['scores'][name] == second['summary']['scores'][name]
    assert abs(first['summary']['scores']['coverage']-second['summary']['scores']['coverage']) <= .03
    assert not any(r['error'] for r in first['results'])
    assert first['summary']['human_review']['status'] == 'pending'
    assert first['summary']['corpus_kind'] == 'synthetic'
    reports = tmp_path/'reports'
    assert (reports/f'run_{first["id"]}.md').exists()
    saved = json.loads((reports/f'run_{second["id"]}.json').read_text(encoding='utf-8'))
    assert len(saved['comparison']['cases']) == 30
    changed = snapshot_with(snapshot,lambda c:c['retrieval']['rerank'].update(top_k=1))
    third = execute(changed)
    assert third['config_id'] != first['config_id']
    comparison = compare(second,third)
    assert len(comparison['cases']) == 30
    assert all('trend' in row and 'delta' in row for row in comparison['cases'])
    review = json.loads((reports/f'run_{first["id"]}.review.json').read_text(encoding='utf-8'))
    with pytest.raises(ValueError,match='Human'):
        score_review(first,review)
    # Simulate entered ratings to test the review workflow, not claim human approval.
    for index,row in enumerate(review['reviews']):
        row['agrees'] = index < 8
    assert score_review(first,review)['reliable']
    review['reviews'][7]['agrees'] = False
    assert not score_review(first,review)['reliable']
    proposed,evidence = calibrate(first,snapshot)
    assert proposed.id != snapshot.id
    assert evidence['status'] == 'synthetic_only'
    assert evidence['selected']['balanced_error'] <= .5
    with connect() as conn:
        proposed.save(conn)
        assert conn.execute('SELECT count(*) AS n FROM eval_run WHERE finished_at IS NOT NULL').fetchone()['n'] == 3
        assert conn.execute('SELECT count(*) AS n FROM eval_case').fetchone()['n'] == 30
        record_ids = [r['qa_record_id'] for r in first['results']]
        assert len(conn.execute('SELECT id FROM qa_record WHERE id::text=ANY(%s)',(record_ids,)).fetchall()) == 30
        assert conn.execute('SELECT id FROM config WHERE id=%s',(proposed.id,)).fetchone()
    # Hash mismatch is rejected before creating another evaluation KB.
    original = first['cases_hash']
    different = deepcopy(second)
    different['cases_hash'] = 'f'*64 if original != 'f'*64 else 'e'*64
    with pytest.raises(ValueError,match='cases_hash'):
        compare(first,different)


def test_review_rejects_tampered_or_duplicate_rows(evaluation):
    execute,_,_,tmp_path = evaluation
    result = execute()
    review = json.loads((tmp_path/'reports'/f'run_{result["id"]}.review.json').read_text(encoding='utf-8'))
    for row in review['reviews']:
        row['agrees'] = True
    review['reviews'][0]['model_judgment'] = {'key_points':[],'cells':[]}
    with pytest.raises(ValueError,match='altered'):
        score_review(result,review)


def test_no_judge_persists_unscored_metrics_without_model_or_review(evaluation, monkeypatch):
    execute, snapshot, connect, tmp_path = evaluation
    monkeypatch.delenv('JUDGE_MODEL', raising=False)

    def unexpected_judge(*args, **kwargs):
        pytest.fail('No-judge mode must bypass the judge configuration and client')

    monkeypatch.setattr(judge, 'load_judge', unexpected_judge)
    monkeypatch.setattr(judge, '_validate_config', unexpected_judge)
    monkeypatch.setattr(judge, 'judge_case', unexpected_judge)
    monkeypatch.setattr(judge.LLMClient, 'from_env', unexpected_judge)
    result = execute(no_judge=True)
    assert result['judge_config'] == {'status': 'skipped'}
    assert result['summary']['judge_skipped_cases'] == 30
    assert result['summary']['judge_failed_cases'] == result['summary']['failed_cases'] == 0
    assert result['summary']['human_review'] == {'status': 'skipped', 'sample_ids': []}
    assert result['summary']['score_counts']['recall_at_30'] == 24
    for metric in ('coverage', 'cell_accuracy'):
        assert result['summary']['scores'][metric] is None
        assert result['summary']['score_counts'][metric] == 0
        assert all(row['scores'][metric] is None for row in result['results'])
    assert all(row['judgment'] is None and row['qa_record_id'] for row in result['results'])
    reports = tmp_path / 'reports'
    report = reports / f'run_{result["id"]}'
    with connect() as conn:
        saved = conn.execute('SELECT judge_config, summary FROM eval_run WHERE id=%s',
                             (result['id'],)).fetchone()
    assert saved['judge_config'] == result['judge_config']
    assert saved['summary']['score_counts']['coverage'] == 0
    assert 'skipped' in report.with_suffix('.md').read_text(encoding='utf-8')
    assert not report.with_suffix('.review.json').exists()
    with pytest.raises(ValueError, match='skipped'):
        score_review(result, {})
    assert calibrate(result, snapshot)[1]['eligible'] == 30
