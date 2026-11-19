"""Report direction, missing ratings and gate calibration failure boundaries."""
from copy import deepcopy
import pytest

from app.core.config import ConfigSnapshot
from app.evaluation.reports import calibrate,compare


def example():
    config = {'retrieval':{'rerank':{'model':'ranker','enabled':True}},
              'refusal':{'rerank_score_threshold':.1}}
    def row(name,answerable,score):
        return {'case_id':name,'qa_record_id':name+'-qa','answerable':answerable,
            'scores':{'coverage':.5,'answerable_false_refusal_rate':None if not answerable else 0,
                      'refusal_rate':0,'no_citation_rate':0},
            'record':{'config':config,'reranked':[{'score':score}], 'degraded':[], 'error':None}}
    return {'id':'run-one','config_id':'cfg-source','cases_hash':'a'*64,
            'judge_config':{'model':'judge'},'summary':{'corpus_kind':'synthetic'},
            'results':[row('case_yes',True,.8),row('case_no',False,.1)]}


def test_compare_tracks_directions_and_missing_scores():
    first = example()
    second = deepcopy(first)
    second['id'] = 'run-two'
    second['results'][0]['scores']['coverage'] = 1
    second['results'][1]['scores']['no_citation_rate'] = 1
    delta = compare(first,second)
    assert [r['trend'] for r in delta['cases']] == ['improved','worsened']
    assert delta['cases'][0]['before_scores']['coverage'] == .5
    second['results'][0]['scores']['coverage'] = None
    assert 'coverage' not in compare(first,second)['cases'][0]['delta']
    second['results'].pop()
    with pytest.raises(ValueError,match='sets'):
        compare(first,second)


def test_refusal_alone_has_no_global_quality_direction():
    first = example()
    second = deepcopy(first)
    second['results'][1]['scores']['refusal_rate'] = 1
    assert compare(first,second)['cases'][1]['trend'] == 'unchanged'
    second['results'][0]['scores']['answerable_false_refusal_rate'] = 1
    assert compare(first,second)['cases'][0]['trend'] == 'worsened'


def test_calibration_uses_new_snapshot_and_excludes_failed_rerank():
    source = example()
    config = deepcopy(source['results'][0]['record']['config'])
    snapshot = ConfigSnapshot('cfg-source',config,{'answer':'prompt'})
    proposal,evidence = calibrate(source,snapshot)
    assert .1 < proposal.content['refusal']['rerank_score_threshold'] <= .8
    assert evidence['selected']['balanced_error'] == 0
    assert snapshot.content['refusal']['rerank_score_threshold'] == .1
    source['results'][1]['record']['degraded'] = ['rerank_failed']
    with pytest.raises(ValueError,match='answerable and unanswerable'):
        calibrate(source,snapshot)
    with pytest.raises(ValueError,match='snapshot'):
        calibrate(source,ConfigSnapshot('cfg-wrong',config,{}))
