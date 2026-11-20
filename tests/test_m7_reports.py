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
    assert proposal.content['refusal']['rerank_score_threshold'] == .8
    assert evidence['selected']['balanced_error'] == 0
    assert snapshot.content['refusal']['rerank_score_threshold'] == .1
    source['results'][1]['record']['degraded'] = ['rerank_failed']
    with pytest.raises(ValueError,match='answerable and unanswerable'):
        calibrate(source,snapshot)
    with pytest.raises(ValueError,match='snapshot'):
        calibrate(source,ConfigSnapshot('cfg-wrong',config,{}))


def test_calibration_uses_highest_boundary_with_at_most_ten_percent_false_refusals():
    source = example()
    template = source['results'].pop(0)
    config = template['record']['config']
    for score in (.2, .7, .7, .72, .73, .74, .75, .76, .77, .8):
        row = deepcopy(template)
        row['record']['reranked'][0]['score'] = score
        source['results'].append(row)
    near_miss = deepcopy(source['results'][0])
    near_miss['record']['reranked'][0]['score'] = .71
    source['results'].append(near_miss)

    _, evidence = calibrate(source, ConfigSnapshot('cfg-source', config, {}))
    assert evidence['selected']['threshold'] == .7
    assert evidence['selected']['false_refusal_rate'] == .1
    assert evidence['selected']['unanswerable_refusal_rate'] == .5
    assert evidence['before']['false_refusal_rate'] == 0


def test_calibration_uses_worst_run_constraint_even_when_pooled_rate_passes():
    first = example()
    second = deepcopy(first)
    second['id'] = 'run-two'
    template = first['results'][0]
    for run, low_scores in ((first, [.5, .6]), (second, [])):
        run['results'] = [run['results'][1]]
        for index, score in enumerate(low_scores + [.8] * (10 - len(low_scores))):
            row = deepcopy(template)
            row['case_id'] = f'case_yes_{index}'
            row['record']['reranked'][0]['score'] = score
            run['results'].append(row)
    snapshot = ConfigSnapshot('cfg-source', template['record']['config'], {})
    _, single = calibrate(second, snapshot)
    proposal, combined = calibrate(first, snapshot, additional_runs=[second])
    assert single['selected']['threshold'] == .8
    assert proposal.content['refusal']['rerank_score_threshold'] == .6
    assert combined['source_run_ids'] == ['run-one', 'run-two']
    assert combined['eligible_by_run']['run-one'] == {'answerable': 10, 'unanswerable': 1}
    assert combined['selected']['by_run']['run-one']['false_refusal_rate'] == .1
    assert combined['selected']['by_run']['run-two']['false_refusal_rate'] == 0
    assert combined['trials'][-1]['false_refusal_rate'] == .1
    assert combined['trials'][-1]['by_run']['run-one']['false_refusal_rate'] == .2


@pytest.mark.parametrize('field, value, message', [
    ('config_id', 'other-config', 'snapshot'),
    ('cases_hash', 'other-cases', 'cases_hash'),
    ('summary', {'corpus_kind': 'synthetic', 'corpus_hashes': {'paper': 'b'}}, 'corpus'),
    ('id', 'run-one', 'distinct'),
])
def test_calibration_rejects_incompatible_second_run(field, value, message):
    first = example()
    second = dict(deepcopy(first), id='run-two')
    second[field] = value
    snapshot = ConfigSnapshot('cfg-source', first['results'][0]['record']['config'], {})
    with pytest.raises(ValueError, match=message):
        calibrate(first, snapshot, additional_runs=[second])
