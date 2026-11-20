"""Portable JSON/Markdown reports, comparison, human review and threshold proposals."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from app.core.config import ConfigSnapshot, normalize


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n',encoding='utf-8')


def _deltas(before, after, prefix=''):
    result = {}
    for key in sorted(set(before) & set(after)):
        name = f'{prefix}.{key}' if prefix else key
        old,new = before[key],after[key]
        if isinstance(old,dict) and isinstance(new,dict):
            result.update(_deltas(old,new,name))
        elif type(old) in (int,float) and type(new) in (int,float):
            result[name] = new-old
    return result


def compare(before,after):
    if before['cases_hash'] != after['cases_hash']:
        raise ValueError('Cannot compare runs with different cases_hash')
    old = {r['case_id']:r for r in before['results']}
    changes = []
    for row in after['results']:
        if row['case_id'] not in old:
            raise ValueError('Case sets differ')
        delta = _deltas(old[row['case_id']]['scores'],row['scores'])
        # Refusal false positives/no_citation are lower-is-better; all other quality scores higher.
        signed = [(-v if any(x in k for x in ('false_refusal','no_citation')) else v)
                  for k,v in delta.items() if k != 'refusal_rate']
        trend = 'mixed' if any(v>0 for v in signed) and any(v<0 for v in signed) else (
            'improved' if any(v>0 for v in signed) else 'worsened' if any(v<0 for v in signed) else 'unchanged')
        changes.append({'case_id':row['case_id'],'delta':delta,'trend':trend,
                        'before_scores':old[row['case_id']]['scores'],'after_scores':row['scores'],
                        'before_qa_record_id':old[row['case_id']]['qa_record_id'],
                        'after_qa_record_id':row['qa_record_id']})
    if len(old) != len(changes):
        raise ValueError('Case sets differ')
    return {'before':before['id'],'after':after['id'],
            'judge_changed':before['judge_config'] != after['judge_config'],
            'summary_delta':_deltas(before['summary'],after['summary']), 'cases':changes}


def write_report(run, directory, previous=None):
    directory.mkdir(parents=True,exist_ok=True)
    name = 'run_'+run['id']
    comparison = None
    if previous:
        if previous['cases_hash'] == run['cases_hash']:
            comparison = compare(previous,run)
        else:
            comparison = {'unavailable':'previous run has different cases_hash'}
    artifact = dict(run,comparison=comparison)
    dump(directory/(name+'.json'),artifact)
    quality = ('recall_at_30','hit_at_6','mrr','citation_accuracy','coverage',
               'cell_accuracy','unanswerable_refusal_rate')
    failed = [r for r in run['results'] if r.get('error') or any(
        r['scores'].get(k) is not None and r['scores'][k] < 1 for k in quality)
        or (r['scores'].get('answerable_false_refusal_rate') or 0) > 0
        or r['record'].get('degraded')]
    text = [f'# M7 run_{run["id"]}', '',f'配置：`{run["config_id"]}`；代码：`{run["git_commit"]}`',
        f'样本：`{run["cases_hash"]}`；评分配置：`{run["judge_config"].get("hash", run["judge_config"].get("status", "see JSON"))}`',
        '', '语料类型：'+run['summary']['corpus_kind']+'。合成结果不证明真实论文质量；人工复核状态：'+run['summary']['human_review']['status'],
        '', '## 配置摘要', '', '```json',json.dumps(run['config'],ensure_ascii=False,indent=2),'```',
        '', '## 指标', '', '```json',json.dumps(run['summary'],ensure_ascii=False,indent=2),'```',
        '', '## 失败或未达满分样本', '']
    text += [f'- {r["case_id"]} — qa_record_id `{r["qa_record_id"]}`；{r.get("error") or r["scores"]}' for r in failed] or ['无。']
    text += ['', '## 与上次运行比较','','```json',json.dumps(comparison,ensure_ascii=False,indent=2),'```']
    (directory/(name+'.md')).write_text('\n'.join(text)+'\n',encoding='utf-8')
    if run['summary']['human_review']['status'] == 'skipped':
        return
    review = {'run_id':run['id'],'cases_hash':run['cases_hash'],'reviews':[
        {'case_id':r['case_id'],'qa_record_id':r['qa_record_id'],'question':r['case']['question'],
         'answer':r['record']['answer'],'key_points':r['case']['key_points'],
         'compare_matrix':r['case']['compare_matrix'],'model_judgment':r['judgment'],
         'agrees':None,'notes':''} for r in run['results'] if r['case_id'] in run['summary']['human_review']['sample_ids']]}
    review_path = directory/(name+'.review.json')
    if not review_path.exists():
        dump(review_path,review)


def score_review(run, review):
    if run['summary']['human_review']['status'] == 'skipped':
        raise ValueError('Model scoring was skipped for this run')
    if review.get('run_id') != run['id'] or review.get('cases_hash') != run['cases_hash']:
        raise ValueError('Review belongs to a different run')
    rows = review.get('reviews',[])
    wanted = set(run['summary']['human_review']['sample_ids'])
    if len(rows) != 10 or {r['case_id'] for r in rows} != wanted:
        raise ValueError('Exactly the ten randomly selected cases must be reviewed')
    expected = {r['case_id']:r for r in run['results']}
    for row in rows:
        source = expected[row['case_id']]
        if (row.get('qa_record_id') != source['qa_record_id'] or row.get('model_judgment') != source['judgment']
                or row.get('answer') != source['record']['answer']
                or row.get('question') != source['case']['question']
                or row.get('key_points') != source['case']['key_points']
                or row.get('compare_matrix') != source['case']['compare_matrix']):
            raise ValueError('Review model result was altered')
        if type(row.get('agrees')) is not bool:
            raise ValueError('Human must fill every agrees field with true/false')
    agreements = sum(r['agrees'] for r in rows)
    return {'status':'reviewed','agreements':agreements,'reviewed':10,
            'reliable':agreements>=8,'sample_ids':sorted(wanted)}


def _calibration_rows(run):
    rows = []
    for result in run['results']:
        record = result['record']
        if (record.get('error') or not record.get('reranked') or
            'rerank_failed' in record.get('degraded',[]) or
            not record['config']['retrieval']['rerank']['enabled']):
            continue
        maximum = record.get('rerank_max_score')
        if maximum is None:  # Older reports did not persist the score gate separately.
            maximum = max(row['score'] for row in record['reranked'])
        rows.append((float(maximum), result['answerable']))
    return rows


def _calibration_rates(rows, threshold):
    positives = sum(label for _, label in rows)
    negatives = len(rows) - positives
    false_refusal = sum(label and threshold is not None and score < threshold
                        for score, label in rows) / positives
    refusal = sum(not label and threshold is not None and score < threshold
                  for score, label in rows) / negatives
    return {'threshold': threshold, 'false_refusal_rate': false_refusal,
            'unanswerable_refusal_rate': refusal, 'missed_refusal_rate': 1 - refusal,
            'balanced_error': (false_refusal + 1 - refusal) / 2}


def calibrate(run, snapshot, *, additional_runs=()):
    """Select the highest observed score boundary with ≤10% gate false refusals in each run."""
    sources = (run, *additional_runs)
    rows_by_run = {}
    for source in sources:
        if source['config_id'] != snapshot.id:
            raise ValueError('Calibration requires runs with the evaluated config snapshot')
        if source['cases_hash'] != run['cases_hash']:
            raise ValueError('Calibration requires matching cases_hash across runs')
        if any(source['summary'].get(key) != run['summary'].get(key)
               for key in ('corpus_kind', 'corpus_hashes')):
            raise ValueError('Calibration requires matching corpus across runs')
        if source['id'] in rows_by_run:
            raise ValueError('Calibration source runs must be distinct')
        rows = _calibration_rows(source)
        if not any(label for _, label in rows) or not any(not label for _, label in rows):
            raise ValueError('Calibration requires valid answerable and unanswerable rerank scores in each run')
        rows_by_run[source['id']] = rows
    rows = [row for series in rows_by_run.values() for row in series]
    positives = sum(label for _, label in rows)
    negatives = len(rows) - positives

    def evaluate(threshold):
        rates = _calibration_rates(rows, threshold)
        if len(rows_by_run) > 1:
            rates['by_run'] = {run_id: _calibration_rates(series, threshold)
                               for run_id, series in rows_by_run.items()}
        return rates

    trials = [evaluate(threshold) for threshold in sorted({score for score, _ in rows})]
    best = next(trial for trial in reversed(trials) if all(
        rates['false_refusal_rate'] <= 0.10 for rates in trial.get('by_run', {}).values()
    ) and trial['false_refusal_rate'] <= 0.10)
    before = evaluate(snapshot.content['refusal']['rerank_score_threshold'])
    content = deepcopy(snapshot.content)
    content['refusal']['rerank_score_threshold'] = best['threshold']
    # Same canonical representation as load_config; archive creates a new immutable config.
    canonical = json.dumps({'config':normalize(content),'prompts':snapshot.prompts},sort_keys=True,
                           ensure_ascii=False,separators=(',',':'),allow_nan=False)
    proposal = ConfigSnapshot('cfg_'+hashlib.sha256(canonical.encode('utf-8')).hexdigest(),content,snapshot.prompts)
    evidence = {'source_run_id':run['id'],'source_cases_hash':run['cases_hash'],
        'rerank_model':content['retrieval']['rerank']['model'],'corpus_kind':run['summary']['corpus_kind'],
        'status':'synthetic_only' if run['summary']['corpus_kind']=='synthetic' else 'needs_validation',
        'before':before,'selected':best,'trials':trials,'eligible':len(rows),
        'eligible_answerable':positives,'eligible_unanswerable':negatives,
        'warning':'Gate-only calibration; validate the new config with a full rerun and human review.'}
    if len(rows_by_run) > 1:
        evidence['source_run_ids'] = list(rows_by_run)
        evidence['eligible_by_run'] = {
            run_id: {'answerable': sum(label for _, label in series),
                     'unanswerable': sum(not label for _, label in series)}
            for run_id, series in rows_by_run.items()
        }
    return proposal,evidence
