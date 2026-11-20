"""Aggregate M7 comparisons from completed runs in the local database.

uv run python -I eval/real/check_quality.py run_<first> run_<second> [--threshold '0.67']
The JSON includes provenance and counts, without question, passage, or answer text.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.core.settings import Settings
from app.evaluation.metrics import percentile


RANK_METRICS = ('recall_at_30', 'hit_at_6', 'mrr')


def load_run(conn, value):
    run_id = UUID(value.removeprefix('run_'))
    run = conn.execute('''SELECT r.id, r.config_id, r.git_commit, r.cases_hash, r.results, r.summary,
                                 c.content AS config
                          FROM eval_run r JOIN config c ON r.config_id=c.id
                          WHERE r.id=%s AND r.finished_at IS NOT NULL''', (run_id,)).fetchone()
    if run is None or run['summary']['corpus_kind'] != 'real':
        raise ValueError('Expected a completed real M7 run')
    kb_id = run['summary']['kb_id']
    chunks = conn.execute('''SELECT c.id, c.document_id, c.version_id, v.file_hash, c.seq,
                                    c.page_start, c.page_end, c.text_hash
                             FROM chunk c JOIN document_version v ON c.version_id=v.id
                             WHERE c.kb_id=%s''', (kb_id,)).fetchall()
    run['chunks'] = {str(row['id']): row for row in chunks}
    return run


def subset(run):
    ordinary = [row for row in run['results'] if row['type'] in ('fact', 'locate', 'multi_turn')]
    comparisons = [row for row in run['results'] if row['type'] == 'compare']
    if len(ordinary) != 18 or len(comparisons) < 2:
        raise ValueError('Expected the fixed M7 suite with its 20-case M3 subset')
    return ordinary + comparisons[:2]


def aggregate_run(run):
    rows = subset(run)
    counts = Counter({key: 0 for key in ('answers_with_evidence', 'hit_at_6', 'scoped_rows',
        'scope_violations', 'citations_checked', 'citation_metadata_mismatches')})
    for row in rows:
        rec = row['record']
        citations = [c for c in rec['citations'] if c.get('role', 'evidence') == 'evidence']
        counts['answers_with_evidence'] += bool(citations and not rec['refused'] and not rec['error'])
        counts['hit_at_6'] += int(row['scores']['hit_at_6'] or 0)
        scope = set(rec['scope']['document_ids'])
        if len(scope) == 1:
            counts['scoped_rows'] += 1
            counts['scope_violations'] += any(str(run['chunks'][hit['chunk_id']]['document_id']) not in scope
                                             for hit in rec['retrieved'])
        for cite in citations:
            counts['citations_checked'] += 1
            chunk = run['chunks'].get(cite['chunk_id'])
            counts['citation_metadata_mismatches'] += chunk is None or any(
                str(chunk[key]) != str(cite[key]) for key in ('version_id', 'page_start', 'page_end'))
    summary = run['summary']
    first_delta = [row['first_delta_ms'] for row in rows if row['first_delta_ms'] is not None]
    return {'run_id': str(run['id']), 'config_id': run['config_id'], 'git_commit': run['git_commit'],
            'chunk_count': len(run['chunks']), 'duration_seconds': summary['duration_seconds'],
            'score_means': summary['scores'], 'score_counts': summary['score_counts'],
            'failed_cases': summary['failed_cases'], 'judge_skipped_cases': summary.get('judge_skipped_cases', 0),
            'm3_subset': {'case_count': len(rows), **counts,
                          'first_delta_ms': {'count': len(first_delta), 'p50': percentile(first_delta, .5),
                                             'p95': percentile(first_delta, .95),
                                             'under_3000_ms': sum(t < 3000 for t in first_delta)}}}


def stable_rank(run, row, stage):
    pairs = {}
    for hit in row['record'][stage]:
        chunk = run['chunks'][hit['chunk_id']]
        key = tuple(chunk[field] for field in ('file_hash', 'seq', 'page_start', 'page_end', 'text_hash'))
        pairs[key] = hit['score']
    return pairs


def compare_runs(first, second):
    if first['cases_hash'] != second['cases_hash'] or (
        first['summary']['corpus_hashes'] != second['summary']['corpus_hashes']
    ):
        raise ValueError('Comparison requires identical samples and corpus')
    left_rows = {row['case_id']: row for row in first['results']}
    right_rows = {row['case_id']: row for row in second['results']}
    if left_rows.keys() != right_rows.keys():
        raise ValueError('Completed runs contain different case sets')
    paired = [(row, right_rows[case_id]) for case_id, row in left_rows.items()]
    output = {'case_count': len(paired), 'same_config': first['config_id'] == second['config_id'],
              'metric_changes': {key: sum(a['scores'][key] != b['scores'][key] for a, b in paired)
                                 for key in RANK_METRICS},
              'rewrite_changes': sum(a['record']['question_rewritten'] != b['record']['question_rewritten']
                                     for a, b in paired)}
    for stage in ('retrieved', 'reranked'):
        rank_counts = Counter({'same_set': 0, 'same_order': 0, 'score_changed': 0, 'shared_candidates': 0})
        max_abs_delta = None
        for a, b in paired:
            left, right = stable_rank(first, a, stage), stable_rank(second, b, stage)
            rank_counts['same_set'] += left.keys() == right.keys()
            rank_counts['same_order'] += list(left) == list(right)
            common = left.keys() & right.keys()
            rank_counts['shared_candidates'] += len(common)
            if common:
                largest = max(abs(left[k] - right[k]) for k in common)
                rank_counts['score_changed'] += largest != 0
                max_abs_delta = largest if max_abs_delta is None else max(max_abs_delta, largest)
        output[stage] = dict(rank_counts, max_abs_score_delta=max_abs_delta)
    return output


def _newly_gated(record, threshold):
    score = record.get('rerank_max_score')
    return (score is not None and 'rerank_failed' not in record['degraded'] and score < threshold
            and record['refuse_reason'] != 'low_retrieval_score')


def replay_gate(conn, run, threshold):
    """Estimate the effect of raising the gate with each recorded chain frozen."""
    config = run['config']
    old = config['refusal']['rerank_score_threshold']
    if not math.isfinite(threshold) or (old is not None and threshold < old):
        raise ValueError('Gate replay requires a finite threshold at or above the recorded threshold')
    if any(row['record'].get('agent_trace') for row in run['results']):
        raise ValueError('Gate replay requires the ordinary M3–M5 chain')
    sessions = {}
    # Earlier turns are needed only to detect a newly gated response that could change the final rewrite.
    earlier = conn.execute('''SELECT q.id, q.session_id, q.rerank_max_score, q.degraded, q.refuse_reason
                              FROM qa_record q JOIN session s ON q.session_id=s.id WHERE s.kb_id=%s''',
                           (run['summary']['kb_id'],)).fetchall()
    for turn in earlier:
        sessions.setdefault(str(turn['session_id']), []).append(turn)
    answerable, unanswerable = (Counter(total=0, newly_gated=0, existing_refused=0,
                                      estimated_refused=0, uncertain=0) for _ in range(2))
    for row in run['results']:
        rec = row['record']
        group = answerable if row['answerable'] else unanswerable
        group['total'] += 1
        group['existing_refused'] += rec['refused']
        turn = UUID(rec['id'])
        if any(item['id'] < turn and _newly_gated(item, threshold)
               for item in sessions[rec['session_id']]):
            group['uncertain'] += 1
            continue
        gate = _newly_gated(rec, threshold)
        if rec['error'] and not gate:
            group['uncertain'] += 1
            continue
        group['newly_gated'] += gate
        group['estimated_refused'] += rec['refused'] or gate
    for group in (answerable, unanswerable):
        group['refusal_count_min'] = group['estimated_refused']
        group['refusal_count_max'] = group['estimated_refused'] + group['uncertain']
    return {'before_threshold': old, 'threshold': threshold,
            'answerable': answerable, 'unanswerable': unanswerable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first')
    parser.add_argument('second')
    parser.add_argument('--threshold', type=float, help='estimate a higher gate using frozen records')
    args = parser.parse_args()
    with psycopg.connect(Settings.from_env().database_url, row_factory=dict_row, connect_timeout=10) as conn:
        first, second = load_run(conn, args.first), load_run(conn, args.second)
        output = {'runs': [aggregate_run(r) for r in (first, second)],
                  'comparison': compare_runs(first, second)}
        if args.threshold is not None:
            output['frozen_gate_replay'] = [replay_gate(conn, r, args.threshold) for r in (first, second)]
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
