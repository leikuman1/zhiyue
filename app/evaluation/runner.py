"""Run the existing ingestion/QA chain in a fresh, isolated evaluation KB."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

from psycopg.types.json import Jsonb

from app.core.ids import new_id
from app.core.settings import ROOT
from app.ingest.service import LocalFileStore, UploadLimits, ingest_one
from app.qa.service import Question, validate_config
from app.worker import Worker
from app.evaluation import corpus, judge, metrics


def json_data(value):
    return json.loads(json.dumps(value, default=str, ensure_ascii=False, allow_nan=False))


class EvaluationWorker(Worker):
    """Only claim this run's tasks; never consume another KB's pending uploads."""
    def __init__(self, connect, task_ids, **kwargs):
        super().__init__(connect, **kwargs)
        self.task_ids = task_ids

    def _claim(self):
        with self._connection() as conn:
            return conn.execute("""UPDATE task SET status='running',locked_by=%s,
                locked_at=clock_timestamp(),attempts=attempts+1,updated_at=clock_timestamp(),
                finished_at=NULL,step_timings='{}' WHERE id=(
                SELECT id FROM task WHERE id=ANY(%s) AND status='pending'
                AND next_run_at<=clock_timestamp() AND attempts<max_attempts
                ORDER BY next_run_at,id FOR UPDATE SKIP LOCKED LIMIT 1)
                RETURNING *, (SELECT config_id FROM document_version
                WHERE id=task.target_id) AS config_id""",
                (self.worker_id + ':' + str(new_id()), self.task_ids)).fetchone()


def _map_case(case, documents):
    result = deepcopy(case)
    result['scope_document_ids'] = [documents[i] for i in case['scope_document_ids']]
    for evidence in result['gold_evidence']:
        evidence['document_id'] = documents[evidence['document_id']]
    # Matrix aliases are stable paper labels for judge/report, not database keys.
    return result


def _save_case(conn, case):
    conn.execute("""INSERT INTO eval_case(id,type,turns,question,scope_document_ids,
        answerable,gold_evidence,key_points,compare_matrix,notes)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(id) DO UPDATE SET
        type=EXCLUDED.type,turns=EXCLUDED.turns,question=EXCLUDED.question,
        scope_document_ids=EXCLUDED.scope_document_ids,answerable=EXCLUDED.answerable,
        gold_evidence=EXCLUDED.gold_evidence,key_points=EXCLUDED.key_points,
        compare_matrix=EXCLUDED.compare_matrix,notes=EXCLUDED.notes""",
        (case['id'], case['type'], Jsonb(case['turns']), case['question'],
         case['scope_document_ids'], case['answerable'], Jsonb(case['gold_evidence']),
         Jsonb(case['key_points']), Jsonb(case['compare_matrix']), case['notes']))


def run(connect, snapshot, *, manifest_path=ROOT/'eval/corpus.json',
        cases_path=ROOT/'eval/cases.jsonl', judge_config=None, clients=None,
        judge_client=None, reports_dir=ROOT/'eval/reports', store=None, no_judge=False):
    from app.api.qa import Providers
    clients = clients or Providers()
    if no_judge:
        judge_config = {'status': 'skipped'}
    else:
        generation_model = snapshot.content['generation']['model']
        judge_config = judge_config or judge.load_judge(ROOT/'eval/judge.yaml', generation_model)
        judge._validate_config(judge_config)
        if judge_config['model'].casefold() == generation_model.casefold():
            if not judge_config.get('independence_waived') and not judge._allow_same_model():
                raise ValueError('Judge model must differ from generation model')
            judge_config = {**judge_config, 'independence_waived': True}
    # Fail before writing any business data on corrupt corpus or invalid samples.
    papers, cases = corpus.validate(Path(manifest_path), Path(cases_path))
    cases_hash = hashlib.sha256(Path(cases_path).read_bytes()).hexdigest()
    run_id, kb_id = new_id(), new_id()
    started = datetime.now(timezone.utc)
    clock = perf_counter()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip())
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    with connect() as conn:
        snapshot.save(conn)
        previous = conn.execute('SELECT * FROM eval_run WHERE finished_at IS NOT NULL ORDER BY started_at DESC,id DESC LIMIT 1').fetchone()
        conn.execute('INSERT INTO knowledge_base(id,name,description) VALUES (%s,%s,%s)',
                     (kb_id, 'kb_eval', f'M7 isolated rebuild for run_{run_id}'))
        conn.execute('INSERT INTO eval_run(id,config_id,git_commit,cases_hash,judge_config,started_at) VALUES (%s,%s,%s,%s,%s,%s)',
                     (run_id,snapshot.id,commit,cases_hash,Jsonb(judge_config),started))
    documents, task_ids = {}, []
    store = store or LocalFileStore()
    for paper in papers:
        path = Path(manifest_path).parent / paper['path']
        with path.open('rb') as stream, connect() as conn:
            uploaded, _ = ingest_one(conn,kb_id,stream,snapshot,store,UploadLimits(),title=paper['title'])
        documents[paper['id']] = str(uploaded['document_id'])
        task_ids.append(uploaded['task_id'])
    worker = EvaluationWorker(connect, task_ids,
        embedding_factory=lambda content: clients.embedding(content['embedding']))
    while worker.run_once():
        pass
    with connect() as conn:
        tasks = conn.execute('SELECT status FROM task WHERE id=ANY(%s)', (task_ids,)).fetchall()
        if len(tasks) != len(papers) or any(t['status'] != 'succeeded' for t in tasks):
            raise RuntimeError('Evaluation ingestion failed; inspect this run KB tasks')
        chunks = {str(row['id']): json_data(row) for row in conn.execute('SELECT * FROM chunk WHERE kb_id=%s',(kb_id,)).fetchall()}
    results = []
    for original in cases:
        case = _map_case(original, documents)
        with connect() as conn:
            _save_case(conn,case)
            scope = {'document_ids':case['scope_document_ids']}
            session = conn.execute('INSERT INTO session(id,kb_id,scope) VALUES (%s,%s,%s) RETURNING *',
                                   (new_id(),kb_id,Jsonb(scope))).fetchone()
        record = None
        for question in [*case['turns'],case['question']]:
            with connect() as conn:
                validate_config(conn,kb_id,snapshot)
                qa = Question(conn,session,question,scope,snapshot,str(new_id()),clients,explicit_scope=bool(case['scope_document_ids']))
                turn_started = perf_counter()
                first_delta_ms = None
                for event, _ in qa.events():
                    if event == 'delta' and first_delta_ms is None:
                        first_delta_ms = (perf_counter() - turn_started) * 1000
                record = json_data(conn.execute('SELECT * FROM qa_record WHERE id=%s',(qa.id,)).fetchone())
        record['config'] = snapshot.content
        error = None
        judgment = None
        if not no_judge:
            try:
                judge_case = dict(original, document_titles={p['id']:p['title'] for p in papers})
                judgment = judge.judge_case(judge_case,record.get('answer') or '',judge_config,client=judge_client)
            except Exception:
                # Provider payloads/errors may include model input; never persist exception text.
                error = 'judge_failed'
        scores = metrics.score_case(case,record,chunks,judgment or {})
        results.append({'case_id':case['id'],'type':case['type'],'answerable':case['answerable'],
            'case':original,'qa_record_id':record['id'],'record':record,'judgment':judgment,
            'scores':scores,'first_delta_ms':first_delta_ms,'error':error or record.get('error')})
    summary = metrics.aggregate(results)
    human_review = {'status': 'skipped', 'sample_ids': []} if no_judge else {
        'status': 'pending', 'sample_ids': random.SystemRandom().sample([r['case_id'] for r in results], 10),
    }
    summary.update({'failed_cases':sum(bool(r['error']) for r in results),
        'judge_failed_cases':sum(r['error']=='judge_failed' for r in results),
        'judge_skipped_cases':len(results) if no_judge else 0,
        'duration_seconds':perf_counter()-clock,'within_15_minutes':perf_counter()-clock < 900,
        'kb_id':str(kb_id),'corpus_kind':manifest['kind'],'code_dirty':dirty,
        'corpus_hashes':{p['id']:p['file_hash'] for p in papers},
        'human_review':human_review})
    run_data = json_data({'id':str(run_id),'config_id':snapshot.id,'git_commit':commit,'cases_hash':cases_hash,
        'judge_config':judge_config,'started_at':started,'finished_at':datetime.now(timezone.utc),
        'results':results,'summary':summary,'config':snapshot.content})
    with connect() as conn:
        conn.execute('UPDATE eval_run SET finished_at=%s,results=%s,summary=%s WHERE id=%s',
                     (run_data['finished_at'],Jsonb(results),Jsonb(summary),run_id))
    from app.evaluation.reports import write_report
    write_report(run_data, Path(reports_dir), previous=json_data(previous) if previous else None)
    return run_data
