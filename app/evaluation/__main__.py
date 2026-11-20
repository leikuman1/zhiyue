"""uv run python -m app.evaluation --help"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
import yaml

from app.core.config import ConfigSnapshot,load_config
from app.core.settings import ROOT,Settings
from app.evaluation import corpus,judge
from app.evaluation.reports import calibrate,compare,dump,score_review,write_report
from app.evaluation.runner import json_data,run


def main():
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description='M7 evaluation, reports, review and threshold calibration')
    sub = parser.add_subparsers(dest='command',required=True)
    prepare = sub.add_parser('prepare',help='generate M2 synthetic corpus, never download papers')
    prepare.add_argument('--directory',type=Path)
    execute = sub.add_parser('run')
    execute.add_argument('--config',type=Path,default=ROOT/'configs/default.yaml')
    execute.add_argument('--cases',type=Path,default=ROOT/'eval/cases.jsonl')
    execute.add_argument('--manifest',type=Path,default=ROOT/'eval/corpus.json')
    execute.add_argument('--judge',type=Path,default=ROOT/'eval/judge.yaml')
    execute.add_argument('--reports',type=Path,default=ROOT/'eval/reports')
    execute.add_argument('--mock',action='store_true',help='explicit deterministic synthetic regression, no external API')
    execute.add_argument('--no-judge',action='store_true',help='skip model scoring without changing ingestion or QA')
    for name in ('compare','review','calibrate'):
        command = sub.add_parser(name)
        command.add_argument('run_id')
        if name == 'compare':
            command.add_argument('other_run_id')
        elif name == 'review':
            command.add_argument('review_file',type=Path)
        elif name == 'calibrate':
            command.add_argument('--also-run',action='append',default=[],metavar='RUN_ID',
                                 help='require the threshold to meet the false-refusal limit in this run too')
        command.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(corpus.prepare(args.directory))
        return
    def connect():
        return psycopg.connect(settings.database_url,autocommit=True,row_factory=dict_row,connect_timeout=10)
    if args.command == 'run':
        if args.mock:
            settings = replace(settings,embedding_model='mock-embedding',rerank_model='mock-rerank',
                               llm_model='mock-generation',rewrite_model='mock-rewrite',sufficiency_model='mock-sufficiency')
        snapshot = load_config(args.config,settings=settings)
        clients = judge_client = config = None
        if args.mock:
            from app.evaluation.mock import Providers
            clients = Providers(settings.embedding_dim)
        if args.mock and not args.no_judge:
            from app.evaluation.mock import Client
            judge_client = Client('mock-judge')
            # Keep actual prompt text/version in hash while making model provenance explicit.
            import hashlib
            from app.core.config import normalize
            config = yaml.safe_load(args.judge.read_text(encoding='utf-8'))
            config['model'] = 'mock-judge'
            canonical = json.dumps(normalize(config),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
            config['hash'] = hashlib.sha256(canonical.encode()).hexdigest()
        elif not args.no_judge:
            config = judge.load_judge(args.judge,snapshot.content['generation']['model'])
        if args.manifest == ROOT/'eval/corpus.json' and not (ROOT/'eval/corpus').exists():
            corpus.prepare()
        result = run(connect,snapshot,manifest_path=args.manifest,cases_path=args.cases,
                     judge_config=config,clients=clients,judge_client=judge_client,reports_dir=args.reports,
                     no_judge=args.no_judge)
        print('run_'+result['id'])
        return
    def get_run(value):
        value = UUID(value.removeprefix('run_'))
        with connect() as conn:
            row = conn.execute('SELECT * FROM eval_run WHERE id=%s',(value,)).fetchone()
            if not row or row['finished_at'] is None:
                raise ValueError('Completed eval_run not found')
            config = conn.execute('SELECT * FROM config WHERE id=%s',(row['config_id'],)).fetchone()
        data = json_data(row)
        data['config'] = config['content']
        return data,ConfigSnapshot(config['id'],config['content'],config['prompts'])
    result,snapshot = get_run(args.run_id)
    if args.command == 'compare':
        other,_ = get_run(args.other_run_id)
        comparison = compare(result,other)
        dump(args.output,comparison)
        args.output.with_suffix('.md').write_text('# M7 逐题对比\n\n```json\n'+json.dumps(comparison,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')
    elif args.command == 'review':
        review = json.loads(args.review_file.read_text(encoding='utf-8'))
        rating = score_review(result,review)
        result['summary']['human_review'] = rating
        with connect() as conn:
            conn.execute('UPDATE eval_run SET summary=%s WHERE id=%s',(Jsonb(result['summary']),UUID(result['id'])))
        write_report(result,args.output.parent)
        dump(args.output,rating)
    elif args.command == 'calibrate':
        additional = [get_run(run_id)[0] for run_id in args.also_run]
        proposal,evidence = calibrate(result,snapshot,additional_runs=additional)
        # A new YAML file plus immutable DB snapshot. No existing business config is changed.
        evidence_path = args.output.with_suffix('.calibration.json')
        if args.output.exists() or evidence_path.exists():
            raise ValueError('Calibration output already exists; choose a new path')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(yaml.safe_dump(proposal.content,allow_unicode=True,sort_keys=False),encoding='utf-8')
        with connect() as conn:
            proposal.save(conn)
        dump(evidence_path,dict(evidence,config_id=proposal.id))
        print(proposal.id)


if __name__ == '__main__':
    main()
