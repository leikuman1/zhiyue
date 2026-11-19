"""Explicit offline provider doubles. These establish reproducibility, not quality."""
import json
import math
import re

from app.providers.types import EmbedResult, LLMChunk, LLMResult, RerankResult

MARKER = re.compile(r'probe(?:acl|neurips|ieee)(\d{2})p(\d{2})n\d{3}')


class Client:
    def __init__(self, model, dim=3):
        self.model,self.dim = model,dim
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()
    def close(self):
        pass
    def embed(self,texts):
        vectors = []
        for text in texts:
            match = MARKER.search(text)
            doc,page = map(int,match.groups()) if match else (0,0)
            basis = [math.cos(doc*.5),math.sin(doc*.5),page*.06]
            vectors.append((basis+[0.] * self.dim)[:self.dim])
        return EmbedResult(vectors,self.model,{'total_tokens':len(texts)*7})
    def rerank(self,query,docs,top_k):
        markers = {m[0] for m in MARKER.finditer(query)}
        ranked = sorted([(i,.9 if any(m in text for m in markers) else .02-i*.000001)
                         for i,text in enumerate(docs)],key=lambda r:(-r[1],r[0]))
        return RerankResult(ranked[:top_k],self.model,{'input_tokens':len(docs)*3})
    def complete(self,messages,**params):
        payload = json.loads(messages[-1]['content'])
        stage = getattr(self,'STAGE',None)
        if stage == 'rewrite':
            text = {'standalone_question':payload['question'],'referenced_document_ids':[], 'changed':False}
        elif stage == 'plan':
            # The M7 mock remains a baseline smoke run. Dedicated M6 doubles
            # exercise planning, per-cell coverage and comparison generation.
            text = {'is_comparison': False}
        elif stage == 'sufficiency':
            matches = {m[0] for m in MARKER.finditer(payload['question'])}
            ok = any(m in payload['evidence'] for m in matches) and not any(
                field in payload['question'].lower() for field in ('license','energy consumption','training dataset size'))
            text = {'verdict':'sufficient' if ok else 'insufficient',
                'covered':['observation'] if ok else [],'missing':[] if ok else ['requested fact'],
                'supporting_cite_ids':[1] if ok else []}
        else:
            answer = payload.get('answer','').casefold()
            def grade(point):
                return {'verdict':'yes' if str(point).casefold() in answer else 'no',
                        'reason':'Deterministic substring double; not a human or semantic judgment.'}
            text = {'key_points':[grade(p) for p in payload['key_points']],
                'cells':[dict(document=cell['document'],dimension=cell['dimension'],
                              **grade(cell['reference'] if cell['reference'] is not None else 'not found'))
                         for cell in payload.get('cells',[])]}
        return LLMResult(json.dumps(text),self.model,{'input_tokens':20,'output_tokens':30})
    def stream(self,messages,**params):
        context = messages[-1]['content']
        blocks = re.findall(r'\[(\d+)\] 论文：(.*?)(?=\n\n\[\d+\] 论文：|\Z)',context,re.S)
        lines = []
        for cite,block in blocks:
            observations = re.findall(r'probe(?:acl|neurips|ieee)\d{2}p\d{2}n\d{3} records[^.]*\.',block)
            if observations:
                lines.append(observations[0]+' ['+cite+']')
        yield LLMChunk('\n'.join(lines) or 'Not found.',self.model)
        yield LLMChunk('',self.model,{'input_tokens':50,'output_tokens':30},is_final=True)


class Providers:
    def __init__(self,dim):
        self.dim = dim
    def embedding(self,config):
        return Client(config['model'],self.dim)
    def rerank(self,config):
        return Client(config['model'])
    def llm(self,config):
        return Client(config['model'])
