"""Independent decision checks, contiguous checksummed rows and atomic resume."""
import json
import math
from samsone_stage1 import common
from samsone_eval.storage import recover,append_line,output_lock,claim_output
from samsone356m_mesh_mmar_analysis.storage import immutable_json
from . import config,data

def logsumexp(z):
    m=max(z)
    return m+math.log(sum(math.exp(v-m) for v in z))

def validate_decision(d,row,order):
    n=len(row['choices']); z=d.get('candidate_logits',[]);p=d.get('candidate_probabilities',[])
    if len(z)!=n or len(p)!=n or not all(math.isfinite(v) for v in z+p) or sorted(order)!=list(range(n)):
        raise ValueError('invalid candidate logits/probabilities/choice order')
    normalizer=logsumexp(z); pred=max(range(n),key=z.__getitem__)
    expected=[math.exp(v-normalizer) for v in z]
    y=None if row['gold_slot'] is None else order.index(row['gold_slot'])
    if (max(abs(a-b) for a,b in zip(expected,p))>1e-10 or d.get('predicted_slot')!=pred or
        d.get('predicted_original_slot')!=order[pred] or d.get('choice_order')!=order or
        d.get('correct')!=(y is not None and pred==y) or d.get('gold_available')!=(y is not None) or
        not 0<=d.get('letter_mass',-1)<=1.00000001 or
        abs(d.get('entropy',-100)+sum(q*math.log(q) for q in p if q))>1e-9):
        raise ValueError('saved decision disagrees with independent softmax/label mapping')
    if y is None:
        if any(d.get(k) is not None for k in ('nll_choice','nll_vocab','brier','correct_rank','gold_margin')):
            raise ValueError('unavailable GT must remain unavailable')
    else:
        if (abs(d['nll_choice']-(normalizer-z[y]))>1e-9 or
            abs(d['nll_vocab']-d['nll_choice']+d['log_letter_mass'])>1e-9 or
            abs(d['brier']-sum((q-int(j==y))**2 for j,q in enumerate(p)))>1e-9 or
            d['correct_rank']!=1+sum(v>z[y] for v in z)):
            raise ValueError('NLL/Brier/rank identity differs')
    aligned=[None]*n
    for j,original in enumerate(order): aligned[original]=p[j]
    if d.get('content_aligned_probabilities')!=aligned: raise ValueError('content alignment differs')

def decorate(d,order):
    value=dict(d,choice_order=list(order),predicted_original_slot=order[d['predicted_slot']])
    aligned=[None]*len(order)
    for j,original in enumerate(order): aligned[original]=d['candidate_probabilities'][j]
    value['content_aligned_probabilities']=aligned
    return value

def validate_record(item,row):
    if (item.get('row_index')!=row['row_index'] or item.get('id')!=row['id'] or
        item.get('sample_sha256')!=config.sha(row) or item.get('record_sha256')!=config.sha({k:v for k,v in item.items() if k!='record_sha256'}) or
        set(item.get('decisions',{}))!=set(data.inventory(row))):
        raise ValueError('row identity/checksum/condition coverage differs')
    for name,d in item['decisions'].items():
        shift=int(name.split('/')[0].split('_')[1]) if name.startswith('rotation_') else 0
        n=len(row['choices']);order=list(range(shift,n))+list(range(shift))
        validate_decision(d,row,order)
        t=d.get('trajectory',{})
        expected=list(range(13,28)) if name.endswith('/full') or name.startswith('clean/attn_') else []
        if t.get('branch_layers')!=expected+list(range(28,32)) or t.get('final_norm_calls')!=1 or not t.get('coda_all_positions') or t.get('cache_slots')!=0:
            raise ValueError('branch computation trajectory differs')
    if len(item.get('views',{}))!=len(row['choices'])+1: raise ValueError('original/silence/rotation input records missing')
    json.dumps(item,allow_nan=False)

class Journal:
    def __init__(self,directory,rows):
        self.path=directory/'questions.jsonl';self.progress=directory/'progress.jsonl';self.catalog=rows
        self.rows=recover(self.path)
        if len(self.rows)>len(rows): raise ValueError('too many rows')
        for item,row in zip(self.rows,rows): validate_record(item,row)
        events=recover(self.progress)
        expected=[self.event(r) for r in self.rows]
        if events!=expected[:len(events)] or len(events)>len(expected): raise ValueError('progress conflicts with rows')
        for e in expected[len(events):]: append_line(self.progress,e)

    @staticmethod
    def event(r): return dict(row_index=r['row_index'],id=r['id'],record_sha256=r['record_sha256'])

    def append(self,item):
        item={k:v for k,v in item.items() if k!='record_sha256'};item['record_sha256']=config.sha(item)
        if len(self.rows)>=len(self.catalog): raise ValueError('journal complete')
        validate_record(item,self.catalog[len(self.rows)])
        append_line(self.path,item);self.rows.append(item);append_line(self.progress,self.event(item))

def complete(directory,variant):
    cfg=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    report=json.loads((directory/'analysis_report.json').read_text(encoding='utf-8'))
    rows=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    descriptions=json.loads((directory/'prompts.json').read_text(encoding='utf-8'))
    raw=(directory/'questions.jsonl').read_bytes()
    audit=json.loads((directory/'model_audit.json').read_text(encoding='utf-8'))
    if (cfg.get('variant')!=variant or cfg.get('checkpoint_spec')!=config.MODELS[variant] or cfg.get('protocol')!=json.loads(json.dumps(config.protocol())) or
        cfg.get('bindings',{}).get('catalog')!=config.sha(rows) or cfg['bindings'].get('prompts')!=config.sha(descriptions) or
        report.get('status')!='PASS' or report.get('identity_sha256')!=config.sha(cfg) or
        not report.get('model_state_unchanged') or not raw.endswith(b'\n') or
        config.file_sha(directory/'questions.jsonl')!=report.get('questions_sha256') or len(rows)!=config.ROWS or
        report.get('rows_completed')!=config.ROWS or audit.get('bindings')!=cfg.get('bindings')):
        raise ValueError('incomplete or mismatched scientific output')
    questions=[json.loads(line) for line in raw.splitlines()]
    if len(questions)!=len(rows): raise ValueError('all1000 required')
    for q,r in zip(questions,rows): validate_record(q,r)
    events=[json.loads(line) for line in (directory/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    if events!=[Journal.event(q) for q in questions]: raise ValueError('final progress differs from durable questions')
    if sum(len(q['decisions']) for q in questions)!=report.get('decisions_completed'): raise ValueError('total decision count differs')
    for i in (0,1,2,len(rows)-1):
        if 'native_full' not in questions[i]['views']['clean']['validation']: raise ValueError('required native reference diagnostic absent')
    return cfg,rows,descriptions,questions,report
