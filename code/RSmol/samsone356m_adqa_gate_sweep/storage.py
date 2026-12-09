"""Fsync per question/prompt/condition; checksums and exact contiguous coverage."""
import json
import math
from samsone_stage1 import common
from samsone_eval.storage import append_line, recover, output_lock, claim_output
from . import config


def finite_tree(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('nonfinite saved value')
    if isinstance(value,dict):
        for v in value.values():finite_tree(v)
    elif isinstance(value,list):
        for v in value:finite_tree(v)


class Journal:
    def __init__(self,directory,catalog,descriptions):
        self.path=directory/'conditions.jsonl';self.catalog=catalog
        if len(catalog)!=len(descriptions):raise ValueError('prompt catalog count differs')
        self.prompt_hashes=[{p:common.sha(d[p]) for p in config.PROTOCOLS} for d in descriptions]
        self.rows=recover(self.path)
        if len(self.rows)>len(catalog)*10:raise ValueError('too many condition records')
        for i,row in enumerate(self.rows):self.validate(i,row)

    def key(self,index):
        i,sub=divmod(index,10);p,c=divmod(sub,5)
        return i,config.PROTOCOLS[p],config.CONDITIONS[c]

    def validate(self,index,record):
        i,p,c=self.key(index);sample=self.catalog[i]
        if (record.get('record_index')!=index or record.get('row_index')!=i or record.get('id')!=sample['id']
                or record.get('protocol')!=p or record.get('condition')!=c
                or record.get('prompt_sha256')!=self.prompt_hashes[i][p]
                or record.get('record_sha256')!=common.sha({k:v for k,v in record.items() if k!='record_sha256'})):
            raise ValueError('saved condition identity/order/checksum differs at '+str(index))
        finite_tree(record)
        result=record['result'];m=result['metrics'];k=len(sample['choices'])
        if (len(m['label_logits'])!=k or len(m['label_probabilities'])!=k or type(m['label_top1']) is not int
                or not 0<=m['label_top1']<k or type(m['correct_label']) is not bool
                or m['correct_label']!=(m['label_top1'] in sample['gold_slots'])
                or m['gold_group_nll']<0 or not 0<=m['gold_probability']<=1
                or result['readout']!='real_L26_32_norm_head_last_prompt'
                or (result['shared_block_calls'],result['coda_block_calls'],result['original_gate_calls'])!=(49,7,3)):
            raise ValueError('saved readout contract differs')
        if c in ('zero','one') and any(v['mean']!=(0. if c=='zero' else 1.) for v in result['gate'].values()):
            raise ValueError('endpoint gate is not exact')
        if i<12 and c=='learned' and set(result['controls'])!={'training_no_cache','cached_prefill'}:
            raise ValueError('missing preselected baseline controls')

    def completed(self,i,p):
        return {c for c in config.CONDITIONS if i*10+config.PROTOCOLS.index(p)*5+config.CONDITIONS.index(c)<len(self.rows)}

    def append(self,i,p,c,result):
        if self.key(len(self.rows))!=(i,p,c):raise ValueError('condition append must be contiguous')
        record=dict(record_index=len(self.rows),row_index=i,id=self.catalog[i]['id'],protocol=p,condition=c,
            prompt_sha256=self.prompt_hashes[i][p],result=result)
        record['record_sha256']=common.sha(record);self.validate(len(self.rows),record)
        append_line(self.path,record);self.rows.append(record)


def diagnostic_disagreements(records):
    return [dict(id=r['id'],protocol=r['protocol'],condition=r['condition'],control=name,**v)
        for r in records for name,v in r['result']['controls'].items()
        if not v['full_top1_equal'] or not v['label_top1_equal']]


def load(directory):
    binding=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    if binding.get('protocol')!=config.protocol() or binding.get('source_sha256')!=config.source_identity():
        raise ValueError('analysis source/protocol differs from extraction; preserve directory')
    catalog=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    descriptions=json.loads((directory/'prompt_catalog.json').read_text(encoding='utf-8'))
    if (len(catalog)!=config.ROWS or common.sha(catalog)!=binding['catalog_sha256']
            or common.sha(descriptions)!=binding['prompts_sha256']):raise ValueError('catalog/prompts identity differs')
    journal=Journal(directory,catalog,descriptions)
    if len(journal.rows)!=config.ROWS*10:raise ValueError('analysis requires all 30000 condition records')
    return binding,catalog,journal.rows
