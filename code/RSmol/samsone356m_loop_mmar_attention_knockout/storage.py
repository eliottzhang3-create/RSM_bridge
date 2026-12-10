"""Durable sequential condition journal; raw is authoritative and repairs only tails."""
import json
from samsone_stage1 import common
from samsone_eval.storage import output_lock, claim_output, recover, append_line
from . import config,metrics


def validate_row(row,records,conditions,rank):
    sequence=row['sequence'];local=sequence//len(conditions);condition=conditions[sequence%len(conditions)]
    index=rank+local*config.WORLD
    if index>=len(records):raise ValueError('journal exceeds assigned cohort')
    record=records[index]
    if (row.get('index')!=index or row.get('id')!=record['id'] or row.get('condition')!=condition['id'] or
            row.get('record_sha256')!=record['record_sha256'] or
            row.get('sha256')!=common.sha({k:v for k,v in row.items() if k!='sha256'})):
        raise ValueError('journal sequence/identity/checksum differs')
    metrics.validate(row['decision'],record)
    edges=0 if condition['path']=='baseline' else (len(record['option_union'])*50 if condition['path']=='audio_to_options' else len(record['option_union']))
    if (row['mask_audit']['removed_edges_per_head_per_layer']!=edges or
            row['mask_audit']['selected_layers']!=condition['layers'] or row['mask_audit']['query_heads']!=15):
        raise ValueError('mask audit differs from registered edge contract')
    expected=[dict(logical=i,physical=config.SCHEDULE[i-1],blocked=True) for i in condition['layers']]
    if (row['mask_audit'].get('masked_calls')!=expected or row['mask_audit'].get('logical_calls')!=56
            or row['mask_audit'].get('gate_after')!=list(config.GATES) or row['mask_audit'].get('final_norm_calls')!=1):
        raise ValueError('logical call/gate/final norm audit differs')
    return row


class Journal:
    def __init__(self,directory,records,conditions,rank):
        self.path=directory/'samples.jsonl';self.progress=directory/'progress.jsonl'
        self.records,self.conditions,self.rank=records,conditions,rank
        self.rows=recover(self.path)
        for sequence,row in enumerate(self.rows):
            if row.get('sequence')!=sequence:raise ValueError('noncontiguous saved sequence')
            validate_row(row,records,conditions,rank)
        progress=recover(self.progress)
        if len(progress)>len(self.rows):raise ValueError('progress exceeds durable raw')
        for i,row in enumerate(progress):
            if row!=self.event(self.rows[i]):raise ValueError('progress conflicts with raw')
        for row in self.rows[len(progress):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):return dict(sequence=row['sequence'],index=row['index'],condition=row['condition'],sha256=row['sha256'])

    def append(self,record,condition,decision,mask_audit):
        row=dict(sequence=len(self.rows),index=record['index'],id=record['id'],condition=condition['id'],
                 record_sha256=record['record_sha256'],decision=decision,mask_audit=mask_audit)
        row['sha256']=common.sha(row)
        validate_row(row,self.records,self.conditions,self.rank)
        append_line(self.path,row);self.rows.append(row);append_line(self.progress,self.event(row))


def read_complete(path,records,conditions,rank):
    # Analysis is read-only: never calls recover or touches progress.
    rows=[]
    with path.open('rb') as stream:
        for sequence,line in enumerate(stream):
            if not line.endswith(b'\n'):raise ValueError('incomplete raw tail')
            row=json.loads(line)
            if row.get('sequence')!=sequence:raise ValueError('noncontiguous raw sequence')
            rows.append(validate_row(row,records,conditions,rank))
    expected=len(records[rank::config.WORLD])*len(conditions)
    if len(rows)!=expected:raise ValueError('incomplete assigned condition coverage')
    return rows
