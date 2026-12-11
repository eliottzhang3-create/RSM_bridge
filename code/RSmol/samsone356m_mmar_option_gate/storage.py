"""Atomic three-exit artifacts and ordered per-question/per-condition resume."""
import json
import os
import numpy as np
from samsone_stage1 import common
from samsone_eval.storage import output_lock,claim_output,recover,append_line
from . import config


def artifact_path(folder,record,condition):return folder/'logits'/f"{record['row_index']:04d}"/(condition['id']+'.npz')


def artifact_identity(record,condition,binding_sha):
    return dict(row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],condition=condition,
        experiment_sha256=binding_sha,exits=list(config.EXITS))


def read_artifact(path,record,condition,binding_sha):
    with np.load(path,allow_pickle=False) as file:
        if set(file.files)!={'logits','identity'} or json.loads(str(file['identity'].item()))!=artifact_identity(record,condition,binding_sha):
            raise ValueError('logits artifact identity differs')
        z=file['logits']
    if z.shape!=(3,config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('artifact shape/dtype/finite differs')
    return z


def save_artifact(folder,record,condition,binding_sha,z):
    path=artifact_path(folder,record,condition);path.parent.mkdir(parents=True,exist_ok=True);z=np.asarray(z)
    if z.shape!=(3,config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('refusing invalid logits')
    orphan=None
    if path.exists():
        old=read_artifact(path,record,condition,binding_sha)
        orphan=dict(recomputed=True,exact=bool(np.array_equal(old,z)),max_abs_error=float(np.max(np.abs(old.astype(float)-z.astype(float)))))
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,logits=z,identity=np.array(json.dumps(artifact_identity(record,condition,binding_sha),sort_keys=True)))
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
    return dict(path=path.relative_to(folder).as_posix(),sha256=common.file_sha(path),shape=[3,config.VOCAB],dtype='float32',orphan=orphan)


def validate(row,record,sequence):
    condition=config.conditions()[sequence%7]
    if (row.get('sequence')!=sequence or row.get('row_index')!=record['row_index'] or row.get('id')!=record['id']
            or row.get('record_sha256')!=record['record_sha256'] or row.get('condition')!=condition
            or row.get('sha256')!=common.sha({k:v for k,v in row.items() if k!='sha256'})):
        raise ValueError('saved condition identity/checksum/order differs')
    art=row['artifact']
    if art.get('path')!=f"logits/{record['row_index']:04d}/{condition['id']}.npz" or art.get('shape')!=[3,config.VOCAB] or art.get('dtype')!='float32':
        raise ValueError('saved artifact contract differs')
    audit=row['audit']
    for k,v in dict(core_blocks=36,coda_blocks=21,total_formal_blocks=57,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
            anchors='H1_H2_H3_post_gate',full_sequence_coda=True,numeric_control_policy='diagnostic_only_no_thresholds').items():
        if audit.get(k)!=v:raise ValueError('saved runtime audit differs: '+k)
    if (record['row_index']<12)!=bool(audit.get('controls')):raise ValueError('first12 numerical controls missing/unexpected')
    if len(audit['gate_audits'])!=3:raise ValueError('gate audit coverage differs')
    for t,g in enumerate(audit['gate_audits'],1):
        kept=t in condition['kept_updates']
        if (g['pass_index']!=t or g['logical_gate_after']!=13+12*t or g['kept']!=kept or g['option_tokens']!=len(record['option_union'])
                or g['nonoptions_equal_natural'] is not True or not kept and (g['bypass_exact'] is not True or g['effective_options_gate_mean']!=0 or g['options_actual_delta_norm']!=0)):
            raise ValueError('saved gate intervention audit differs')
    if set(row['exits'])!=set(config.EXITS):raise ValueError('saved exit coverage differs')
    return row


def load_rows(folder,records,complete=False,repair=False):
    path=folder/'conditions.jsonl'
    if repair:rows=recover(path)
    else:
        rows=[]
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):raise ValueError('incomplete raw tail')
                rows.append(json.loads(line))
    if len(rows)>7*len(records) or complete and len(rows)!=7*len(records):raise ValueError('condition coverage differs')
    for i,row in enumerate(rows):validate(row,records[i//7],i)
    return rows


class Journal:
    def __init__(self,folder,records,binding_sha):
        self.folder,self.records,self.binding_sha=folder,records,binding_sha
        self.path=folder/'conditions.jsonl';self.progress=folder/'progress.jsonl'
        self.rows=load_rows(folder,records,repair=True)
        for i,row in enumerate(self.rows):
            path=folder/row['artifact']['path']
            if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('saved logits checksum differs')
            read_artifact(path,records[i//7],row['condition'],binding_sha)
        progress=recover(self.progress)
        if len(progress)>len(self.rows):raise ValueError('progress exceeds durable conditions')
        for i,p in enumerate(progress):
            if p!=self.event(self.rows[i]):raise ValueError('progress conflicts with raw')
        for row in self.rows[len(progress):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):return {k:row[k] for k in ('sequence','row_index','id','condition','sha256')}

    def append(self,record,condition,z,exits,audit):
        sequence=len(self.rows)
        if record['row_index']!=sequence//7 or condition!=config.conditions()[sequence%7]:raise ValueError('noncontiguous append')
        artifact=save_artifact(self.folder,record,condition,self.binding_sha,z)
        row=dict(sequence=sequence,row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],
            condition=condition,artifact=artifact,exits=exits,audit=audit)
        row['sha256']=common.sha(row);validate(row,record,sequence)
        append_line(self.path,row);self.rows.append(row);append_line(self.progress,self.event(row))
