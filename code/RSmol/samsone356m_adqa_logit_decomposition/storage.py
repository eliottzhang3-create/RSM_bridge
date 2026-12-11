"""Atomic full-logit artifacts and durable one-question journals; read-only verification for analysis."""
import json
import os
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from samsone_eval.storage import output_lock,claim_output,recover,append_line
from . import config


def artifact_path(folder,index):return folder/'logits'/f'{index:04d}.npz'


def artifact_identity(record,binding_sha):
    return dict(row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],experiment_sha256=binding_sha,exits=list(config.EXITS))


def read_artifact(path,record,binding_sha):
    with np.load(path,allow_pickle=False) as file:
        if set(file.files)!={'logits','identity'} or json.loads(str(file['identity'].item()))!=artifact_identity(record,binding_sha):raise ValueError('logits artifact identity differs')
        z=file['logits']
    if z.shape!=(3,config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('artifact shape/dtype/finite differs')
    return z


def save_artifact(folder,record,binding_sha,z):
    path=artifact_path(folder,record['row_index']);path.parent.mkdir(parents=True,exist_ok=True)
    z=np.asarray(z)
    if z.shape!=(3,config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('refusing invalid logits')
    if path.exists():
        # A crash after artifact but before raw append leaves an orphan. Identity
        # is checked; recomputed values are diagnostic, then atomically replaced.
        old=read_artifact(path,record,binding_sha)
        orphan=dict(recomputed=True,exact=bool(np.array_equal(old,z)),max_abs_error=float(np.max(np.abs(old.astype(float)-z.astype(float)))))
    else:orphan=None
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,logits=z,identity=np.array(json.dumps(artifact_identity(record,binding_sha),sort_keys=True)))
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
    return dict(path=path.relative_to(folder).as_posix(),sha256=common.file_sha(path),shape=[3,config.VOCAB],dtype='float32',orphan=orphan)


def validate(row,record,index):
    if (row.get('row_index')!=index or row.get('id')!=record['id'] or row.get('record_sha256')!=record['record_sha256']
            or row.get('sha256')!=common.sha({k:v for k,v in row.items() if k!='sha256'})):
        raise ValueError('saved question identity/checksum/order differs')
    art=row['artifact']
    if art.get('path')!=f'logits/{index:04d}.npz' or art.get('shape')!=[3,config.VOCAB] or art.get('dtype')!='float32':raise ValueError('saved artifact contract differs')
    audit=row['audit']
    for k,v in dict(shared_blocks=49,coda_blocks=21,total_formal_blocks=70,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
        anchors='H1_H2_H3_post_gate',full_sequence_coda=True,numeric_control_policy='diagnostic_only_no_thresholds').items():
        if audit.get(k)!=v:raise ValueError('saved runtime audit differs: '+k)
    if (index<12)!=bool(audit.get('controls')):raise ValueError('first12 numerical controls missing/unexpected')
    if set(row['exits'])!=set(config.EXITS):raise ValueError('saved exit coverage differs')
    return row


def load_rows(folder,records,complete=False,repair=False):
    path=folder/'questions.jsonl'
    if repair:rows=recover(path)
    else:
        rows=[]
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):raise ValueError('incomplete raw tail')
                rows.append(json.loads(line))
    if len(rows)>len(records) or complete and len(rows)!=len(records):raise ValueError('question coverage differs')
    for i,row in enumerate(rows):validate(row,records[i],i)
    return rows


class Journal:
    def __init__(self,folder,records,binding_sha):
        self.folder,self.records,self.binding_sha=folder,records,binding_sha
        self.path=folder/'questions.jsonl';self.progress=folder/'progress.jsonl'
        self.rows=load_rows(folder,records,repair=True)
        for i,row in enumerate(self.rows):
            path=folder/row['artifact']['path']
            if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('saved logits checksum differs')
            read_artifact(path,records[i],binding_sha)
        progress=recover(self.progress)
        if len(progress)>len(self.rows):raise ValueError('progress exceeds durable questions')
        for i,p in enumerate(progress):
            if p!=self.event(self.rows[i]):raise ValueError('progress conflicts with raw')
        for row in self.rows[len(progress):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):return {k:row[k] for k in ('row_index','id','sha256')}

    def append(self,record,z,exits,audit):
        if record['row_index']!=len(self.rows):raise ValueError('noncontiguous append')
        artifact=save_artifact(self.folder,record,self.binding_sha,z)
        row=dict(row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],artifact=artifact,exits=exits,audit=audit)
        row['sha256']=common.sha(row);validate(row,record,len(self.rows))
        append_line(self.path,row);self.rows.append(row);append_line(self.progress,self.event(row))
