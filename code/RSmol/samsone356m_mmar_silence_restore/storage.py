"""One durable question transaction: two baselines plus all four arms if selected."""
import json
import os
import numpy as np
from samsone_stage1 import common
from samsone_eval.storage import output_lock,claim_output,recover,append_line
from . import config,selection


def artifact_path(folder,record):return folder/'logits'/f"{record['row_index']:04d}.npz"


def artifact_identity(record,eligible,binding_sha):
    return dict(row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],eligible=eligible,
        experiment_sha256=binding_sha,exits=config.names(eligible))


def read_artifact(path,record,eligible,binding_sha):
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!={'logits','identity'} or json.loads(str(f['identity'].item()))!=artifact_identity(record,eligible,binding_sha):
            raise ValueError('artifact identity/selection/exit coverage differs')
        z=f['logits']
    if z.shape!=(len(config.names(eligible)),config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('artifact shape/dtype/finite differs')
    return z


def save_artifact(folder,record,eligible,binding_sha,z):
    path=artifact_path(folder,record);path.parent.mkdir(parents=True,exist_ok=True);z=np.asarray(z)
    if z.shape!=(len(config.names(eligible)),config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('invalid complete-question logits')
    orphan=None
    if path.exists():
        old=read_artifact(path,record,eligible,binding_sha)
        orphan=dict(recomputed=True,exact=bool(np.array_equal(old,z)),max_abs_error=float(np.abs(old.astype(float)-z.astype(float)).max()))
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,logits=z,identity=np.array(json.dumps(artifact_identity(record,eligible,binding_sha),sort_keys=True)))
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
    return dict(path=path.relative_to(folder).as_posix(),sha256=common.file_sha(path),shape=list(z.shape),dtype='float32',orphan=orphan)


def validate(row,record,index,selected_before):
    yes=selection.eligible(row['exits']);si=selected_before if yes else None
    if (row.get('row_index')!=index or row.get('id')!=record['id'] or row.get('record_sha256')!=record['record_sha256']
            or row.get('eligible') is not yes or row.get('selected_index')!=si
            or row.get('sha256')!=common.sha({k:v for k,v in row.items() if k!='sha256'})):
        raise ValueError('saved question identity/order/eligibility/checksum differs')
    names=config.names(yes)
    if list(row['exits'])!=names:raise ValueError('saved exit order/coverage differs')
    art=row['artifact']
    if art.get('path')!=f'logits/{index:04d}.npz' or art.get('shape')!=[len(names),config.VOCAB] or art.get('dtype')!='float32':raise ValueError('artifact contract differs')
    fa=row['frontend_audit']
    if not all(fa.get(k) is True for k in ('same_waveform_mask','same_non_audio_input_embeddings')) or fa.get('normal_audio_encodes')!=1 or fa.get('silent_audio_encodes')!=1:
        raise ValueError('matched frontend audit differs')
    for k in ('samples','channels','valid_samples','mask_dtype','mask_sha256'):
        if fa['normal'][k]!=fa['silent'][k]:raise ValueError('normal/silent waveform mask identity differs')
    if fa['normal']['samples']!=480000 or fa['normal']['channels']!=1 or fa['normal']['waveform_zeroed'] is not False or fa['silent']['waveform_zeroed'] is not True:
        raise ValueError('waveform silence definition differs')
    audits=row['audits'];expected=['normal','silent']+([c['id'] for c in config.conditions()] if yes else [])
    if list(audits)!=expected:raise ValueError('runtime audit coverage differs')
    for mode in ('normal','silent'):
        audit=audits[mode]
        for k,v in dict(formal_blocks=70,core_blocks=36,front_blocks=13,coda_blocks=21,final_norm_calls=3,head_calls=3).items():
            if audit[k]!=v:raise ValueError('baseline schedule differs: '+k)
        if bool(audit['controls'])!=(index<12):raise ValueError('first12 baseline controls differ')
        if [g['pass_index'] for g in audit['gate_audits']]!=[1,2,3]:raise ValueError('baseline gate coverage differs')
    if yes:
        for c in config.conditions():
            audit=audits[c['id']];entry=audit['entry']
            for k,v in dict(formal_blocks=c['formal_blocks'],core_blocks=c['core_blocks'],front_blocks=0,coda_blocks=c['coda_blocks'],final_norm_calls=len(c['exits']),head_calls=len(c['exits'])).items():
                if audit[k]!=v:raise ValueError('restore schedule differs: '+k)
            if (entry['anchor']!='H'+str(c['entry']) or entry['logical_before']!=c['logical_before'] or entry['positions']!=list(range(1,51))
                    or entry['patch_scope']!='Audio50_only' or any(entry[k] is not True for k in ('donor_rows_exact','nonpatched_rows_exact','gate_previous_includes_patch','one_time_patch'))):
                raise ValueError('Audio50 patch scope/boundary differs')
            if list(audit['state_comparisons'])!=c['exits'] or bool(audit['controls'])!=(selected_before<12):raise ValueError('restore state/control coverage differs')
            if [g['pass_index'] for g in audit['gate_audits']]!=list(range(c['start_pass'],4)):raise ValueError('restore gate coverage differs')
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
    if len(rows)>len(records) or complete and len(rows)!=len(records):raise ValueError('screened question coverage differs')
    selected=0
    for i,row in enumerate(rows):validate(row,records[i],i,selected);selected+=int(row['eligible'])
    return rows


class Journal:
    def __init__(self,folder,records,binding_sha):
        self.folder,self.records,self.binding_sha=folder,records,binding_sha
        self.path=folder/'questions.jsonl';self.progress=folder/'progress.jsonl';self.rows=load_rows(folder,records,repair=True)
        self.selected=sum(r['eligible'] for r in self.rows)
        for i,row in enumerate(self.rows):
            path=folder/row['artifact']['path']
            if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('saved logits checksum differs')
            read_artifact(path,records[i],row['eligible'],binding_sha)
        progress=recover(self.progress)
        if len(progress)>len(self.rows):raise ValueError('progress exceeds durable questions')
        for i,p in enumerate(progress):
            if p!=self.event(self.rows[i]):raise ValueError('progress conflicts with raw')
        for row in self.rows[len(progress):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):return {k:row[k] for k in ('row_index','id','eligible','selected_index','sha256')}

    def append(self,record,z,exits,frontend_audit,audits):
        if record['row_index']!=len(self.rows):raise ValueError('noncontiguous question append')
        yes=selection.eligible(exits);artifact=save_artifact(self.folder,record,yes,self.binding_sha,z)
        row=dict(row_index=record['row_index'],id=record['id'],record_sha256=record['record_sha256'],eligible=yes,
            selected_index=self.selected if yes else None,artifact=artifact,exits=exits,frontend_audit=frontend_audit,audits=audits)
        row['sha256']=common.sha(row);validate(row,record,len(self.rows),self.selected)
        append_line(self.path,row);self.rows.append(row);self.selected+=int(yes);append_line(self.progress,self.event(row))
