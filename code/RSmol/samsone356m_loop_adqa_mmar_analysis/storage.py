"""Per-question state artifacts and checksummed journals with partial-tail recovery."""
import hashlib
import io
import json
import os
import time
from samsone_stage1 import common
from samsone_eval.storage import append_line, recover, validate_generation, output_lock, claim_output


def save_arrays(directory,index,arrays):
    import numpy as np
    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);payload=buffer.getvalue()
    relative=f'states/row_{index:05d}.npz';path=directory/relative;path.parent.mkdir(exist_ok=True)
    digest=hashlib.sha256(payload).hexdigest()
    if path.exists() and common.file_sha(path)!=digest:
        # Only an unjournaled artifact can reach this path on a resumed worker.
        backup=path.with_name(path.name+f'.orphan-{time.time_ns()}.bin')
        os.replace(path,backup)
    if not path.exists():
        temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
        with temporary.open('wb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    return dict(path=relative,sha256=digest,arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()})


def validate(row,sample,directory):
    if (row.get('row_index')!=sample['row_index'] or row.get('sample')!=sample
            or row.get('record_sha256')!=common.sha({k:v for k,v in row.items() if k!='record_sha256'})):
        raise ValueError('saved question identity/checksum differs')
    validate_generation(row['generation'])
    if set(row.get('protocols',{}))!={'native','letter'}:
        raise ValueError('both prompt protocols required')
    for value in row['protocols'].values():
        loop=set(value['anchors'])=={'H0','C1','H1','C2','H2','C3','H3'}
        if not loop and set(value['anchors'])!={'H13','H25','H32'}:
            raise ValueError('unexpected boundary state inventory')
        if (set(value['exits'])!=({'T0','T1','T2','T3'} if loop else {'Full'})
                or value['trace']['block_calls']!=(77 if loop else 32)
                or value['trace']['direct_lens'] or value['trace']['per_layer_states_collected']):
            raise ValueError('real tail/boundary-only observation inventory differs')
    artifact=row['state_artifact'];path=directory/artifact['path']
    if not path.resolve().is_relative_to((directory/'states').resolve()) or common.file_sha(path)!=artifact['sha256']:
        raise ValueError('state artifact missing/changed/outside states directory')
    json.dumps(row,allow_nan=False)


class Journal:
    def __init__(self,directory,catalog):
        self.directory,self.catalog=directory,catalog
        self.path,self.progress=directory/'questions.jsonl',directory/'progress.jsonl'
        self.rows=recover(self.path)
        if len(self.rows)>len(catalog):
            raise ValueError('more saved questions than inputs')
        for i,row in enumerate(self.rows):validate(row,catalog[i],directory)
        events=recover(self.progress)
        if len(events)>len(self.rows):raise ValueError('progress exceeds durable questions')
        for i,event in enumerate(events):
            if event!=self.event(self.rows[i]):raise ValueError('progress identity differs')
        for row in self.rows[len(events):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):
        return dict(row_index=row['row_index'],id=row['sample']['id'],record_sha256=row['record_sha256'])

    def append(self,row):
        if row['row_index']!=len(self.rows):raise ValueError('question journal must be contiguous')
        row['record_sha256']=common.sha(row)
        validate(row,self.catalog[len(self.rows)],self.directory)
        append_line(self.path,row);self.rows.append(row);append_line(self.progress,self.event(row))


def read_complete(directory):
    """CPU analysis never repairs or truncates another worker's journal."""
    config=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    catalog=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    payload=(directory/'questions.jsonl').read_bytes()
    if not payload.endswith(b'\n'):raise ValueError('unfinished question journal')
    rows=[json.loads(v) for v in payload.splitlines()]
    if len(rows)!=len(catalog) or common.sha(catalog)!=config['catalog_sha256']:
        raise ValueError('incomplete question coverage or changed catalog')
    for row,sample in zip(rows,catalog):validate(row,sample,directory)
    return config,catalog,rows
