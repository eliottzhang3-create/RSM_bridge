"""Sealed resumable journals, atomic tensors and independent output ownership."""
import json
import os
from pathlib import Path
from samsone_stage1 import common
from samsone_eval.storage import recover
from mizar_layer_pair_search.storage import object_sha,seal,verify_seal,output_lock,claim,read_json,write_json,write_jsonl


def read_rows(path):
    rows=recover(path)
    for row in rows:verify_seal(row)
    return rows


def append(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('ab') as stream:
        stream.write((json.dumps(seal(row),ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
        stream.flush();os.fsync(stream.fileno())


def tensor_write(path,value,meta):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with temporary.open('wb') as stream:
        torch.save(value,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    write_json(path.with_suffix('.json'),seal(dict(meta,file_sha256=common.file_sha(path))))


def tensor_read(path,expected):
    import torch
    path=Path(path)
    meta=verify_seal(read_json(path.with_suffix('.json')))
    if any(meta.get(k)!=v for k,v in expected.items()) or meta['file_sha256']!=common.file_sha(path):
        raise ValueError(f'tensor cache identity/content differs: {path}')
    return torch.load(path,map_location='cpu',weights_only=True),meta
