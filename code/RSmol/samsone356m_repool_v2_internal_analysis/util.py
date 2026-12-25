"""Finite JSON, atomic checksummed arrays and output-exclusive locks."""
import contextlib,hashlib,json,math,os,time
from pathlib import Path
from samsone_stage1 import common

def clean(x):
 if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v)for v in x]
 if hasattr(x,'detach'):return clean(x.detach().cpu().tolist())
 if hasattr(x,'tolist'):return clean(x.tolist())
 if isinstance(x,float)and not math.isfinite(x):return None
 return x
def write(path,value):common.write_json(path,clean(value))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def immutable(path,value):
 value=clean(value);path=Path(path)
 if path.exists():
  if read(path)!=value:raise ValueError('immutable identity changed: '+str(path))
 else:write(path,value)

@contextlib.contextmanager
def lock(directory):
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);path=directory/'.lock'
 fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
 try:
  os.write(fd,str(os.getpid()).encode());os.close(fd);yield
 finally:path.unlink()

def save_arrays(path,arrays):
 import numpy as np
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
 values={k:v.detach().cpu().numpy()if hasattr(v,'detach')else np.asarray(v)for k,v in arrays.items()}
 if any(v.dtype==object or not np.isfinite(v).all()for v in values.values()):raise ValueError('invalid cached array')
 with temporary.open('wb')as f:np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
 temporary.replace(path);return dict(file=path.name,bytes=path.stat().st_size,sha256=common.file_sha(path),arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype))for k,v in values.items()})

def load_arrays(path,record):
 import numpy as np
 path=Path(path)
 if path.stat().st_size!=record['bytes']or common.file_sha(path)!=record['sha256']:raise ValueError('array checksum: '+str(path))
 with np.load(path,allow_pickle=False)as a:values={k:a[k]for k in a.files}
 if set(values)!=set(record['arrays']):raise ValueError('array inventory')
 for k,v in values.items():
  if dict(shape=list(v.shape),dtype=str(v.dtype))!=record['arrays'][k]or not np.isfinite(v).all():raise ValueError('array schema/finite: '+k)
 return values
