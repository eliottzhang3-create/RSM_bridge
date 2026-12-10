"""Explicit synthetic GPU/model fixtures exercising actual fresh-worker orchestration and durable journals."""
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common
    from samsone356m_adqa_state_transfer import worker,runtime,inputs,arguments,metrics
    from samsone_stage1 import environment
    import numpy as np
    fixture=json.loads(Path(sys.argv[1]).read_text());a=arguments.parse(fixture['argv'])
    manifest=inputs.read(a.output_dir/'input_manifest.json');calls=dict(full_clean=0,loop_clean=0,patch=0,prefix=0)
    class Logits:
        def __init__(self,z):self.z=np.asarray(z,dtype=float)
        def detach(self):return self
        def cpu(self):return self
        def double(self):return self
        def numpy(self):return self.z
    class Engine:
        instance=types.SimpleNamespace(model=object())
        def __init__(self,m):self.m=m
        def prefix(self,a,r):calls['prefix']+=1;return r
        def clean(self,r):
            calls[self.m+'_clean']+=1
            correct=(r['row_index']<990) if self.m=='full' else r['row_index']%2==0
            return dict(logits=Logits([0.,3.,1.,-1.] if correct else [3.,0.,1.,-1.]),record=r)
        def transplant(self,full,donor,r,c):
            calls['patch']+=1
            if fixture.get('fail_after') and calls['patch']>fixture['fail_after']:raise RuntimeError('fixture interruption')
            correct=(r['row_index']+c['physical_layer']+c['donor_pass'])%3!=0
            audit={k:c[k] for k in ('donor_pass','donor_logical_layer','physical_layer','region','recipient_suffix','capture')}
            positions=r['regions'][c['region']]
            audit.update(positions=positions,patched_positions=len(positions),final_norm_calls=1,
                         recipient_norm=1.,donor_norm=2.,delta_norm=1.,relative_delta=1.,cosine=.5)
            return Logits([0.,3.,1.,-1.] if correct else [3.,0.,1.,-1.]),audit
        def verify(self):pass
    fake=types.SimpleNamespace(manual_seed=lambda _:None,backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),
        cudnn=types.SimpleNamespace()),cuda=types.SimpleNamespace(manual_seed_all=lambda _:None,device_count=lambda:1,
        get_device_properties=lambda i:types.SimpleNamespace(uuid='SYNTHETIC-UUID-'+os.environ['RANK']),max_memory_allocated=lambda i:0))
    import builtins
    original=builtins.__import__
    def importing(n,*args,**kw):return fake if n=='torch' else original(n,*args,**kw)
    def construct(a,m,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!='GPU-fixture-'+os.environ['RANK'] or device!='cuda:0':raise AssertionError('wrong GPU binding order')
        return Engine(m),fixture['models'][m]
    controls=dict(status='PASS',scientific_status='READY',numeric_control_policy='diagnostic_only_no_thresholds',
        diagnostics={'EXPLICIT_FIXTURE':dict(exact=True,max_abs_error=0.,full_top1_equal=True,label_top1_equal=True)})
    def fast_append(path,value):
        with path.open('ab') as stream:stream.write((json.dumps(value,allow_nan=False)+'\n').encode())
    with patch('builtins.__import__',side_effect=importing),patch.object(runtime,'construct',side_effect=construct),\
         patch.object(runtime,'state_digest',return_value='fixture-state'),patch.object(runtime,'controls',return_value=controls),\
         patch.object(inputs,'describe',return_value=manifest['records']),patch.object(inputs.data,'prepare',return_value=([],{})),\
         patch.object(environment,'check',return_value=fixture['environment']):
        if fixture.get('fast_append'):
            with patch.object(worker.storage,'append_line',side_effect=fast_append):rc=worker.main(fixture['argv'])
        else:rc=worker.main(fixture['argv'])
    common.write_json(a.output_dir/('fixture_calls_rank'+os.environ['RANK']+'.json'),calls)
    return rc


if __name__=='__main__':raise SystemExit(main())
