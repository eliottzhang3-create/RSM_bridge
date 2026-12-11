"""Fresh-worker startup with explicit model/GPU fixtures; actual artifacts, journal and metrics."""
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common,environment
    from samsone356m_adqa_logit_decomposition import arguments,worker,runtime,inputs,config
    import numpy as np
    fixture=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));a=arguments.parse(fixture['argv']);manifest=inputs.read(a.output_dir/'input_manifest.json')
    calls=dict(prefix=0,extract=0)
    class Engine:
        instance=types.SimpleNamespace(model=object())
        def prefix(self,a,r):calls['prefix']+=1;return r
        def extract(self,r,record,controls=False):
            calls['extract']+=1
            if fixture.get('fail_after') and calls['extract']>fixture['fail_after']:raise RuntimeError('fixture interruption')
            z=np.full((3,config.VOCAB),-30.,dtype=np.float32)
            for t in range(3):
                z[t,:4]=np.array([2,1,-1,0],dtype=np.float32)*(t+1)
                z[t,(record['row_index']+t)%4]+=2.
            check=dict(explicit_model_gpu_fixture=dict(exact=True,max_abs_error=0.,full_top1_equal=True,label_top1_equal=True)) if controls else {}
            return z,dict(shared_blocks=49,coda_blocks=21,total_formal_blocks=70,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
                anchors='H1_H2_H3_post_gate',full_sequence_coda=True,controls=check,numeric_control_policy='diagnostic_only_no_thresholds',scientific_status='READY')
        def verify(self):pass
    fake=types.SimpleNamespace(manual_seed=lambda _:None,cuda=types.SimpleNamespace(manual_seed_all=lambda _:None,device_count=lambda:1,
        get_device_properties=lambda i:types.SimpleNamespace(uuid='EXPLICIT_SINGLE_GPU_FIXTURE'),max_memory_allocated=lambda i:0),
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),cudnn=types.SimpleNamespace()))
    import builtins
    original=builtins.__import__
    def importing(name,*args,**kwargs):return fake if name=='torch' else original(name,*args,**kwargs)
    def construct(a,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!='GPU-single-fixture' or device!='cuda:0':raise AssertionError('binding must precede Torch/model load')
        return Engine(),fixture['model']
    with patch('builtins.__import__',side_effect=importing),patch.object(runtime,'construct',side_effect=construct),\
         patch.object(runtime,'state_digest',return_value=fixture['model']['state_sha256']),\
         patch.object(inputs,'describe',return_value=manifest['records']),patch.object(inputs.data,'prepare',return_value=([],{})),\
         patch.object(environment,'check',return_value=fixture['environment']):
        rc=worker.main(fixture['argv'])
    common.write_json(a.output_dir/'fixture_calls.json',calls)
    return rc


if __name__=='__main__':raise SystemExit(main())
