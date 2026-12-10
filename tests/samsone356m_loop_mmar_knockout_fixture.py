"""Fresh worker startup fixture: no Torch imported before scheduler binding."""
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common
    from samsone356m_loop_mmar_attention_knockout import arguments,worker,runtime,admission
    fixture=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));a=arguments.parse(fixture['argv'])
    class Engine:
        instance=types.SimpleNamespace(model=object())
        calls=0
        def prefix(self,r):return r
        def controls(self,v,r):return dict(status='PASS',explicit_fixture=True,diagnostics={})
        def forward(self,v,r,c):
            self.calls+=1
            if fixture.get('fail_at') and self.calls>fixture['fail_at']:raise RuntimeError('fixture startup interruption')
            import numpy as np
            z=np.arange(32,dtype=float);edges=0 if c['path']=='baseline' else len(r['option_union'])*(50 if c['path']=='audio_to_options' else 1)
            return z,dict(removed_edges_per_head_per_layer=edges,selected_layers=c['layers'],query_heads=15,logical_calls=56,
                gate_after=[25,37,49],final_norm_calls=1,masked_calls=[dict(logical=i,physical=__import__('samsone356m_loop_mmar_attention_knockout.config',fromlist=['SCHEDULE']).SCHEDULE[i-1],blocked=True) for i in c['layers']])
    fake=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:1,get_device_properties=lambda i:types.SimpleNamespace(uuid='EXPLICIT_STARTUP_GPU_FIXTURE'),max_memory_allocated=lambda i:0))
    import builtins
    original=builtins.__import__;engine=Engine();model=fixture['model']
    def importing(n,*a,**kw):return fake if n=='torch' else original(n,*a,**kw)
    def construct(a,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!='GPU-scheduler-fixture' or device!='cuda:0':raise AssertionError('GPU binding order')
        return engine,model
    with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-scheduler-fixture'}),patch('builtins.__import__',side_effect=importing),\
         patch.object(runtime,'construct',side_effect=construct),patch.object(runtime,'state_digest',return_value=model['state_sha256']),\
         patch.object(admission.environment,'check',return_value=fixture['environment']):
        rc=worker.main(fixture['argv'])
    common.write_json(a.output_dir/'startup_fixture_calls.json',dict(calls=engine.calls))
    return rc


if __name__=='__main__':raise SystemExit(main())
