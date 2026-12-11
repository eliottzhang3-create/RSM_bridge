"""Explicit synthetic logits/model/GPU only; production worker, NPZ and fsync are real."""
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch
import numpy as np


def logits(record,condition,vocab=34111):
    z=np.full((3,vocab),-30.,dtype=np.float32)
    for t in range(3):
        # Later interventions cannot affect an earlier exit. Use only the
        # retained-update prefix; vary winners to exercise both repairs/harms.
        active=[u for u in condition['kept_updates'] if u<=t+1]
        bits=sum(1<<(u-1) for u in active)
        z[t,:4]=np.array([.5,-.1,.2,0],dtype=np.float32)
        winner=(record['row_index']//4+t+bits)%4;z[t,winner]+=3.5
        z[t,:4]*=1+.25*t+.1*len(active)
    return z


def audit(record,condition,controls=False):
    gates=[]
    for t in (1,2,3):
        kept=t in condition['kept_updates']
        gates.append(dict(pass_index=t,logical_gate_after=13+12*t,kept=kept,option_tokens=len(record['option_union']),
            raw_options_gate_mean=.2+t/10,raw_options_gate_min=.1,raw_options_gate_max=.9,effective_options_gate_mean=.2+t/10 if kept else 0.,
            options_previous_norm=10.,options_candidate_delta_norm=2.,options_actual_delta_norm=1. if kept else 0.,
            options_relative_update=.1 if kept else 0.,bypass_exact=None if kept else True,nonoptions_equal_natural=True))
    checks=dict(explicit_model_gpu_fixture=dict(exact=True,max_abs_error=0.,full_top1_equal=True,label_top1_equal=True)) if controls else {}
    return dict(core_blocks=36,coda_blocks=21,total_formal_blocks=57,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
        anchors='H1_H2_H3_post_gate',full_sequence_coda=True,gate_audits=gates,controls=checks,numeric_control_policy='diagnostic_only_no_thresholds',scientific_status='READY')


def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common,environment
    from samsone356m_mmar_option_gate import arguments,worker,runtime,inputs,config
    fixture=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    if 'rows_override' in fixture:config.ROWS=fixture['rows_override']
    a=arguments.parse(fixture['argv']);manifest=inputs.read(a.output_dir/'input_manifest.json');calls=dict(prefix=0,prepare=0,extract=0)
    class Engine:
        instance=types.SimpleNamespace(model=object())
        def prefix(self,a,r):calls['prefix']+=1;return r
        def prepare(self,v,r):calls['prepare']+=1;return r
        def extract(self,p,record,condition,controls=False):
            calls['extract']+=1
            if fixture.get('fail_after') and calls['extract']>fixture['fail_after']:raise RuntimeError('fixture interruption')
            return logits(record,condition),audit(record,condition,controls)
        def verify(self):pass
    fake=types.SimpleNamespace(manual_seed=lambda _:None,cuda=types.SimpleNamespace(manual_seed_all=lambda _:None,device_count=lambda:1,
        get_device_properties=lambda i:types.SimpleNamespace(uuid='EXPLICIT_SINGLE_GPU_FIXTURE'),max_memory_allocated=lambda i:0),
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),cudnn=types.SimpleNamespace()))
    import builtins
    original=builtins.__import__
    def importing(name,*args,**kwargs):return fake if name=='torch' else original(name,*args,**kwargs)
    def construct(a,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!='GPU-single-fixture' or device!='cuda:0':raise AssertionError('binding must precede Torch/model')
        return Engine(),fixture['model']
    with patch('builtins.__import__',side_effect=importing),patch.object(runtime,'construct',side_effect=construct),\
         patch.object(runtime,'state_digest',return_value=fixture['model']['state_sha256']),patch.object(inputs,'describe',return_value=manifest['records']),\
         patch.object(inputs,'ensure',return_value=manifest),patch.object(environment,'check',return_value=fixture['environment']):
        rc=worker.main(fixture['argv'])
    common.write_json(a.output_dir/'fixture_calls.json',calls);return rc


if __name__=='__main__':raise SystemExit(main())
