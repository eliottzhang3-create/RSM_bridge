"""Explicit synthetic model/GPU; production worker, real logits artifacts, metrics and fsync."""
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch
import numpy as np


def logits(index,mode,exit_index,vocab=34111,no_eligible=False):
    z=np.full(vocab,-30.,dtype=np.float32);i=index;t=exit_index
    if t==3 and mode=='normal':right=i%4!=3
    elif t==3 and mode=='silent':right=i%4==1 or no_eligible
    elif mode=='normal':right=(i+t)%3!=0
    elif mode=='silent':right=(i+t)%3==0
    elif mode=='R1':right=(i+t)%5!=0
    elif mode=='R2':right=i%3==0 if t==2 else i%3==1
    elif mode=='R3':right=i%3!=1
    elif mode=='R_tail':right=i%5==0
    else:raise AssertionError(mode)
    z[:4]=[3 if right else 0,0 if right else 3,-1,-2]
    # Include selected cases with a negative conditional gold-probability gap.
    if i%8==0 and t==3 and mode in ('normal','silent'):
        z[:4]=np.log([.26,.25,.25,.24] if mode=='normal' else [.49,.51,1e-20,1e-20])
        if no_eligible and mode=='silent':z[:4]=[3,0,-1,-2]
    return z


def check():return dict(explicit_fixture=dict(exact=True,max_abs_error=0.,full_top1_equal=True,label_top1_equal=True))


def gate(t):return dict(pass_index=t,logical_gate_after=13+12*t,previous_source='current_pass_entry',audio_gate_mean=.3,options_gate_mean=.4,readout_gate_mean=.5)


def baseline_audit(controls):
    return dict(formal_blocks=70,core_blocks=36,front_blocks=13,coda_blocks=21,final_norm_calls=3,head_calls=3,
        gate_audits=[gate(t) for t in (1,2,3)],controls=check() if controls else {},scientific_status='READY')


def restore_audit(record,c,controls):
    def state(region,tokens,j):
        delta=0. if c['id']=='R_tail' and region!='audio' else .07*(4-c['entry'])+.015*(j-c['entry'])+.003*(record['row_index']%5)
        distance=0. if region=='audio' else 1. if c['id']=='R_tail' else .9-.12*(j-c['entry'])
        return dict(tokens=tokens,rms=1.,silent_norm=10.,normal_norm=11.,delta_to_silent_norm=delta*10,relative_delta_to_silent=delta,
            cosine_to_silent=1. if delta==0 else .95,distance_to_normal_norm=distance*2,normal_distance_over_silent_normal_gap=distance)
    return dict(formal_blocks=c['formal_blocks'],core_blocks=c['core_blocks'],front_blocks=0,coda_blocks=c['coda_blocks'],
        final_norm_calls=len(c['exits']),head_calls=len(c['exits']),
        entry=dict(anchor='H'+str(c['entry']),logical_before=c['logical_before'],positions=list(range(1,51)),patch_scope='Audio50_only',
            donor_rows_exact=True,nonpatched_rows_exact=True,gate_previous_includes_patch=True,one_time_patch=True),
        gate_audits=[gate(t) for t in range(c['start_pass'],4)],
        state_comparisons={e:dict(options=state('options',len(record['option_union']),int(e[1:])),answer_readout=state('answer',1,int(e[1:])),audio=state('audio',50,int(e[1:])),
            audio_matches_donor=dict(exact=True,max_abs_error=0.)) for e in c['exits']},
        controls=check() if controls else {},scientific_status='READY')


def frontend():
    value=dict(samples=480000,channels=1,valid_samples=16000,mask_dtype='torch.float32',mask_sha256='explicit-mask-fixture')
    return dict(normal=dict(value,waveform_zeroed=False),silent=dict(value,waveform_zeroed=True),same_waveform_mask=True,
        same_non_audio_input_embeddings=True,normal_audio_encodes=1,silent_audio_encodes=1)


def main():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common,environment
    from samsone356m_mmar_silence_restore import arguments,worker,runtime,inputs,config
    fixture=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));config.ROWS=fixture['rows_override']
    a=arguments.parse(fixture['argv']);manifest=inputs.read(a.output_dir/'input_manifest.json');calls=dict(pair=0,clean=0,restore=0)
    class Engine:
        instance=types.SimpleNamespace(model=object())
        def prefix_pair(self,a,r):calls['pair']+=1;return dict(mode='normal',record=r),dict(mode='silent',record=r),frontend()
        def clean(self,value,r,controls=False):
            calls['clean']+=1
            if fixture.get('fail_after_questions') and calls['pair']>fixture['fail_after_questions']:raise RuntimeError('explicit fixture interruption')
            return dict(logits=np.stack([logits(r['row_index'],value['mode'],t,no_eligible=fixture.get('no_eligible',False)) for t in (1,2,3)]),audit=baseline_audit(controls))
        def restore(self,n,s,r,c,controls=False):
            calls['restore']+=1
            return np.stack([logits(r['row_index'],c['id'],int(e[1:])) for e in c['exits']]),restore_audit(r,c,controls)
        def verify(self):pass
    fake=types.SimpleNamespace(manual_seed=lambda _:None,cuda=types.SimpleNamespace(manual_seed_all=lambda _:None,device_count=lambda:1,
        get_device_properties=lambda i:types.SimpleNamespace(uuid='EXPLICIT_SINGLE_GPU_FIXTURE'),max_memory_allocated=lambda i:0),
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),cudnn=types.SimpleNamespace()))
    import builtins
    original=builtins.__import__
    def importing(name,*args,**kwargs):return fake if name=='torch' else original(name,*args,**kwargs)
    def construct(a,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!='GPU-single-fixture' or device!='cuda:0':raise AssertionError('GPU binding before Torch/model')
        return Engine(),fixture['model']
    with patch('builtins.__import__',side_effect=importing),patch.object(runtime,'construct',side_effect=construct),\
         patch.object(runtime,'state_digest',return_value=fixture['model']['state_sha256']),patch.object(inputs,'describe',return_value=manifest['records']),\
         patch.object(inputs,'ensure',return_value=manifest),patch.object(environment,'check',return_value=fixture['environment']):
        rc=worker.main(fixture['argv'])
    common.write_json(a.output_dir/'fixture_calls.json',calls);return rc


if __name__=='__main__':raise SystemExit(main())
