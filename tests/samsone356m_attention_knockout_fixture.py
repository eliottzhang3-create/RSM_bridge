"""Explicit CPU fixture for real worker.main startup and per-condition journaling."""
import contextlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch


class Engine:
    def __init__(self,rank,model,interrupt=0):
        self.rank=rank;self.model=model;self.calls=0;self.interrupt=interrupt;self.instance=types.SimpleNamespace(model=object())
    def prefix(self,record):return record
    def controls(self,value,record):
        return dict(status='PASS',explicit_cpu_fixture=True,numeric_control_policy='diagnostic_only_no_thresholds',
                    native_reference_status='RECORDED',native_max_abs_error=.04169142246246338,native_top1_equal=False)
    def forward(self,value,record,condition):
        import numpy as np
        self.calls+=1
        if self.interrupt and self.calls>self.interrupt:raise RuntimeError('explicit fixture interruption')
        logits=np.zeros(32);logits[1]=2;logits[2]=0;logits[3]=-1
        sign=1 if self.model=='original' else 2
        if condition['path']=='audio_to_options':logits[1]-=sign*(condition['center']/32)
        if condition['path']=='options_to_answer':logits[1]-=sign*(33-condition['center'])/32
        edges=0 if condition['path']=='baseline' else (len(record['option_union'])*50 if condition['path']=='audio_to_options' else len(record['option_union']))
        return logits,dict(removed_edges_per_head_per_layer=edges,selected_layers=condition['layers'],query_heads=15)


def main():
    import builtins,os
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code/RSmol'))
    from samsone_stage1 import common
    from samsone356m_attention_knockout import config,arguments,inputs,admission,runtime,worker
    file,rank,interrupt=Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
    fixture=json.loads(file.read_text(encoding='utf-8'));a=arguments.parse(fixture['argv'])
    engine=Engine(rank,a.model,interrupt);model=fixture['model']
    # In-memory HF id2label integer keys vs the root config written to JSON.
    for key in ('text_config','whisper_config'):
        if 'id2label' in model[key]:model[key]['id2label']={int(k):v for k,v in model[key]['id2label'].items()}
    if fixture.get('mismatch'):model['checkpoint_sha256']='explicit_wrong_checkpoint'
    fake=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:1,
        get_device_properties=lambda i:types.SimpleNamespace(uuid=f'CPU_EXPLICIT_GPU_FIXTURE_{rank}'),max_memory_allocated=lambda i:0))
    original=builtins.__import__
    def importing(name,*args,**kw):return fake if name=='torch' else original(name,*args,**kw)
    def construct(_a,device):
        if os.environ['CUDA_VISIBLE_DEVICES']!=str(rank) or device!='cuda:0':raise AssertionError('late GPU binding')
        return engine,model
    file_sha=common.file_sha
    def metadata_only(path):
        if Path(path).suffix.lower() in ('.wav','.flac','.mp3','.ogg'):raise AssertionError('worker must not hash audio files')
        return file_sha(path)
    with patch.dict(os.environ,dict(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE=str(config.WORLD),
                                  LOCAL_WORLD_SIZE=str(config.WORLD),CUDA_VISIBLE_DEVICES=','.join(map(str,range(config.WORLD))))),\
         patch('builtins.__import__',side_effect=importing),patch.object(runtime,'construct',side_effect=construct),\
         patch.object(common,'file_sha',side_effect=metadata_only),\
         patch.object(runtime,'state_digest',return_value=model['state_sha256']),\
         patch.object(admission.environment,'check',return_value=fixture['env']):
        code=worker.main(fixture['argv'])
    common.write_json(a.output_dir/'ranks'/f'rank{rank:02d}'/'fixture_calls.json',dict(calls=engine.calls))
    return code


if __name__=='__main__':raise SystemExit(main())
