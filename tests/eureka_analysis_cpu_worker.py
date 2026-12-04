"""Real four-process Gloo, explicit synthetic model/GPU admission fixture."""
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import types
from unittest.mock import patch
from validate_eureka_analysis import setup,ROOT
setup()
import torch
import torch.distributed as dist
from eureka_analysis import config,storage,runtime,distributed,arguments
from eureka_angular import config as ac,worker as aw
from eureka_tracing import worker as tw,results as tr

N,H=13,16
def fixture_config():
    config.HIDDEN=H;ac.HIDDEN=H
    config.rows=lambda task:N
    ac.rows=config.rows
    config.VOCAB=128
    config.GROUPS={'mmau':{'perception':N}}

class SyntheticRuntime:
    def prefix(self,r,**kwargs):
        p=torch.ones(1,5,H,dtype=torch.bfloat16)*(1+r['index']/64)
        return dict(prefix=p,mask=None,position_ids=None,input_ids=torch.tensor([[1,2,3,4,5]]),
            token_type_ids=torch.tensor([[0,3,0,0,0]]),text_positions=torch.tensor([0,2,3,4]),
            audio_positions=torch.tensor([1]),detail={'fixture':True},index=r['index'])
    def silence(self,v):return {**v,'silent':True,'prefix':v['prefix'].clone()}
    def forward(self,v,capture=None,patch_layer=None,patch=None,**kwargs):
        i=v['index'];cl=torch.zeros(128,dtype=torch.bfloat16);sl=cl.clone()
        cl[64 if i in (0,4) else 65]=3;sl[65]=3
        logits=sl if v.get('silent') else cl
        if patch_layer is not None:
            logits=cl if patch_layer==28 else (sl.float()+(cl.float()-sl.float())*patch_layer/28).to(torch.bfloat16)
        states=None
        if capture=='text':states=torch.stack([v['prefix'][0,v['text_positions']]+j/64 for j in range(28)])
        return logits.clone(),states
    def boundaries(self,v):
        logits,_=self.forward(v)
        states=torch.stack([torch.sin(torch.arange(H,dtype=torch.float32)*.17+j*.013)+2+v['index']/100 for j in range(29)]).to(torch.bfloat16)
        return logits,states
    def controls(self,*a,**k):return dict(status='PASS',explicit_synthetic_model_fixture=True)

def args(root,method,stage='all'):
    return arguments.parse(['--method',method,'--task','reasonaqa' if method=='angular' else 'mmau',
        '--source-manifest',str(root/'source/source.json'),'--manifest',str(root/f'input/{method}.json'),
        '--output-dir',str(root/method),'--stage',stage,'--bootstrap-repeats','20'])

def records(method):
    return [dict(index=i,key=f'fixture:{i}',id=str(i),dataset='reasonaqa' if method=='angular' else 'mmau',
        category=config.REASON_GROUPS[i%3],group=config.REASON_GROUPS[i%3] if method=='angular' else 'perception',
        candidate_labels=list('abcd'),candidate_token_ids=[64,65,66,67],choice_valid_mask=[True]*4,
        choice_bodies=['one','two','three','four'],gold_index=0,template_parts_ids=[[1],[5]],
        audio_source_sha256='explicit-fixture',audio_ref={'kind':'file','path':'synthetic'},prompt='synthetic') for i in range(N)]

def prepare(root,method):
    a=args(root,method);rs=records(method);order=list(range(N));random.Random(1234).shuffle(order)
    m=storage.seal(dict(schema=config.SCHEMA,task=a.task,protocol=config.input_protocol(a.task),records=rs,shuffle_order=order),'manifest_sha256')
    storage.write_json(a.manifest,m)
    ident=storage.seal(dict(protocol=config.protocol(method,a.task),manifest_sha256=m['manifest_sha256'],model={'fixture':True}))
    with storage.output_lock(a.output_dir):storage.claim(a.output_dir,ident)
    storage.write_json(a.output_dir/'input_manifest.json',m)
    return a,m,ident

def initialize(binding,audit,identity,root):
    dist.init_process_group('gloo')
    storage.write_json(root/'model_report.json',dict(explicit_synthetic_GPU_admission=True,binding=binding))

def child(root,method,rank,stage,port):
    fixture_config()
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',
        MASTER_ADDR='127.0.0.1',MASTER_PORT=port,CUDA_VISIBLE_DEVICES='0,1,2,3')
    from eureka_analysis.device import device_binding
    a=args(root,method,stage)
    with patch.object(runtime,'load',return_value=(SyntheticRuntime(),{'fixture':True})),\
         patch.object(distributed,'initialize',side_effect=initialize),\
         patch('torch.cuda.max_memory_allocated',return_value=0):
        (aw if method=='angular' else tw).run(a,device_binding(os.environ))

def launch(root,method,stage='all'):
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=str(s.getsockname()[1])
    jobs=[];streams=[]
    for rank in range(4):
        log=(root/f'{method}_{stage}_rank{rank}.log').open('w',encoding='utf-8');streams.append(log)
        jobs.append(subprocess.Popen([sys.executable,'-B',__file__,'child',str(root),method,str(rank),stage,port],stdout=log,stderr=subprocess.STDOUT))
    try:
        codes=[p.wait(timeout=100) for p in jobs]
        if any(codes):raise RuntimeError('CPU fixture workers failed: '+str(codes)+'\n'+'\n'.join((root/f'{method}_{stage}_rank{r}.log').read_text(encoding='utf-8') for r in range(4)))
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate()
        for log in streams:log.close()

def parent(root):
    fixture_config();a,m,ident=prepare(root,'tracing')
    launch(root,'tracing','select')
    selection=storage.read_json(a.output_dir/'selection.json')
    assert selection['selected_indices']==[0,4]
    screen=storage.read_rows(a.output_dir/'screening.jsonl')
    # Interrupt the real bounded production patch loop after seven durable rows.
    original=storage.append
    def stop(path,row):
        if row.get('layer')==8:raise InterruptedError('explicit test interruption')
        return original(path,row)
    with patch.object(storage,'append',side_effect=stop):
        try:tw.patches(a,SyntheticRuntime(),ident,m,selection,screen,0,a.output_dir/'ranks/rank00')
        except InterruptedError:pass
        else:raise AssertionError('interruption did not happen')
    tail=a.output_dir/'ranks/rank00/patch_08.jsonl';tail.write_bytes(b'{partial')
    launch(root,'tracing')
    for layer in range(1,29):
        merged=[]
        for rank in range(4): merged+=storage.read_rows(a.output_dir/'ranks'/f'rank{rank:02d}'/f'patch_{layer:02d}.jsonl')
        assert sorted(r['index'] for r in merged)==[0,4]
    before={str(p):storage.file_sha(p) for p in a.output_dir.glob('ranks/rank*/*.jsonl')}
    launch(root,'tracing')
    assert before=={p:storage.file_sha(p) for p in before}
    from eureka_tracing.evaluate import finalize
    result=finalize(a,m);assert result['selected']==2 and result['total_patches']==56
    a,m,ident=prepare(root,'angular');launch(root,'angular')
    before={str(p):storage.file_sha(p) for p in a.output_dir.glob('ranks/rank*/samples.jsonl')}
    launch(root,'angular')
    assert before=={p:storage.file_sha(p) for p in before}
    from eureka_angular import results
    results.merge(a,m,ident)
    result=results.analyze(a.output_dir,a.analysis_dir,20,1234)
    assert result['n']==N and result['status'] in ('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE')
    # Recompute the default2000 statistics and all scientific figures in a
    # fresh interpreter where any Torch import is a hard error.
    cpu_script='''
import sys
from pathlib import Path
root=Path(sys.argv[1]); repo=Path(sys.argv[2])
sys.path[:0]=[str(repo/'.eureka_test_deps'),str(repo/'code/RSmol')]
class NoTorch:
    def find_spec(self,name,*a,**k):
        if name=='torch' or name.startswith('torch.'):raise RuntimeError('CPU reanalysis imported Torch')
sys.meta_path.insert(0,NoTorch())
from eureka_analysis import config,arguments,coordinator
from eureka_angular import config as ac
config.HIDDEN=16;ac.HIDDEN=16;config.rows=lambda task:13;ac.rows=config.rows
config.GROUPS={'mmau':{'perception':13}}
for method in ('tracing','angular'):
    a=arguments.parse(['--method',method,'--task','reasonaqa' if method=='angular' else 'mmau',
        '--source-manifest',str(root/'source/source.json'),'--manifest',str(root/f'input/{method}.json'),
        '--output-dir',str(root/method)])
    report=coordinator.reanalyze(a)
    assert report['status'] in ('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE'),report
assert 'torch' not in sys.modules
'''
    check=subprocess.run([sys.executable,'-B','-c',cpu_script,str(root),str(ROOT)],capture_output=True,text=True,encoding='utf-8',timeout=100)
    if check.returncode:raise RuntimeError(check.stdout+'\n'+check.stderr)
    storage.write_json(root/'result.json',dict(status='PASS',world=4,layers=28,resume_no_duplicate=True,
        selected=2,patches=56,angular=N,cpu_reanalysis_without_torch=True,bootstrap_repeats=2000,
        explicit_synthetic_model_and_gpu_fixture=True))

if __name__=='__main__':
    if sys.argv[1]=='child':child(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],sys.argv[6])
    else:parent(Path(sys.argv[1]))
