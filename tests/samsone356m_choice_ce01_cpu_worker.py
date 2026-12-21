"""Real two-process Gloo; tiny model/encoder and published tensor fixtures only."""
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
stdlib_code=importlib.util.module_from_spec(spec);spec.loader.exec_module(stdlib_code);sys.modules['code']=stdlib_code
find=importlib.util.find_spec;glob=Path.glob
def audio_glob(path,pattern,*a,**kw):
    if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
    return glob(path,pattern,*a,**kw)
with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):
    import torchaudio
import importlib
import json
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from samsone356m_choice_ce01_fixture import PACKAGES,batch,tiny_bundle,independent,build_fixture


def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def reference(config,variant,c,optmod,train):
    rank=dist.get_rank();device=torch.device('cpu')
    wrapped=tiny_bundle(config['text_model_dir'],variant)[0]
    ddp=DistributedDataParallel(wrapped,broadcast_buffers=False,find_unused_parameters=False)
    g=c.geometry(100,2,1,2);opt=optmod.build_optimizer(wrapped,g)
    ref=tiny_bundle(config['text_model_dir'],variant)[0] if rank==0 else None
    ropt=optmod.build_optimizer(ref,g) if rank==0 else None
    a,b=batch([10,20,0],0),batch([10,20,30,40,50,0],3)
    windows=[[[a,b],[b,a]],[[a],[b]]];flags=[[[True,True],[True,True]],[[True],[False]]]
    for completed,(window,active) in enumerate(zip(windows,flags)):
        if rank==0:
            ropt.zero_grad(set_to_none=True);losses=[];gens=[];choices=[]
            for micro in range(len(window[0])):
                selected=[independent(ref,window[r][micro]) for r in range(2) if active[r][micro]]
                losses.append(sum(x[0] for x in selected)/len(selected))
                gens.append(sum(x[1]['gen'] for x in selected)/len(selected))
                choices.append(sum(x[1]['choice'] for x in selected)/len(selected))
            expected=sum(losses)/len(losses);eg=sum(gens)/len(gens);ec=sum(choices)/len(choices)
            expected.backward();torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.requires_grad],1.);ropt.step()
        dist.barrier()
        result=optmod.optimizer_update(ddp,window[rank],active[rank],opt,device,collective=train.collective)
        value,audit=result[:2]
        def compare():
            if rank==0:
                assert abs(value-float(expected.detach()))<2e-5
                assert abs(audit['loss_metrics']['loss_gen']-float(eg.detach()))<2e-5
                assert abs(audit['loss_metrics']['loss_choice']-float(ec.detach()))<2e-5
                expected_samples=sum(int(v) for row in active for v in row)
                expected_tokens=sum(len(window[r][m]['post_audio_tokens_batch']['input_ids'][0])-1
                    for m in range(len(window[0])) for r in range(2) if active[r][m])
                assert audit['loss_counts']==dict(samples=expected_samples,target_tokens=expected_tokens)
                for n,p in wrapped.named_parameters():
                    torch.testing.assert_close(p,dict(ref.named_parameters())[n],rtol=4e-5,atol=3e-7,msg=n)
        train.collective('independent gen plus choice micro/rank mean',compare)
        optmod.set_lrs(opt,completed+1,g)
        if rank==0:optmod.set_lrs(ropt,completed+1,g)
    if rank==0:Path(config['reference_output']).write_text(json.dumps(dict(status='PASS',updates=2,empty_rank_excluded=True)))


if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text());variant=config['variant'];package=PACKAGES[variant]
    c=importlib.import_module(package+'.contract');train=importlib.import_module(package+'.train')
    optmod=importlib.import_module(package+'.optimization');checkpoint=importlib.import_module(package+'.checkpoint')
    torch.set_num_threads(1)
    options=dist.ProcessGroupGloo._Options();options._devices=[dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
    dist.init_process_group('gloo',pg_options=options)
    try:
        if len(sys.argv)>2 and sys.argv[2]=='reference':reference(config,variant,c,optmod,train)
        else:
            captured={};original_opt=train.build_optimizer;original_ddp=train.DistributedDataParallel;original_rng=checkpoint.restore_rng
            def capture_opt(*a,**kw):
                result=original_opt(*a,**kw);captured['opt']=result;return result
            def check_ddp(instance,*a,**kw):
                if config.get('resume_checkpoint'):
                    saved=torch.load(config['resume_checkpoint'],weights_only=True)
                    equal(saved['state_dict'],instance.state_dict());equal(saved['optimizer'],captured['opt'].state_dict())
                return original_ddp(instance,*a,**kw)
            def check_rng(state,device):original_rng(state,device);equal(state,checkpoint.rng_state(device))
            with patch.object(train,'build_optimizer',side_effect=capture_opt),patch.object(train,'DistributedDataParallel',side_effect=check_ddp),patch.object(checkpoint,'restore_rng',side_effect=check_rng):
                bundle=build_fixture(config['text_model_dir'],config['test_published_checkpoint'],variant)
                train.execute(config,torch.device('cpu'),model_bundle=bundle,stop_after=int(sys.argv[2]) if len(sys.argv)>2 else None)
    finally:dist.destroy_process_group()
