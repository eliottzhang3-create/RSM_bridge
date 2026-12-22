"""Real Gloo reducer and complete trainer; explicitly tiny native32/audio fixtures."""
import importlib.util
from pathlib import Path
import sys
import os
import sysconfig
from unittest.mock import patch
_dll_handles=[os.add_dll_directory(p) for p in os.environ.get('RSMOL_TEST_DLL_DIRS','').split(os.pathsep) if p] if os.name=='nt' else []
spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
find=importlib.util.find_spec
glob=Path.glob
def audio_glob(path,pattern,*a,**kw):
    if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):
        return iter(())
    return glob(path,pattern,*a,**kw)
with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):
    import torchaudio
import json
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import test_samsone356m_mesh_l14_28_epoch2_permute as range_tests
config=json.loads(Path(sys.argv[1]).read_text())
range_tests.configure(config['test_variant'])
tiny_bundle=range_tests.tiny_bundle
train,optimization,contract,checkpoint=range_tests.train,range_tests.optimization,range_tests.contract,range_tests.checkpoint
from samsone_spri_nonloop_gradient_reference import batch

def observed_dataset(config, original):
    from mizar_s3_data_prepare.io_utils import iter_rows
    from importlib import import_module
    rows=list(iter_rows(Path(config['data_dir'])/'train.json'))
    data=range_tests.data
    class ObservedDataset(original):
        def __getitem__(self,index):
            actual,features=super().__getitem__(index)
            epoch=getattr(self,'epoch',0)
            row=rows[index]
            if epoch==1 and range_tests.CFG['permute']:
                # Independently reconstruct ordered choices and gold by slots,
                # without calling the production permute_record/select_view.
                mapping=import_module(range_tests.PACKAGE+'.epoch_views').permutation(row['sample_key'],self.records.seal['binding']['dataset_seal'])
                new_gold=list(mapping).index(row['gold_option_index'])
                row=dict(row,input=row['question']+' '+' '.join(f'{c}) {row["choices"][i]}' for c,i in zip('abcd',mapping)),
                    answer='abcd'[new_gold]+row['answer'][1:])
            expected=data.encode_record(row,data.text_dataset(self.instance.model.text_model.tokenizer))
            for field in ('pre','post','response'):
                assert actual[field]==expected[field],(epoch,index,field)
            return actual,features
    return ObservedDataset

def reference(config):
    rank=dist.get_rank();device=torch.device('cpu')
    wrapped=tiny_bundle(config['text_model_dir'])[0]
    ddp=DistributedDataParallel(wrapped,broadcast_buffers=False,find_unused_parameters=False)
    g=contract.geometry(100,2,1,2);optimizer=optimization.build_optimizer(wrapped,g)
    ref=tiny_bundle(config['text_model_dir'])[0] if rank==0 else None
    refopt=optimization.build_optimizer(ref,g) if rank==0 else None
    a,b=batch([10,20,0]),batch([10,20,30,40,50,0])
    windows=[[[a,b],[b,a]],[[a],[b]]]
    flags=[[[True,True],[True,True]],[[True],[False]]]
    for completed,(window,active) in enumerate(zip(windows,flags)):
        if rank==0:
            refopt.zero_grad(set_to_none=True)
            losses=[]
            for micro in range(len(window[0])):
                values=[ref(window[r][micro]) for r in range(2) if active[r][micro]]
                losses.append(sum(values)/len(values))
            expected=sum(losses)/len(losses)
            expected.backward();torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.requires_grad],1.)
            refopt.step()
        dist.barrier()
        result=optimization.optimizer_update(ddp,window[rank],active[rank],optimizer,device,collective=train.collective)
        loss=result[0];routing=result[2] if len(result)==3 else None
        def compare():
            if rank==0:
                assert abs(loss-float(expected))<2e-5
                for n,p in wrapped.named_parameters():
                    torch.testing.assert_close(p,dict(ref.named_parameters())[n],rtol=3e-5,atol=3e-7,msg=n)
                expected_tokens=sum(52+len(window[r][micro]['post_audio_tokens_batch']['input_ids'][0])
                    for micro in range(len(window[0])) for r in range(2) if active[r][micro])
                if routing is not None:assert all(v['valid_tokens']==expected_tokens for v in routing.values())
        train.collective('independent microbatch-mean reference',compare)
        optimization.set_lrs(optimizer,completed+1,g)
        if rank==0:optimization.set_lrs(refopt,completed+1,g)
    if rank==0:Path(config['reference_output']).write_text(json.dumps({'status':'PASS','updates':2,'empty_rank_excluded':True}))

def equal(expected,actual):
    if torch.is_tensor(expected):assert torch.equal(expected,actual)
    elif isinstance(expected,dict):
        assert expected.keys()==actual.keys()
        for n in expected:equal(expected[n],actual[n])
    elif isinstance(expected,(list,tuple)):
        assert len(expected)==len(actual)
        for a,b in zip(expected,actual):equal(a,b)
    else:assert expected==actual

if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text());torch.set_num_threads(1)
    # Real local Gloo collectives; avoid corporate hostname/DNS interface selection.
    options=dist.ProcessGroupGloo._Options()
    options._devices=[dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
    dist.init_process_group('gloo',pg_options=options)
    try:
        if len(sys.argv)>2 and sys.argv[2]=='reference':reference(config)
        else:
            captured={};original_opt=train.build_optimizer;original_ddp=train.DistributedDataParallel
            original_rng=checkpoint.restore_rng
            def capture_opt(*a,**kw):
                result=original_opt(*a,**kw);captured['optimizer']=result;return result
            def check_ddp(instance,*a,**kw):
                if config.get('resume_checkpoint'):
                    saved=torch.load(config['resume_checkpoint'],weights_only=True)
                    equal(saved['state_dict'],instance.state_dict());equal(saved['optimizer'],captured['optimizer'].state_dict())
                return original_ddp(instance,*a,**kw)
            def check_rng(value,device):
                original_rng(value,device);equal(value,checkpoint.rng_state(device))
            with patch.object(train,'AudioDataset',observed_dataset(config,train.AudioDataset)),patch.object(train,'build_optimizer',side_effect=capture_opt),patch.object(train,'DistributedDataParallel',side_effect=check_ddp),patch.object(checkpoint,'restore_rng',side_effect=check_rng):
                bundle=tiny_bundle(config['text_model_dir'])
                if config.get('test_published_checkpoint'):
                    from test_samsone356m_mesh_l14_28_epoch2_permute import build_fixture_bundle
                    bundle=build_fixture_bundle(config['text_model_dir'],config['test_published_checkpoint'])
                train.execute(config,torch.device('cpu'),model_bundle=bundle,
                    stop_after=int(sys.argv[2]) if len(sys.argv)>2 else None)
    finally:dist.destroy_process_group()
