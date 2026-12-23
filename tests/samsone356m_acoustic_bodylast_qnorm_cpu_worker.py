"""Real two-rank trainer with independent text views and exact full-state restore."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch
_dll_handles=[os.add_dll_directory(p) for p in os.environ.get('RSMOL_TEST_DLL_DIRS','').split(os.pathsep) if p] if os.name=='nt' else []
spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
find=importlib.util.find_spec;glob=Path.glob
def audio_glob(path,pattern,*a,**kw):
    if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
    return glob(path,pattern,*a,**kw)
with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):import torchaudio
import torch
import torch.distributed as dist
import test_samsone356m_acoustic_bodylast_qnorm as tests
train,checkpoint,data,contract=tests.train,tests.checkpoint,tests.data,tests.contract


def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));torch.set_num_threads(1)
    options=dist.ProcessGroupGloo._Options();options._devices=[dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
    dist.init_process_group('gloo',pg_options=options)
    try:
        from mizar_s3_data_prepare.io_utils import iter_rows
        rows=list(iter_rows(Path(config['data_dir'])/'train.json'));parent=__import__('importlib').import_module(tests.PARENT.name+'.data')
        class ObservedDataset(data.AudioDataset):
            def __getitem__(self,index):
                actual,features=super().__getitem__(index);row=rows[index]
                if self.epoch==1:
                    order=__import__('importlib').import_module(tests.NAME+'.epoch_views').permutation(row['sample_key'],self.records.seal['binding']['dataset_seal'])
                    gold=list(order).index(row['gold_option_index'])
                    choices=[row['choices'][i] for i in order]
                    row=dict(row,choices=choices,gold_option_index=gold,gold_letter='abcd'[gold],
                        input=row['question']+' '+' '.join(f'{c}) {body}' for c,body in zip('abcd',choices)),
                        answer='abcd'[gold]+row['answer'][1:])
                expected=parent.encode_record(row,parent.text_dataset(self.instance.model.text_model.tokenizer))
                for field in ('pre','post','response'):assert actual[field]==expected[field],(self.epoch,index,field)
                assert not any(x>=0 and r for x,r in zip(actual['option_ids'],actual['response']))
                for slot,p in enumerate(actual['body_end_positions']):
                    assert p==max((j for j,x in enumerate(actual['body_token_ids']) if x==slot),default=-1)
                    assert p<0 or not actual['response'][p]
                return actual,features
        captured={};opt=train.build_optimizer;ddp=train.DistributedDataParallel;restore=checkpoint.restore_rng
        def capture(*a,**kw):
            result=opt(*a,**kw);assert not result.state
            assert all(group['lr']==contract.lr_at(0,a[1],group['role']) for group in result.param_groups)
            captured['optimizer']=result;return result
        def create(instance,*a,**kw):
            if config.get('resume_checkpoint'):
                value=torch.load(config['resume_checkpoint'],weights_only=True)
                equal(value['state_dict'],instance.state_dict());equal(value['optimizer'],captured['optimizer'].state_dict())
            return ddp(instance,*a,**kw)
        def rng(value,device):restore(value,device);equal(value,checkpoint.rng_state(device))
        with patch.object(train,'AudioDataset',ObservedDataset),patch.object(train,'build_optimizer',side_effect=capture),patch.object(train,'DistributedDataParallel',side_effect=create),patch.object(checkpoint,'restore_rng',side_effect=rng):
            bundle=tests.build_fixture_bundle(config['text_model_dir'],Path(config['test_published_checkpoint']))
            source=torch.load(config['test_published_checkpoint'],weights_only=True)
            equal(bundle[0].state_dict(),source['state_dict'])
            assert bundle[2]['source_step']==214 and not bundle[2]['rng_loaded']
            train.execute(config,torch.device('cpu'),model_bundle=bundle,stop_after=int(sys.argv[2]) if len(sys.argv)>2 else None)
    finally:dist.destroy_process_group()
