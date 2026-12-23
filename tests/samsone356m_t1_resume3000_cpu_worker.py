"""Actual original T1 Gloo producer and full-state continuation worker."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
from types import SimpleNamespace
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
import test_samsone356m_t1_resume3000 as tests


if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text());mode=sys.argv[2];stop=int(sys.argv[3]) or None
    torch.set_num_threads(1)
    options=dist.ProcessGroupGloo._Options();options._devices=[dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
    dist.init_process_group('gloo',pg_options=options)
    try:
        if mode=='source':
            bundle=tests.bundle(config['text_model_dir'],Path(config['test_published_checkpoint']))
            tests.oldt.execute(config,torch.device('cpu'),model_bundle=bundle,stop_after=stop)
        else:
            c,train,cp,staging=tests.contract,tests.train,tests.checkpoint,tests.staging
            c.SOURCE_STEP=config['test_source_step']
            c.geometry=lambda rows:config['test_geometry'].copy()
            from mizar_s3_data_prepare.io_utils import iter_rows
            rows=list(iter_rows(Path(config['data_dir'])/'train.json'))
            stage=Path(config['output_root'])/f'cpu-raw-rank-shared-{Path(sys.argv[1]).stem}'
            token='cpu-owner';rank=dist.get_rank()
            if rank==0:Path(config['output_root']).mkdir(parents=True,exist_ok=True)
            dist.barrier()
            original_dataset=train.AudioDataset;original_optimizer=train.build_optimizer;original_ddp=train.DistributedDataParallel
            original_rng=cp.restore_rng;captured={};staged=[]
            class ObservedDataset(original_dataset):
                def __getitem__(self,index):
                    assert self.local and (stage/'.owner.json').exists(),'audio before complete node staging'
                    actual,features=super().__getitem__(index)
                    expected=tests.oldd.encode_record(rows[index],tests.oldd.text_dataset(self.instance.model.text_model.tokenizer))
                    for field in ('pre','post','response'):assert actual[field]==expected[field],(self.epoch,index,field)
                    return actual,features
            def capture_opt(*a,**kw):
                value=original_optimizer(*a,**kw);captured['optimizer']=value;return value
            def ddp(instance,*a,**kw):
                path=config.get('resume_checkpoint') or config['source_checkpoint']
                value=torch.load(path,weights_only=True)
                tests.equal(value['state_dict'],instance.state_dict());tests.equal(value['optimizer'],captured['optimizer'].state_dict())
                return original_ddp(instance,*a,**kw)
            def restore(value,device):
                original_rng(value,device);tests.equal(value,cp.rng_state(device))
            raw=staging.Stager
            class ObservedStager(raw):
                def close(self):
                    super().close();assert self.complete and self.error is None
                    assert self.copied==len(self.entries);staged.append(True)
            with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(staging,'remaining_memory',return_value=None),patch.object(train,'Stager',ObservedStager),patch.object(train,'AudioDataset',ObservedDataset),patch.object(train,'build_optimizer',side_effect=capture_opt),patch.object(train,'DistributedDataParallel',side_effect=ddp),patch.object(cp,'restore_rng',side_effect=restore):
                bundle=tests.bundle(config['text_model_dir'],Path(config['test_published_checkpoint']))
                train.execute(config,torch.device('cpu'),stage_root=stage,stage_token=token,model_bundle=bundle,stop_after=stop)
                dist.barrier()
                if rank==0:
                    assert staged==[True]
                    assert stage.resolve().is_relative_to(Path(config['output_root']).resolve())
                    staging.cleanup(stage,token)
    finally:dist.destroy_process_group()
