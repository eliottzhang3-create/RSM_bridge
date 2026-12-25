"""Two Gloo ranks: real trainer, full local raw staging and strict state resume."""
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
import test_samsone356m_mesh_t123 as tests

if __name__=='__main__':
    tests.configure(int(sys.argv[1]));config=json.loads(Path(sys.argv[2]).read_text());stop=int(sys.argv[3]) or None
    torch.set_num_threads(1);options=dist.ProcessGroupGloo._Options();options._devices=[dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')]
    dist.init_process_group('gloo',pg_options=options)
    try:
        train,cp=tests.train,tests.checkpoint;dataset=train.AudioDataset;build_opt=train.build_optimizer;ddp=train.DistributedDataParallel;restore=cp.restore_rng
        captured={};stage=Path(config['output_root'])/('stage-'+Path(sys.argv[2]).stem)
        if dist.get_rank()==0:Path(config['output_root']).mkdir(parents=True,exist_ok=True)
        dist.barrier()
        class ObservedDataset(dataset):
            def __getitem__(self,index):
                assert self.local and (stage/'.owner.json').exists(),'audio must be staged before every read'
                return super().__getitem__(index)
        def opt(*a,**kw):
            value=build_opt(*a,**kw);assert not value.state;captured['optimizer']=value;return value
        def make_ddp(instance,*a,**kw):
            if config.get('resume_checkpoint'):
                value=torch.load(config['resume_checkpoint'],weights_only=True)
                tests.equal(value['state_dict'],instance.state_dict());tests.equal(value['optimizer'],captured['optimizer'].state_dict())
                assert value['text_epochs']==[1,2] and value['epochs']==2
            for n,p in instance.named_parameters():assert p.requires_grad==tests.model.trainable_name(n)
            return ddp(instance,*a,**kw)
        def rng(value,device):restore(value,device);tests.equal(value,cp.rng_state(device))
        with patch.object(tests.staging,'validate_root',lambda p:Path(p)),patch.object(tests.staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(tests.staging,'remaining_memory',return_value=None),patch.object(train,'AudioDataset',ObservedDataset),patch.object(train,'build_optimizer',side_effect=opt),patch.object(train,'DistributedDataParallel',side_effect=make_ddp),patch.object(cp,'restore_rng',side_effect=rng):
            bundle=tests.build_fixture_bundle(config['text_model_dir'],Path(config['test_source']))
            train.execute(config,torch.device('cpu'),stage_root=stage,stage_token='cpu-owner',model_bundle=bundle,stop_after=stop)
            dist.barrier()
            if dist.get_rank()==0:tests.staging.cleanup(stage,'cpu-owner')
    finally:dist.destroy_process_group()
