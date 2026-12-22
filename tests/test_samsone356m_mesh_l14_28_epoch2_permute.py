"""Isolated MeSH47: original47 equivalence and exact T2 epoch views, tiny CPU."""
import copy
import importlib
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import test_samsone356m_epoch2_ablation as base
from build_samsone356m_mesh_l14_28_epoch2_permute import NAME,SCHEMA,EXPERIMENT,PREFIX

KEY='l14_28_epoch2_permute'
CFG=dict(package=NAME,parent='samsone356m_mesh_l14_28x2_stage2_from_released',schema=SCHEMA,seed=1234,permute=True,mesh=True)
ROOT=Path(__file__).resolve().parents[1]


def configure(key=None):
    base.VARIANTS[KEY]=CFG
    base.configure(KEY)
    base.mesh_tests.EXPECTED_START,base.mesh_tests.EXPECTED_END,base.mesh_tests.EXPECTED_SCHEMA=14,28,SCHEMA
    base.mesh_tests.VARIANT='l14_28'
    for name in ('PACKAGE','contract','model','data','optimization','checkpoint','train','smoke','staging'):
        globals()[name]=getattr(base,name)


def tiny_bundle(text):return base.tiny_bundle(text)
def build_fixture_bundle(text,path):return base.build_fixture_bundle(text,path)


def case():
    configure()
    parent_case=base.case(KEY)
    configure()
    class Tests(parent_case):
        def launch(self,config,stop=None,mode=None):
            # Reuse the real two-process launcher, substituting only this
            # delivery's worker path. Parent test files remain untouched.
            original=base.subprocess.Popen
            def worker(command,*args,**kwargs):
                command=[str(ROOT/'tests/samsone356m_mesh_l14_28_epoch2_permute_cpu_worker.py')
                    if Path(str(value)).name=='samsone356m_epoch2_cpu_worker.py' else value for value in command]
                return original(command,*args,**kwargs)
            with patch.object(base.subprocess,'Popen',side_effect=worker):
                return base.NewTests.launch(self,config,stop,mode)

        def test_exact_recipe_lr_seed_sampling_and_parent_algorithms(self):
            t2=importlib.import_module('samsone356m_t2_mesh_l14_24_epoch2_permute.contract')
            original=importlib.import_module(CFG['parent']+'.contract')
            self.assertEqual((contract.CORE_START,contract.CORE_STOP,contract.LOGICAL_LAYERS),(13,28,47))
            self.assertEqual(contract.TRACE,tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32)))
            self.assertEqual(contract.TRACE,original.TRACE)
            self.assertEqual(contract.SCHEMA,SCHEMA);self.assertEqual(contract.RECIPE['experiment_id'],EXPERIMENT)
            self.assertEqual(contract.SEED,1234)
            ignore={'route','experiment_id','logical_layers','layer_trace','core_indices','core_end_layer'}
            self.assertEqual({n:v for n,v in contract.RECIPE.items() if n not in ignore},
                {n:v for n,v in t2.RECIPE.items() if n not in ignore})
            self.assertEqual(contract.DEFAULT_CHECKPOINT,t2.DEFAULT_CHECKPOINT)
            self.assertEqual(contract.DEFAULT_DATA,t2.DEFAULT_DATA)
            self.assertEqual(contract.PUBLISHED_SHA256,t2.PUBLISHED_SHA256)
            g=contract.geometry(272824)
            for i in range(g['total_steps']+1):
                self.assertEqual(contract.lrs_at(i,g),t2.lrs_at(i,g));self.assertEqual(contract.lrs_at(i,g),original.lrs_at(i,g))
            other=importlib.import_module('samsone356m_t2_mesh_l14_24_epoch2_permute.train')
            for epoch in range(2):
                order=train.epoch_order(g['rows'],epoch);self.assertEqual(order,other.epoch_order(g['rows'],epoch))
                for update in range(g['steps_per_epoch']):
                    for rank in range(8):self.assertEqual(train.update_indices(order,update,rank,g),other.update_indices(order,update,rank,g))
            for name in ('data.py','epoch_views.py','train.py','initialization.py','optimization.py','checkpoint.py',
                'native_text.py','native_preprocessing.py','smoke.py'):
                self.assertEqual((contract.PACKAGE/name).read_bytes(),(t2.PACKAGE/name).read_bytes(),name)

        def test_exact_t2_permutation_plan_tokens_statistics_paths_and_lengths(self):
            f=base.source.fixture(self.folder,33)
            t2=importlib.import_module('samsone356m_t2_mesh_l14_24_epoch2_permute.data')
            left=data.Records(data.build_index(f.output,self.text,self.folder/'ours'));self.addCleanup(left.close)
            right=t2.Records(t2.build_index(f.output,self.text,self.folder/'t2'));self.addCleanup(right.close)
            for i in range(33):self.assertEqual(left[i],right[i])
            self.assertEqual((left.root/'permutation_plan.jsonl').read_bytes(),(right.root/'permutation_plan.jsonl').read_bytes())
            for field in ('permutation_audit','epoch_max_sequence_tokens','epoch_longest_rows','longest_row','longest_epoch','staging'):
                self.assertEqual(left.seal[field],right.seal[field],field)
            self.assertNotEqual(left.root,right.root)
            self.assertNotEqual(left.seal['binding']['code'],right.seal['binding']['code'])

        def test_initial_state_loss_gradients_and_adam_update_equal_original_l14_28(self):
            original_model=importlib.import_module(CFG['parent']+'.model')
            original_recurrent=importlib.import_module(CFG['parent']+'.recurrent')
            original_optimization=importlib.import_module(CFG['parent']+'.optimization')
            wrapped=tiny_bundle(self.text)[0]
            native,_,_=base.mesh_tests.parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            original_recurrent.install(native.text_model.model)
            reference=original_model.TrainingModel(native)
            for name,value in wrapped.state_dict().items():self.assertTrue(torch.equal(value,reference.state_dict()[name]),name)
            from samsone_spri_nonloop_gradient_reference import batch
            actual=wrapped(base.batch([10,20,30,0]));expected=reference(batch([10,20,30,0]))
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            actual.backward();expected.backward()
            for (name,p),(other,q) in zip(wrapped.named_parameters(),reference.named_parameters()):
                self.assertEqual(name,other)
                if p.grad is None:self.assertIsNone(q.grad)
                else:self.assertTrue(torch.equal(p.grad,q.grad),name)
            g=contract.geometry(100,1,1,2)
            opt=optimization.build_optimizer(wrapped,g);refopt=original_optimization.build_optimizer(reference,g)
            for model_,optimizer_ in ((wrapped,opt),(reference,refopt)):
                torch.nn.utils.clip_grad_norm_([p for p in model_.parameters() if p.requires_grad],1.);optimizer_.step()
            for name,value in wrapped.state_dict().items():self.assertTrue(torch.equal(value,reference.state_dict()[name]),name)

        def test_foreign_full_resume_and_spoofed_range_policy_seed_rejected(self):
            from samsone_spri_nonloop_gradient_reference import batch
            bundles={};saved={}
            for name in (NAME,'samsone356m_t2_mesh_l14_24_epoch2_permute',CFG['parent']):
                modules={n:importlib.import_module(name+'.'+n) for n in ('model','recurrent','optimization','contract','checkpoint')}
                native,_,_=base.mesh_tests.parent_bundle(self.text,wrap=False)
                native.text_model.model.config.max_position_embeddings=8192;modules['recurrent'].install(native.text_model.model)
                wrapped=modules['model'].TrainingModel(native);c=modules['contract'];g=c.geometry(100,1,1,2)
                opt=modules['optimization'].build_optimizer(wrapped,g)
                wrapped(batch([10,20,0])).backward();opt.step();modules['optimization'].set_lrs(opt,1,g)
                bind={'recipe':copy.deepcopy(c.RECIPE),'geometry':g}
                saved[name]=modules['checkpoint'].payload(wrapped,opt,bind,1,[modules['checkpoint'].rng_state(torch.device('cpu'))],modules['model'].frozen_digest(wrapped))
                bundles[name]=(modules,wrapped,opt,bind)
            modules,wrapped,opt,bind=bundles[NAME]
            self.assertEqual(checkpoint.validate(saved[NAME],wrapped,opt,bind),1)
            for other,value in saved.items():
                if other==NAME:continue
                with self.assertRaises(ValueError):checkpoint.validate(value,wrapped,opt,bind)
                spoof=copy.deepcopy(value);spoof.update(schema_version=SCHEMA,route=contract.ROUTE,stage=contract.STAGE)
                with self.assertRaises(ValueError):checkpoint.validate(spoof,wrapped,opt,bind)
                foreign,model_,opt_,bind_=bundles[other]
                with self.assertRaises(ValueError):foreign['checkpoint'].validate(saved[NAME],model_,opt_,bind_)
            for field,new in (('core_end_layer',24),('seed',2026),('text_view_policy',{'epoch1':'original','epoch2':'original'})):
                bad=copy.deepcopy(saved[NAME]);bad['contract']['recipe'][field]=new
                bad['contract_sha256']=contract.digest(bad['contract'])
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,bind)

        def test_private_staging_root_admission_and_wrapper_code_identity(self):
            from pathlib import PurePosixPath
            class SafePath(PurePosixPath):
                def is_symlink(self):return False
                def resolve(self):return self
            with patch.object(staging,'Path',SafePath):
                own='/dev/shm/'+PREFIX+'owner';self.assertEqual(str(staging.validate_root(own)),own)
                for foreign in ('samsone356m_t2_s2_owner','samsone356m_mesh_direct_s2_owner',
                    'samsone356m_t1_s2_owner','samsone356m_mesh_core_l14_24_s2_owner'):
                    with self.assertRaises(ValueError):staging.validate_root('/dev/shm/'+foreign)
            script=contract.ROOT/('run_'+NAME+'_3090.sh')
            identity=contract.code_identity();read=Path.read_bytes
            with patch.object(Path,'read_bytes',lambda p:read(p)+(b'\n# identity probe\n' if p==script else b'')):
                self.assertNotEqual(identity,contract.code_identity())
    return Tests
