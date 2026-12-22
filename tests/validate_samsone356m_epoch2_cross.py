"""Paired experiments, exact same permutation views, and foreign-resume rejection."""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from validate_samsone356m_mesh_core_range import bootstrap
from build_samsone356m_epoch2_ablation import VARIANTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import torch
    import test_samsone356m_epoch2_ablation as helpers
    from samsone_spri_nonloop_gradient_reference import batch
    modules={key:{name:importlib.import_module(cfg['package']+'.'+name)
        for name in ('contract','model','data','train','checkpoint','optimization')} for key,cfg in VARIANTS.items()}
    identities={key:m['contract'].code_identity() for key,m in modules.items()}
    sources=[Path(__file__),ROOT/'tests/test_samsone356m_epoch2_ablation.py',ROOT/'tests/build_samsone356m_epoch2_ablation.py']
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();started=time.monotonic()

    class Tests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.tmp=tempfile.TemporaryDirectory(prefix='s356-epoch2-cross-');cls.addClassCleanup(cls.tmp.cleanup)
            cls.folder=Path(cls.tmp.name);cls.text=cls.folder/'text';helpers.tokenizer_files(cls.text)
            cls.fixture=helpers.native_tests.fixture(cls.folder/'fixture',33)
        def build(self,key):helpers.configure(key);return helpers.tiny_bundle(self.text)[0]
        def test_t1_t2_identical_epoch_tokens_permutation_plan_lengths_and_audio(self):
            records={}
            for key in ('t1','t2','t3','t4'):
                d=modules[key]['data'];index=d.build_index(self.fixture.output,self.text,self.folder/key)
                records[key]=d.Records(index);self.addCleanup(records[key].close)
            for i in range(33):
                a,b,c,d=[records[key][i] for key in VARIANTS]
                self.assertEqual(a,b);self.assertEqual(c,d)
                self.assertEqual({k:v for k,v in a.items() if k!='epoch2'},c)
            self.assertEqual((records['t1'].root/'permutation_plan.jsonl').read_bytes(),(records['t2'].root/'permutation_plan.jsonl').read_bytes())
            self.assertEqual(records['t1'].seal['permutation_audit'],records['t2'].seal['permutation_audit'])
            self.assertEqual(records['t1'].seal['epoch_max_sequence_tokens'],records['t2'].seal['epoch_max_sequence_tokens'])
            for key in VARIANTS:self.assertEqual(records[key].seal['staging'],records['t1'].seal['staging'])
        def test_paired_seeds_order_initial_states_and_first_epoch_parent_equivalence(self):
            for a,b,seed in (('t1','t2',1234),('t3','t4',2026)):
                for epoch in range(2):
                    expected=torch.randperm(273,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
                    self.assertEqual(modules[a]['train'].epoch_order(273,epoch),expected)
                    self.assertEqual(modules[b]['train'].epoch_order(273,epoch),expected)
            for a,b in (('t1','t4'),('t2','t3')):
                first=self.build(a);other=self.build(b)
                for name,value in first.state_dict().items():self.assertTrue(torch.equal(value,other.state_dict()[name]))
                loss=first(batch([10,20,0]));other_loss=other(batch([10,20,0]))
                torch.testing.assert_close(loss,other_loss,rtol=0,atol=0)
                loss.backward();other_loss.backward()
                for (name,p),(oname,q) in zip(first.named_parameters(),other.named_parameters()):
                    self.assertEqual(name,oname)
                    if p.grad is not None:self.assertTrue(torch.equal(p.grad,q.grad),name)
                cfg=VARIANTS[a];parent=importlib.import_module(cfg['parent']+'.model')
                native,_,_=helpers.native_tests.parent_bundle(self.text,wrap=False)
                native.text_model.model.config.max_position_embeddings=8192
                if cfg['mesh']:importlib.import_module(cfg['parent']+'.recurrent').install(native.text_model.model)
                parent_wrapped=parent.TrainingModel(native)
                torch.testing.assert_close(first(batch([10,20,0])),parent_wrapped(batch([10,20,0])),rtol=0,atol=0)
        def test_all_routes_full_checkpoint_reject_cross_experiment_and_changed_policy(self):
            saved={};bundles={}
            for key,m in modules.items():
                c=m['contract'];wrapped=self.build(key);g=c.geometry(100,1,1,2)
                opt=m['optimization'].build_optimizer(wrapped,g)
                wrapped(batch([10,20,0])).backward();torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad],1.)
                opt.step();m['optimization'].set_lrs(opt,1,g)
                contract={'recipe':copy.deepcopy(c.RECIPE),'geometry':g}
                saved[key]=m['checkpoint'].payload(wrapped,opt,contract,1,[m['checkpoint'].rng_state(torch.device('cpu'))],m['model'].frozen_digest(wrapped))
                bundles[key]=(wrapped,opt,contract)
            for key,m in modules.items():
                wrapped,opt,c=bundles[key]
                self.assertEqual(m['checkpoint'].validate(saved[key],wrapped,opt,c),1)
                for other,value in saved.items():
                    if other==key:continue
                    with self.assertRaises(ValueError):m['checkpoint'].validate(value,wrapped,opt,c)
                    bad=copy.deepcopy(value);bad.update(schema_version=m['contract'].SCHEMA,route=m['contract'].ROUTE,stage=m['contract'].STAGE)
                    with self.assertRaises(ValueError):m['checkpoint'].validate(bad,wrapped,opt,c)
                for field,new in (('seed',777),('text_view_policy',{'epoch1':'original','epoch2':'other'})):
                    bad=copy.deepcopy(saved[key]);bad['contract']['recipe'][field]=new
                    bad['contract_sha256']=m['contract'].digest(bad['contract'])
                    with self.assertRaises(ValueError):m['checkpoint'].validate(bad,wrapped,opt,c)
                parent=importlib.import_module(VARIANTS[key]['parent']+'.checkpoint')
                with self.assertRaises(ValueError):parent.validate(saved[key],wrapped,opt,c)
        def test_private_tmpfs_roots_reject_other_three_and_old_parent(self):
            from pathlib import PurePosixPath
            from unittest.mock import patch
            class SafePath(PurePosixPath):
                def is_symlink(self):return False
                def resolve(self):return self
            for key,cfg in VARIANTS.items():
                stage=importlib.import_module(cfg['package']+'.staging')
                with patch.object(stage,'Path',SafePath):
                    own='/dev/shm/samsone356m_'+key+'_s2_owner'
                    self.assertEqual(str(stage.validate_root(own)),own)
                    for other in VARIANTS:
                        if other!=key:
                            with self.assertRaises(ValueError):stage.validate_root('/dev/shm/samsone356m_'+other+'_s2_owner')
                    with self.assertRaises(ValueError):stage.validate_root('/dev/shm/samsone356m_nonloop_direct_s2_owner')

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    stable=before==hashes() and identities=={key:m['contract'].code_identity() for key,m in modules.items()}
    ok=result.wasSuccessful() and not result.skipped and stable
    report=dict(status='PASS_LOCAL_CROSS' if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-started,3),source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identities=identities,
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],
        scope='Paired seeds/order; identical T1/T2 epoch views and permutation audit; original T3/T4 views; same-architecture initial states/loss/gradients and parent forward; learned full-checkpoint cross-experiment/policy rejection; private tmpfs admission. Tiny CPU fixtures only.',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_epoch2_cross_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
