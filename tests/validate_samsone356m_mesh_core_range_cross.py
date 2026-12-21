"""Cross-range tensor equality and full-checkpoint rejection, offline CPU only."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    args=parser.parse_args();bootstrap(args.dependency_dir)
    import torch
    import test_samsone356m_mesh_core_range as base
    keys=['l10_24','l10_28','l14_24','l14_28']
    modules={k:{n:importlib.import_module('samsone356m_mesh_'+k+'x2_stage2_from_released.'+n)
        for n in ('contract','recurrent','model','optimization','checkpoint','train')} for k in keys}
    identities={k:m['contract'].code_identity() for k,m in modules.items()}
    own=[Path(__file__),ROOT/'tests/test_samsone356m_mesh_core_range.py',ROOT/'tests/validate_samsone356m_mesh_core_range.py']
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in own}
    before=hashes();started=time.monotonic()

    class CrossTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.tmp=tempfile.TemporaryDirectory(prefix='mesh-core-cross-');cls.addClassCleanup(cls.tmp.cleanup)
            cls.text=Path(cls.tmp.name)/'text';base.tokenizer_files(cls.text)
        def build(self,key):
            m=modules[key];native,_,_=base.parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            m['recurrent'].install(native.text_model.model)
            return m['model'].TrainingModel(native)
        def test_identical_initial_tensors_routers_optimizer_lrs_and_only_range_recipe_differs(self):
            original=modules['l14_28']['contract'];reference=self.build('l14_28');expected=reference.state_dict()
            ignore={'route','logical_layers','layer_trace','core_indices','core_start_layer','core_end_layer'}
            common={n:v for n,v in original.RECIPE.items() if n not in ignore}
            for key,m in modules.items():
                c=m['contract'];wrapped=self.build(key)
                self.assertEqual({n:v for n,v in c.RECIPE.items() if n not in ignore},common)
                self.assertEqual(c.PEAKS,original.PEAKS);self.assertEqual(c.DECAYS,original.DECAYS)
                self.assertEqual(c.DEFAULT_CHECKPOINT,original.DEFAULT_CHECKPOINT)
                self.assertEqual(c.PUBLISHED_SHA256,original.PUBLISHED_SHA256);self.assertEqual(c.DEFAULT_DATA,original.DEFAULT_DATA)
                self.assertEqual(set(wrapped.state_dict()),set(expected))
                for name,value in wrapped.state_dict().items():self.assertTrue(torch.equal(value,expected[name]),(key,name))
                g=c.geometry(272824);self.assertEqual(g,original.geometry(272824))
                for i in range(g['total_steps']+1):self.assertEqual(c.lrs_at(i,g),original.lrs_at(i,g))
                opt=m['optimization'].build_optimizer(wrapped,g)
                refopt=modules['l14_28']['optimization'].build_optimizer(reference,g)
                self.assertFalse(opt.state)
                self.assertEqual(m['checkpoint'].inventory(wrapped,opt),modules['l14_28']['checkpoint'].inventory(reference,refopt))
                wrapped(base.batch([10,20,0]))
                start,end=map(int,key[1:].split('_'))
                expected_trace=tuple(range(start-1))+tuple(range(start-1,end))*2+tuple(range(end,32))
                self.assertEqual(wrapped.audio_lm.text_model.model.model.last_layer_trace,expected_trace)
        def test_cross_range_full_resume_rejected_despite_identical_state_shapes(self):
            bundles={};saved={}
            for key,m in modules.items():
                wrapped=self.build(key);c=m['contract'];g=c.geometry(100,1,1,2)
                opt=m['optimization'].build_optimizer(wrapped,g)
                wrapped(base.batch([10,20,0])).backward()
                torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad],1.)
                opt.step();m['optimization'].set_lrs(opt,1,g)
                contract={'recipe':c.RECIPE,'geometry':g}
                saved[key]=m['checkpoint'].payload(wrapped,opt,contract,1,[m['checkpoint'].rng_state(torch.device('cpu'))],m['model'].frozen_digest(wrapped))
                bundles[key]=(wrapped,opt,contract)
            for target,m in modules.items():
                wrapped,opt,c=bundles[target]
                self.assertEqual(m['checkpoint'].validate(saved[target],wrapped,opt,c),1)
                for source,value in saved.items():
                    if source==target:continue
                    with self.assertRaises(ValueError):m['checkpoint'].validate(value,wrapped,opt,c)
                    spoof=copy.deepcopy(value)
                    spoof.update(schema_version=m['contract'].SCHEMA,route=m['contract'].ROUTE,stage=m['contract'].STAGE)
                    with self.assertRaises(ValueError):m['checkpoint'].validate(spoof,wrapped,opt,c)
                bad=copy.deepcopy(saved[target]);bad['contract']['recipe']['core_indices']=[0]
                bad['contract_sha256']=m['contract'].digest(bad['contract'])
                with self.assertRaises(ValueError):m['checkpoint'].validate(bad,wrapped,opt,c)

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CrossTests))
    stable=before==hashes() and identities=={k:m['contract'].code_identity() for k,m in modules.items()}
    ok=result.wasSuccessful() and not result.skipped and stable
    report=dict(status='PASS_LOCAL_CROSS' if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-started,3),source_stable_during_tests=stable,
        code_identities=identities,source_raw_sha256=hashes(),
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],
        scope='Four routes including unchanged original457, real tiny32 tensors/forward/Adam/full checkpoint validation; CPU fixtures only.',
        cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_mesh_core_range_cross_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:report[n] for n in ('status','tests','skipped','seconds','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
