"""Cross-route contracts and explicit Stage2 source safety; synthetic tiny states only."""
import copy
import importlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE='samsone356m_mesh_l14_28x2'
EXPECTED={
    4: {'write_pre':[0.,5.,0.,0.], 'read_pre':[0.,4.8,-2.5,-2.5],
        'write_0':[0.,0.,5.,0.], 'read_0':[0.,4.8,1.85,-2.],
        'write_1':[0.,0.,0.,5.], 'read_final':[-.5,-.5,4.,1.5]},
    6: {'write_pre':[0.,5.,0.,0.,-.6,-.8], 'read_pre':[0.,4.8,-2.5,-2.5,-3.1,-3.3],
        'write_0':[0.,0.,5.,0.,-.8,-.6], 'read_0':[0.,4.8,1.85,-2.,-2.8,-2.6],
        'write_1':[0.,0.,0.,5.,-.6,-.8], 'read_final':[-.5,-.5,4.,1.5,-1.1,-1.3]},
}
SAFER_B4 = {
    'write_pre':[0.,5.5,0.,0.], 'read_pre':[0.,5.2,-3.,-3.],
    'write_0':[0.,0.,5.5,0.], 'read_0':[0.,5.,1.5,-2.5],
    'write_1':[0.,0.,0.,5.5], 'read_final':[-1.,-1.,4.2,1.2],
}


def expected_bias(slots,stage):
    # Stage2's temporary constructor values are overwritten by trained state.
    return SAFER_B4 if (slots,stage)==(4,1) else EXPECTED[slots]


def modules(slots,stage):
    name=BASE+f'_{slots}slot'+('_stage2' if stage==2 else '')
    return importlib.import_module(name+'.contract'),importlib.import_module(f'test_samsone356m_mesh_b{slots}_stage{stage}')


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        from test_samsone356m_s2_full_finetune import tokenizer_files
        self.tmp=tempfile.TemporaryDirectory(prefix='mesh-slot-isolation-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';tokenizer_files(self.text)

    def test_exact_user_bias_four_contracts_and_original_recipe_alignment(self):
        schemas=[];routes=[];stages=[]
        for slots in (4,6):
            for stage in (1,2):
                c,_=modules(slots,stage)
                ref=importlib.import_module(BASE+('_stage2' if stage==2 else '')+'.contract')
                self.assertEqual(c.ROUTER_INIT_BIAS,expected_bias(slots,stage))
                if (slots,stage)==(4,1):
                    self.assertIs(c.ROUTER_INIT_BIAS,c.ROUTER_INIT_BIAS_B4_SAFER)
                self.assertEqual(c.MEMORY_SLOTS,slots);self.assertEqual(c.ROUTER_COUNT,6)
                self.assertEqual(c.ADDED_ROUTER_PARAMETERS,{4:23064,6:34596}[slots])
                self.assertEqual(c.SCHEMA,{(4,1):458,(4,2):459,(6,1):460,(6,2):461}[slots,stage])
                self.assertEqual(c.STAGE,f'MESH_B{slots}_STAGE{stage}')
                self.assertEqual(c.ROUTE,c.PACKAGE.name+'_fp32_2epochs_gbs128_v1')
                exceptions={'route','memory_slots','added_parameters','memory','write','router_bias_init','initialization'}
                for key in set(c.RECIPE)|set(ref.RECIPE):
                    if key not in exceptions:self.assertEqual(c.RECIPE[key],ref.RECIPE[key],key)
                g=c.geometry(1477384 if stage==1 else 272824)
                self.assertEqual(g,ref.geometry(g['rows']))
                self.assertEqual(c.PEAKS,ref.PEAKS);self.assertEqual(c.DECAYS,ref.DECAYS)
                for step in range(g['total_steps']+1):self.assertEqual(c.lrs_at(step,g),ref.lrs_at(step,g))
                schemas.append(c.SCHEMA);routes.append(c.ROUTE);stages.append(c.STAGE)
                for filename in ('data.py','native_text.py','native_preprocessing.py','initialization.py','smoke.py','train.py'):
                    original=(ref.PACKAGE/filename).read_text(encoding='utf-8')
                    copied=(c.PACKAGE/filename).read_text(encoding='utf-8')
                    self.assertEqual(copied,original.replace(ref.PACKAGE.name,c.PACKAGE.name),filename)
        for values in (schemas,routes,stages):self.assertEqual(len(set(values)),4)

    def test_slot_stats_shape_probabilities_entropy_and_empty_rank_exclusion(self):
        for slots in (4,6):
            c,t=modules(slots,1);wrapped,_,_=t.tiny_bundle(self.text)
            core=wrapped.audio_lm.text_model.model.model
            x=torch.randn(2,5,16);mask=torch.tensor([[1]*5,[1]*3+[0]*2])
            core(inputs_embeds=x,attention_mask=mask,use_cache=False)
            self.assertEqual(tuple(core.last_router_stats.shape),(6,slots+2))
            for (name,bias),row in zip(expected_bias(slots,1).items(),core.last_router_stats):
                probabilities=torch.softmax(torch.tensor(bias,dtype=torch.float32),-1).double()
                torch.testing.assert_close(row[:slots],probabilities*8,rtol=1e-6,atol=1e-7)
                self.assertEqual(float(row[-1]),8.)
                self.assertAlmostEqual(float(row[slots]/8),float(-(probabilities*probabilities.log()).sum()),places=6)
            core.record_real=False
            core(inputs_embeds=x,attention_mask=mask,use_cache=False)
            self.assertEqual(int(core.last_router_stats.count_nonzero()),0)

    def test_stage2_missing_source_rejected_and_preview_quotes_explicit_path(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        for slots in (4,6):
            c,t=modules(slots,2)
            self.assertIsNone(c.DEFAULT_CHECKPOINT)
            parser=t.preflight.options()
            action=next(a for a in parser._actions if a.dest=='checkpoint');self.assertTrue(action.required)
            with self.assertRaisesRegex(ValueError,'--checkpoint'):
                t.preflight.prepare(type('Args',(),{'checkpoint':None})())
            script=c.ROOT/('run_'+c.PACKAGE.name+'_3090.sh')
            env={**os.environ,'RSMOL_CONDA_BASE':'/must-not-be-accessed'}
            for args in ([],['--check-args'],['--preflight-only'],['--checkpoint','']):
                r=subprocess.run([bash,str(script),*args],capture_output=True,text=True,env=env)
                self.assertEqual(r.returncode,2,r.stderr);self.assertIn('required: --checkpoint',r.stderr)
                self.assertNotIn('conda.sh',r.stderr)
            source=f'/not present/B{slots} stage1/formal/checkpoints/model--step-23086.ckpt'
            r=subprocess.run([bash,str(script),'--checkpoint',source,'--check-args'],capture_output=True,text=True,env=env)
            self.assertEqual(r.returncode,0,r.stderr);self.assertIn('checkpoint='+source+'\n',r.stdout)
            self.assertIn(f'slots{slots} routers6 params{c.ADDED_ROUTER_PARAMETERS}',r.stdout)
            self.assertNotIn('formal_20261217',r.stdout)

    def test_stage2_rejects_4_5_6_slot_foreign_stage_and_bias_before_mutating_model(self):
        from test_samsone356m_mesh_stage2 import source_fixture as five_source
        paths={};saved={}
        for slots in (4,6):
            c,t=modules(slots,2);paths[slots]=self.folder/f'b{slots}.ckpt'
            _,_,saved[slots]=t.source_fixture(self.text,paths[slots])
        paths[5]=self.folder/'b5.ckpt';five_source(self.text,paths[5])
        for slots in (4,6):
            c,t=modules(slots,2);loader=importlib.import_module(c.PACKAGE.name+'.stage1_source')
            destination,_,_=t.tiny_bundle(self.text)
            before={n:v.clone() for n,v in destination.state_dict().items()}
            for other,path in paths.items():
                if other==slots:continue
                with self.assertRaises(ValueError):loader.restore_stage1(destination,path)
                for n,v in destination.state_dict().items():self.assertTrue(torch.equal(v,before[n]),n)
            parent,_=modules(slots,1)
            mutations=[lambda v:v.update(stage=c.STAGE),lambda v:v.update(stage='MESH'),
                lambda v:v['contract']['recipe']['router_bias_init']['read_final'].__setitem__(0,999.),
                lambda v:v['contract']['recipe'].update(memory_slots=5),
                lambda v:v['contract']['initialization'].update(sha256='0'*64)]
            if slots==4:
                # A valid-looking original B4 source must not impersonate SAFER.
                mutations.append(lambda v:v['contract']['recipe'].update(router_bias_init=copy.deepcopy(EXPECTED[4])))
            for mutate in mutations:
                bad=copy.deepcopy(saved[slots]);mutate(bad);bad['contract_sha256']=c.digest(bad['contract'])
                path=self.folder/'wrong.ckpt';torch.save(bad,path)
                with self.assertRaises(ValueError):loader.restore_stage1(destination,path)
                for n,v in destination.state_dict().items():self.assertTrue(torch.equal(v,before[n]),n)
            # Even forged matching metadata cannot load wrong-shaped foreign tensors.
            other=6 if slots==4 else 4
            bad=copy.deepcopy(saved[slots]);bad['state_dict']=saved[other]['state_dict']
            path=self.folder/'forged.ckpt';torch.save(bad,path)
            with self.assertRaisesRegex(ValueError,'tensor'):loader.restore_stage1(destination,path)
            for n,v in destination.state_dict().items():self.assertTrue(torch.equal(v,before[n]),n)

    def test_resume_rejects_every_foreign_route_and_stage(self):
        values={};models={};optimizers={};contracts={}
        for slots in (4,6):
            for stage in (1,2):
                c,t=modules(slots,stage);wrapped,_,_=t.tiny_bundle(self.text)
                g=c.geometry(100,1,1,2);opt=t.optimization.build_optimizer(wrapped,g)
                t.local_update(wrapped,[t.batch([10,20,0])],[True],opt);t.optimization.set_lrs(opt,1,g)
                contract=dict(recipe=c.RECIPE,geometry=g,source=f'fixture-B{slots}-S{stage}')
                value=t.checkpoint.payload(wrapped,opt,contract,1,[t.checkpoint.rng_state(torch.device('cpu'))],t.model.frozen_digest(wrapped))
                key=slots,stage;values[key]=value;models[key]=wrapped;optimizers[key]=opt;contracts[key]=contract
        for key,value in values.items():
            c,t=modules(*key)
            self.assertEqual(t.checkpoint.validate(value,models[key],optimizers[key],contracts[key]),1)
            for other,foreign in values.items():
                if other!=key:
                    with self.assertRaises(ValueError):t.checkpoint.validate(foreign,models[key],optimizers[key],contracts[key])
                    bad=copy.deepcopy(value);bad['stage']=foreign['stage']
                    with self.assertRaises(ValueError):t.checkpoint.validate(bad,models[key],optimizers[key],contracts[key])

    def test_entry_modules_log_output_cache_and_tmpfs_paths_are_distinct(self):
        prefixes=set()
        for slots in (4,6):
            for stage in (1,2):
                c,t=modules(slots,stage)
                shell=(c.ROOT/('run_'+c.PACKAGE.name+'_3090.sh')).read_text(encoding='utf-8')
                run=(c.PACKAGE/'run.sh').read_text(encoding='utf-8')
                self.assertIn('-m '+c.PACKAGE.name+'.preflight',shell)
                self.assertIn(c.PACKAGE.name+'/run.sh',shell)
                self.assertIn('log/'+c.PACKAGE.name,shell);self.assertIn(c.ROUTE+'/index_cache',shell)
                self.assertIn(c.ROUTE+'/formal_',shell);self.assertIn('-m '+c.PACKAGE.name+'.train',run)
                prefix=f'samsone356m_mesh_b{slots}_s{stage}_';prefixes.add(prefix)
                self.assertIn('/dev/shm/'+prefix+'$TOKEN',run)
                self.assertIn('"'+prefix+'"',(c.PACKAGE/'staging.py').read_text(encoding='utf-8'))
                if stage==2:
                    source=(c.PACKAGE/'stage1_source.py').read_text(encoding='utf-8')
                    self.assertIn('from '+BASE+f'_{slots}slot.contract import',source)
                    self.assertIn(BASE+f'_{slots}slot/contract.py',(c.PACKAGE/'contract.py').read_text(encoding='utf-8'))
        self.assertEqual(len(prefixes),4)
