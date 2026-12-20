"""Cross-variant checks for in-place public launchers and fresh direct-S2 state."""
import copy
import importlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import torch
from build_samsone356m_mesh_direct_variants import VARIANTS

ROOT=Path(__file__).resolve().parents[1]
EXPECTED={
 'l2_b4':{'write_pre':[0.,5.5,0.,0.],'read_pre':[0.,5.2,-3.,-3.],
   'write_0':[0.,0.,5.5,0.],'read_0':[0.,5.,1.5,-2.5],
   'write_1':[0.,0.,0.,5.5],'read_final':[-1.,-1.,4.2,1.2]},
 'l2_b6':{'write_pre':[0.,5.,0.,0.,-.6,-.8],'read_pre':[0.,4.8,-2.5,-2.5,-3.1,-3.3],
   'write_0':[0.,0.,5.,0.,-.8,-.6],'read_0':[0.,4.8,1.85,-2.,-2.8,-2.6],
   'write_1':[0.,0.,0.,5.,-.6,-.8],'read_final':[-.5,-.5,4.,1.5,-1.1,-1.3]},
 'l3_b6':{'write_pre':[0.,5.,0.,0.,0.,0.],'read_pre':[0.,4.8,-2.5,-2.5,-2.5,-2.5],
   'write_0':[0.,0.,5.,0.,0.,0.],'read_0':[0.,4.8,1.85,-2.,-2.,-2.],
   'write_1':[0.,0.,0.,5.,0.,0.],'read_1':[0.,4.8,1.2,1.85,-2.,-2.],
   'write_2':[0.,0.,0.,0.,5.,0.],'read_final':[-.5,-.5,4.,1.4,1.1,-.5]},
}


def modules(key):
    return (importlib.import_module(VARIANTS[key]['package']+'.contract'),
            importlib.import_module('test_samsone356m_mesh_direct_s2_'+key))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        from test_samsone356m_s2_full_finetune import tokenizer_files
        self.tmp=tempfile.TemporaryDirectory(prefix='mesh-direct-three-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';tokenizer_files(self.text)

    def test_exact_bias_architecture_and_all_s2_lr_updates_match_five_slot_reference(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released import contract as five
        schemas=set();routes=set();stages=set()
        for key,v in VARIANTS.items():
            c,_=modules(key)
            self.assertEqual(c.ROUTER_INIT_BIAS,EXPECTED[key]);self.assertEqual(c.ROUTER_INIT_NAME,v['bias'])
            self.assertEqual(c.TRACE,tuple(range(13))+tuple(range(13,28))*v['loops']+tuple(range(28,32)))
            self.assertEqual((len(c.TRACE),c.MEMORY_SLOTS,c.ROUTER_COUNT,c.ADDED_ROUTER_PARAMETERS),
                (v['logical'],v['slots'],v['routers'],v['parameters']))
            self.assertEqual(c.ENTRYPOINT,v['entry']);self.assertEqual(c.SCHEMA,v['schema'])
            self.assertTrue(c.DEFAULT_DATA.endswith('/data/Mizar/s2_samsone_paths_filtered_v2'))
            self.assertEqual(c.DEFAULT_CHECKPOINT,five.DEFAULT_CHECKPOINT);self.assertEqual(c.PUBLISHED_SHA256,five.PUBLISHED_SHA256)
            self.assertEqual(c.PEAKS,five.PEAKS);self.assertEqual(c.DECAYS,five.DECAYS)
            self.assertEqual(c.geometry(272824),five.geometry(272824));g=c.geometry(272824)
            self.assertEqual((g['total_steps'],g['warmup_steps'],g['last_update_rows']),(4264,214,56))
            for step in range(g['total_steps']+1):self.assertEqual(c.lrs_at(step,g),five.lrs_at(step,g))
            self.assertEqual(c.RECIPE['core_indices'],list(range(13,28)));self.assertEqual(c.RECIPE['epochs'],2)
            self.assertIn('skip project Stage1',c.RECIPE['initialization'])
            self.assertIn('full original direct answer',c.RECIPE['sequence'])
            self.assertNotIn('EXPECTED_ROWS',vars(c));self.assertNotIn('DEFAULT_BASE_CHECKPOINT',vars(c))
            schemas.add(c.SCHEMA);routes.add(c.ROUTE);stages.add(c.STAGE)
        self.assertEqual((len(schemas),len(routes),len(stages)),(3,3,3))

    def test_three_original_public_entries_preview_direct_s2_without_asset_access(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        env={**os.environ,'RSMOL_CONDA_BASE':'/must-not-be-accessed'}
        for key,v in VARIANTS.items():
            c,_=modules(key);script=c.ROOT/c.ENTRYPOINT
            result=subprocess.run([bash,str(script),'--check-args'],capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,0,result.stderr)
            for value in (c.DEFAULT_DATA,c.DEFAULT_CHECKPOINT,c.ROUTE,'runtime='+v['package'],
                'router_init='+v['bias'],'direct_S2','skip_project_stage1','epochs2 GBS128 micro4 GA4',
                f"L14-28x{v['loops']} physical32 logical{v['logical']} slots{v['slots']} routers{v['routers']} params{v['parameters']}",
                'projector3e-5 LM5e-5 routers1e-4','steps=2*ceil(S2_rows/128)'):
                self.assertIn(value,result.stdout)
            self.assertNotIn('stage1_full_single',result.stdout);self.assertNotIn('updates23086',result.stdout)
            self.assertNotIn('model--step-23086.ckpt',result.stdout)
            source='/not present/released model.ckpt'
            result=subprocess.run([bash,str(script),'--checkpoint',source,'--check-args'],capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('checkpoint='+source+'\n',result.stdout)
            self.assertFalse((c.ROOT/('run_'+v['package']+'_3090.sh')).exists())

    def test_same_published_bf16_state_and_exact_fresh_routers_for_all_three(self):
        _,first=modules('l2_b4');path=self.folder/'released.ckpt';state=first.published_fixture(self.text,path)
        for key,v in VARIANTS.items():
            c,t=modules(key)
            wrapped,_,audit=t.build_fixture_bundle(self.text,path)
            for n,value in state.items():self.assertTrue(torch.equal(value.float(),wrapped.state_dict()[n]),n)
            core=wrapped.audio_lm.text_model.model.model
            self.assertEqual(len({id(r) for r in core.routers.values()}),v['routers'])
            for name,r in core.routers.items():
                self.assertEqual(int(r.weight.count_nonzero()),0)
                self.assertTrue(torch.equal(r.bias,torch.tensor(EXPECTED[key][name])))
            self.assertEqual(audit['initialization_kind'],'published_model_only_skip_project_stage1')
            self.assertEqual(audit['router_init_name'],v['bias']);self.assertTrue(audit['fresh_routers_initialized'])
            for field in ('stage1_checkpoint_loaded','optimizer_created','scheduler_loaded','rng_loaded','data_cursor_loaded'):
                self.assertFalse(audit[field])
            self.assertFalse(t.optimization.build_optimizer(wrapped,c.geometry(272824)).state)
            wrapped(t.batch([10,20,0]))
            self.assertEqual(core.last_layer_trace,c.TRACE);self.assertEqual(tuple(core.last_router_stats.shape),(v['routers'],v['slots']+2))

    def test_fresh_training_rejects_actual_project_checkpoint_before_constructor(self):
        for key,v in VARIANTS.items():
            c,t=modules(key);wrapped,_,_=t.tiny_bundle(self.text)
            old=importlib.import_module(v['base']+'.checkpoint');oldc=importlib.import_module(v['base']+'.contract')
            oldopt=importlib.import_module(v['base']+'.optimization')
            g=oldc.geometry(100,1,1,2);opt=oldopt.build_optimizer(wrapped,g)
            t.local_update(wrapped,[t.batch([10,20,0])],[True],opt);oldopt.set_lrs(opt,1,g)
            contract=dict(recipe=oldc.RECIPE,geometry=g)
            saved=old.payload(wrapped,opt,contract,1,[old.rng_state(torch.device('cpu'))],t.model.frozen_digest(wrapped))
            old.validate(saved,wrapped,opt,contract)
            path=self.folder/f'{key}-project.ckpt';torch.save(saved,path)
            init=importlib.import_module(v['package']+'.initialization')
            args=type('Args',(),{'checkpoint':path,'text_model_dir':str(self.text)})()
            with patch.object(init,'construct',side_effect=AssertionError('must reject before reading training source')):
                with self.assertRaisesRegex(ValueError,'SHA256'):t.model.build(args,torch.device('cpu'))
            self.assertFalse((c.PACKAGE/'stage1_source.py').exists())
            self.assertNotIn('from .stage1_source',(c.PACKAGE/'model.py').read_text(encoding='utf-8'))

    def test_full_resume_rejects_other_variants_five_slot_and_old_stage_identifiers(self):
        payloads={};models={};opts={};contracts={}
        for key,v in VARIANTS.items():
            c,t=modules(key);wrapped,_,_=t.tiny_bundle(self.text);g=c.geometry(100,1,1,2)
            opt=t.optimization.build_optimizer(wrapped,g);t.local_update(wrapped,[t.batch([10,20,0])],[True],opt);t.optimization.set_lrs(opt,1,g)
            contract=dict(recipe=c.RECIPE,geometry=g)
            value=t.checkpoint.payload(wrapped,opt,contract,1,[t.checkpoint.rng_state(torch.device('cpu'))],t.model.frozen_digest(wrapped))
            payloads[key]=value;models[key]=wrapped;opts[key]=opt;contracts[key]=contract
        for key,v in VARIANTS.items():
            c,t=modules(key);self.assertEqual(t.checkpoint.validate(payloads[key],models[key],opts[key],contracts[key]),1)
            for other in VARIANTS:
                if other==key:continue
                with self.assertRaises(ValueError):t.checkpoint.validate(payloads[other],models[key],opts[key],contracts[key])
                bad=copy.deepcopy(payloads[key]);bad['state_dict']=payloads[other]['state_dict']
                with self.assertRaises(ValueError):t.checkpoint.validate(bad,models[key],opts[key],contracts[key])
            for schema,stage in ((457,'MESH_STAGE2_FROM_RELEASED'),(458,'MESH_B4_STAGE1'),(461,'MESH_B6_STAGE2'),(463,'MESH_L3_B6_STAGE2')):
                bad=copy.deepcopy(payloads[key]);bad.update(schema_version=schema,stage=stage)
                with self.assertRaises(ValueError):t.checkpoint.validate(bad,models[key],opts[key],contracts[key])

    def test_sealed_s2_rows_and_labels_identical_across_runtime_modules(self):
        _,first=modules('l2_b4');f=first.fixture(self.folder,9);expected=None
        for key in VARIANTS:
            c,t=modules(key);index=t.data.build_index(f.output,self.text,self.folder/('index-'+key))
            records=t.data.Records(index)
            try:
                values=[records[i] for i in range(len(records))]
                if expected is None:expected=values
                else:self.assertEqual(values,expected)
                self.assertTrue(all(row['post'][-1]==0 for row in values))
                self.assertEqual(c.RECIPE['loss'],modules('l2_b4')[0].RECIPE['loss'])
            finally:records.close()

    def test_code_identity_binds_original_public_entry_and_private_runtime_paths(self):
        original=Path.read_bytes
        for key,v in VARIANTS.items():
            c,_=modules(key);seen=set()
            def read(path):seen.add(path.resolve());return original(path)
            with patch.object(Path,'read_bytes',read):c.code_identity()
            self.assertIn((c.ROOT/c.ENTRYPOINT).resolve(),seen)
            self.assertIn((c.PACKAGE/'model.py').resolve(),seen)
            self.assertIn((c.PACKAGE/'run.sh').resolve(),seen)
            shell=(c.ROOT/c.ENTRYPOINT).read_text(encoding='utf-8');run=(c.PACKAGE/'run.sh').read_text(encoding='utf-8')
            for item in ('-m '+v['package']+'.preflight',v['package']+'/run.sh','log/'+v['package'],c.ROUTE+'/index_cache'):
                self.assertIn(item,shell)
            self.assertIn('-m '+v['package']+'.train',run)
            prefix='samsone356m_mesh_direct_s2_'+key+'_'
            self.assertIn('/dev/shm/'+prefix+'$TOKEN',run)
            self.assertIn('"'+prefix+'"',(c.PACKAGE/'staging.py').read_text(encoding='utf-8'))
