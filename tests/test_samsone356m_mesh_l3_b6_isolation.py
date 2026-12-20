"""L3/B6 execution, exact recipe and strict L2/L3 checkpoint separation."""
import copy
import importlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE='samsone356m_mesh_l14_28x3_6slot'
EXPECTED={
    'write_pre':[0.,5.,0.,0.,0.,0.],
    'read_pre':[0.,4.8,-2.5,-2.5,-2.5,-2.5],
    'write_0':[0.,0.,5.,0.,0.,0.],
    'read_0':[0.,4.8,1.85,-2.,-2.,-2.],
    'write_1':[0.,0.,0.,5.,0.,0.],
    'read_1':[0.,4.8,1.2,1.85,-2.,-2.],
    'write_2':[0.,0.,0.,0.,5.,0.],
    'read_final':[-.5,-.5,4.,1.4,1.1,-.5],
}


def modules(stage):
    c=importlib.import_module(BASE+('_stage2' if stage==2 else '')+'.contract')
    t=importlib.import_module(f'test_samsone356m_mesh_l3_b6_stage{stage}')
    return c,t


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        from test_samsone356m_s2_full_finetune import tokenizer_files
        self.tmp=tempfile.TemporaryDirectory(prefix='mesh-l3-b6-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';tokenizer_files(self.text)

    def test_exact_user_bias_trace_and_all_training_curves_match_parent(self):
        trace=tuple(range(13))+tuple(range(13,28))*3+tuple(range(28,32))
        for stage in (1,2):
            c,_=modules(stage)
            old=importlib.import_module('samsone356m_mesh_l14_28x2_6slot'+('_stage2' if stage==2 else '')+'.contract')
            self.assertEqual(c.TRACE,trace);self.assertEqual(len(trace),62);self.assertEqual(len(set(trace)),32)
            self.assertEqual(c.LOOPS,3);self.assertEqual(c.LOGICAL_LAYERS,62)
            self.assertEqual(c.ROUTER_COUNT,8);self.assertEqual(c.MEMORY_SLOTS,6)
            self.assertEqual(c.ADDED_ROUTER_PARAMETERS,46128);self.assertEqual(c.SCHEMA,461+stage)
            self.assertEqual(c.STAGE,f'MESH_L3_B6_STAGE{stage}')
            self.assertEqual(c.ROUTER_INIT_BIAS,EXPECTED);self.assertIs(c.ROUTER_INIT_BIAS,c.ROUTER_INIT_BIAS_L3_B6)
            exceptions={'route','logical_layers','layer_trace','loops','router_count','added_parameters','router_bias_init','initialization','trainable'}
            self.assertEqual(set(c.RECIPE),set(old.RECIPE))
            for key in c.RECIPE:
                if key not in exceptions:self.assertEqual(c.RECIPE[key],old.RECIPE[key],key)
            self.assertEqual(c.RECIPE['core_indices'],list(range(13,28)))
            self.assertEqual(c.PEAKS,old.PEAKS);self.assertEqual(c.DECAYS,old.DECAYS)
            g=c.geometry(1477384 if stage==1 else 272824);self.assertEqual(g,old.geometry(g['rows']))
            for step in range(g['total_steps']+1):self.assertEqual(c.lrs_at(step,g),old.lrs_at(step,g))
            for filename in ('initialization.py','data.py','native_text.py','native_preprocessing.py','smoke.py','optimization.py','train.py'):
                self.assertEqual((c.PACKAGE/filename).read_text(encoding='utf-8'),
                    (old.PACKAGE/filename).read_text(encoding='utf-8').replace(old.PACKAGE.name,c.PACKAGE.name),filename)
        a,_=modules(1);b,_=modules(2)
        self.assertEqual((a.PACKAGE/'recurrent.py').read_bytes(),(b.PACKAGE/'recurrent.py').read_bytes())

    def test_eight_route_order_queries_zero_initial_memory_and_free_slot_writable(self):
        c,t=modules(1);wrapped,_,_=t.tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
        core.audit_mode=True
        x=torch.randn(2,7,16);mask=torch.tensor([[1]*7,[1]*5+[0]*2]);valid=mask[:,:,None]
        output=core(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        audit=core.last_audit
        self.assertEqual(tuple(audit['initial_memory'].shape),(2,6,7,16))
        self.assertTrue(torch.equal(audit['initial_memory'][:,0],x*valid))
        self.assertEqual(int(audit['initial_memory'][:,1:].count_nonzero()),0)
        for loop,read in enumerate(('read_0','read_1','read_final')):
            entry=audit[f'core{loop}_input']
            for route in (f'write_{loop}',read):self.assertTrue(torch.equal(audit[route+'_query'],entry))
            self.assertEqual(int(audit[f'write_{loop}_weights'][0,0].argmax()),loop+2)
        self.assertEqual(int(audit['write_pre_weights'][0,0].argmax()),1)
        slots=[audit['initial_memory'][:,i] for i in range(6)]
        for write,value,memory_name in [('write_pre',audit['prelude_output'],'memory_pre')]+[
                (f'write_{i}',audit[f'core{i}_output'],f'memory_{i}') for i in range(3)]:
            w=audit[write+'_weights'];slots=[s+value*w[:,:,i:i+1] for i,s in enumerate(slots)]
            torch.testing.assert_close(torch.stack(slots,1),audit[memory_name])
        self.assertGreater(int(audit['memory_pre'][:,5].count_nonzero()),0)
        final=sum(slots[i]*audit['read_final_weights'][:,:,i:i+1] for i in range(6))*valid
        torch.testing.assert_close(final,audit['coda_input'])
        self.assertEqual(tuple(core.last_router_stats.shape),(8,8))
        self.assertEqual(list(core.routers),list(EXPECTED))
        for (name,bias),row in zip(EXPECTED.items(),core.last_router_stats):
            p=torch.softmax(torch.tensor(bias),-1).double()
            torch.testing.assert_close(row[:6],p*12,rtol=1e-6,atol=1e-7)
            self.assertEqual(float(row[-1]),12.)
            self.assertAlmostEqual(float(row[-2]/12),float(-(p*p.log()).sum()),places=6)
        again=core(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        self.assertTrue(torch.equal(output,again));self.assertEqual(core.last_layer_trace,c.TRACE)
        self.assertEqual(core.last_final_norm_calls,1)
        core.record_real=False;core(inputs_embeds=x,attention_mask=mask,use_cache=False)
        self.assertEqual(int(core.last_router_stats.count_nonzero()),0)

    def test_stage2_requires_explicit_source_and_preview_without_assets(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        c,t=modules(2);self.assertIsNone(c.DEFAULT_CHECKPOINT)
        self.assertTrue(next(a for a in t.preflight.options()._actions if a.dest=='checkpoint').required)
        with self.assertRaisesRegex(ValueError,'--checkpoint'):t.preflight.prepare(type('Args',(),{'checkpoint':None})())
        script=c.ROOT/('run_'+c.PACKAGE.name+'_3090.sh')
        env={**os.environ,'RSMOL_CONDA_BASE':'/must-not-be-accessed'}
        for args in ([],['--check-args'],['--preflight-only'],['--checkpoint','']):
            result=subprocess.run([bash,str(script),*args],capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,2,result.stderr);self.assertIn('required: --checkpoint <L3 B6',result.stderr)
            self.assertNotIn('conda.sh',result.stderr)
        source='/not present/L3 B6 stage1/formal/checkpoints/model--step-23086.ckpt'
        result=subprocess.run([bash,str(script),'--checkpoint',source,'--check-args'],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,0,result.stderr);self.assertIn('checkpoint='+source+'\n',result.stdout)
        self.assertIn('L14-28x3 physical32 logical62 slots6 routers8 params46128',result.stdout)

    def test_stage2_rejects_valid_two_loop_source_and_forged_inventory_atomically(self):
        c,t=modules(2);loader=importlib.import_module(c.PACKAGE.name+'.stage1_source')
        from test_samsone356m_mesh_b6_stage2 import source_fixture as two_loop_source
        old=self.folder/'l2-final.ckpt';_,_,old_saved=two_loop_source(self.text,old)
        path=self.folder/'l3-final.ckpt';_,_,saved=t.source_fixture(self.text,path)
        destination,_,_=t.tiny_bundle(self.text);before={n:v.clone() for n,v in destination.state_dict().items()}
        with self.assertRaises(ValueError):loader.restore_stage1(destination,old)
        mutations=[lambda v:v.update(schema_version=460),lambda v:v.update(stage='MESH_B6_STAGE1'),
            lambda v:v['contract']['recipe'].update(loops=2),lambda v:v['contract']['recipe'].update(router_count=6),
            lambda v:v['contract']['recipe']['router_bias_init']['read_1'].__setitem__(0,999.),
            lambda v:v.update(state_dict=old_saved['state_dict']),
            lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.routers.write_2.weight' in n))]
        for change in mutations:
            bad=copy.deepcopy(saved);change(bad);bad['contract_sha256']=c.digest(bad['contract'])
            torch.save(bad,path)
            with self.assertRaises(ValueError):loader.restore_stage1(destination,path)
            for n,v in destination.state_dict().items():self.assertTrue(torch.equal(v,before[n]),n)

    def test_complete_resume_rejects_other_stage_and_two_loop_route(self):
        values={};bundles={};contracts={}
        for stage in (1,2):
            c,t=modules(stage);wrapped,_,_=t.tiny_bundle(self.text)
            g=c.geometry(100,1,1,2);opt=t.optimization.build_optimizer(wrapped,g)
            t.local_update(wrapped,[t.batch([10,20,0])],[True],opt);t.optimization.set_lrs(opt,1,g)
            contract=dict(recipe=c.RECIPE,geometry=g)
            value=t.checkpoint.payload(wrapped,opt,contract,1,[t.checkpoint.rng_state(torch.device('cpu'))],t.model.frozen_digest(wrapped))
            self.assertEqual(t.checkpoint.validate(value,wrapped,opt,contract),1)
            values[stage]=value;bundles[stage]=(wrapped,opt);contracts[stage]=contract
            for mutate in (lambda v:v.update(schema_version=459+stage),lambda v:v.update(route=c.ROUTE.replace('x3_','x2_')),
                           lambda v:v.update(stage=f'MESH_B6_STAGE{stage}')):
                bad=copy.deepcopy(value);mutate(bad)
                with self.assertRaises(ValueError):t.checkpoint.validate(bad,wrapped,opt,contract)
        for stage in (1,2):
            _,t=modules(stage)
            with self.assertRaises(ValueError):t.checkpoint.validate(values[3-stage],*bundles[stage],contracts[stage])

    def test_stage_identity_paths_and_cpu_gpu_module_names_are_isolated(self):
        for stage in (1,2):
            c,_=modules(stage)
            shell=(c.ROOT/('run_'+c.PACKAGE.name+'_3090.sh')).read_text(encoding='utf-8')
            run=(c.PACKAGE/'run.sh').read_text(encoding='utf-8')
            self.assertEqual(c.ROUTE,c.PACKAGE.name+'_fp32_2epochs_gbs128_v1')
            for text in ('log/'+c.PACKAGE.name,c.ROUTE+'/index_cache',c.ROUTE+'/formal_',
                         '-m '+c.PACKAGE.name+'.preflight',c.PACKAGE.name+'/run.sh'):self.assertIn(text,shell)
            self.assertIn('-m '+c.PACKAGE.name+'.train',run)
            prefix=f'samsone356m_mesh_l3_b6_s{stage}_'
            self.assertIn('/dev/shm/'+prefix+'$TOKEN',run)
            self.assertIn('"'+prefix+'"',(c.PACKAGE/'staging.py').read_text(encoding='utf-8'))
            if stage==2:
                self.assertIn('from '+BASE+'.contract import',(c.PACKAGE/'stage1_source.py').read_text(encoding='utf-8'))
                self.assertIn(BASE+'/contract.py',(c.PACKAGE/'contract.py').read_text(encoding='utf-8'))
