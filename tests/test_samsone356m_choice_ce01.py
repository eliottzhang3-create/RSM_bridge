"""Independent objective/gradient, native inputs and full DDP recovery for two isolated models."""
import copy
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from samsone_stage1 import common
common.offline();common.vendor()
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_choice_ce01_fixture import PACKAGES,batch,tiny_bundle,independent,published_fixture,build_fixture,tokenizer_files

ROOT=Path(__file__).resolve().parents[1]
PARENTS={'baseline':'samsone356m_nonloop_stage2_from_released','mesh':'samsone356m_mesh_l14_28x2_stage2_from_released'}


class Common:
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.package=PACKAGES[self.variant]
        for n in ('contract','model','data','optimization','checkpoint','preflight','train','staging','smoke','loss'):
            setattr(self,n,importlib.import_module(self.package+'.'+n))
        self.original_objective=self.loss.objective
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-choice01-'+self.variant+'-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def bundle(self):return tiny_bundle(self.text,self.variant)

    def local_update(self,m,batches,flags,opt):
        with patch.object(self.optimization.dist,'get_world_size',return_value=1),patch.object(self.optimization.dist,'all_reduce',lambda x,**kw:None):
            return self.optimization.optimizer_update(LocalDDP(m),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

    def test_independent_objective_and_full_gradients_single_model_forward(self):
        actual,_,_=self.bundle();reference=copy.deepcopy(actual);b=batch([10,20,30,40,0],2)
        calls=[];handle=actual.audio_lm.text_model.model.register_forward_hook(lambda *_:calls.append(1))
        try:a=actual(b)
        finally:handle.remove()
        expected,terms=independent(reference,b)
        self.assertEqual(calls,[1]);torch.testing.assert_close(a,expected,rtol=2e-6,atol=2e-6)
        a.backward();expected.backward()
        for n,p in actual.named_parameters():
            q=dict(reference.named_parameters())[n]
            if p.requires_grad:torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=2e-7,msg=n)
            else:self.assertIsNone(p.grad)
        metrics=dict(zip(self.contract.LOSS_METRIC_NAMES,actual.last_loss_metrics.tolist()))
        self.assertAlmostEqual(metrics['loss_gen'],float(terms['gen'].detach()),places=5)
        self.assertAlmostEqual(metrics['loss_choice'],float(terms['choice'].detach()),places=5)
        self.assertAlmostEqual(metrics['loss_total'],metrics['loss_gen']+.1*metrics['loss_choice'],places=5)
        audit=self.model.gradient_audit(actual,detailed=True);self.assertTrue(all(x>0 for x in audit['roles'].values()))

    def test_zero_choice_weight_restores_parent_generation_value_and_gradients(self):
        m,_,_=self.bundle();parent=copy.deepcopy(m);b=batch([10,20,30,0],1)
        with patch.object(self.loss,'objective',side_effect=lambda out,mask,ba:self._objective_zero(out,mask,ba)):
            a=m(b)
        native={k:v for k,v in b.items() if k!='choice'};out,_=parent.audio_lm(**native,max_tokens=None)
        self.assertTrue(torch.equal(a,out.loss));a.backward();out.loss.backward()
        for n,p in m.named_parameters():
            if p.requires_grad:torch.testing.assert_close(p.grad,dict(parent.named_parameters())[n].grad,rtol=0,atol=0,msg=n)

    def _objective_zero(self,out,mask,b):return self.original_objective(out,mask,b,weight=0.)

    def test_choice_gradient_only_at_prev_logit_and_candidates_and_identity(self):
        # Wrong-position logits are deliberately different. Noncandidate
        # gradients for the restricted term must be exactly zero.
        b=batch([10,20,30,0],3);z=torch.randn(1,56,80,requires_grad=True);mask=torch.ones(1,56,dtype=torch.long)
        output=SimpleNamespace(logits=z,loss=z.sum()*0)
        total,metrics,_=self.loss.objective(output,mask,b)
        expected=torch.logsumexp(z[0,52,[55,56,57,58]],0)-z[0,52,58]
        torch.testing.assert_close(total,.1*expected)
        total.backward();gradient=z.grad
        keep=torch.zeros_like(gradient,dtype=torch.bool);keep[0,52,[55,56,57,58]]=True
        self.assertEqual(int(gradient[~keep].count_nonzero()),0)
        self.assertGreater(int(gradient[keep].count_nonzero()),0)
        values=dict(zip(self.contract.LOSS_METRIC_NAMES,metrics.tolist()))
        self.assertAlmostEqual(values['letter_ce'],values['loss_choice']+values['neg_log_p_choices'],places=5)
        self.assertLess(values['letter_identity_abs_error'],2e-6)
        self.assertGreaterEqual(values['p_choices'],0);self.assertLessEqual(values['p_choices'],1)

    def test_bad_gold_first_target_candidates_and_masks_are_rejected(self):
        m,_,_=self.bundle();good=batch([10,20,30,0],0)
        mutations=[lambda b:b['choice']['gold_index'].fill_(1),lambda b:b['choice']['first_target_post'].fill_(2),
            lambda b:b['choice']['token_ids'].__setitem__((0,1),55),lambda b:b['choice']['gold_index'].fill_(4),
            lambda b:b['response_mask_batch'].__setitem__((0,2),0),lambda b:b.pop('choice')]
        for mutate in mutations:
            bad=copy.deepcopy(good);mutate(bad)
            with self.assertRaises(ValueError):m(bad)
        self.assertIsNone(m.last_loss_metrics)

    def test_actual_s2_token_ids_explicit_gold_duplicates_and_native_sequence_preserved(self):
        f=training_fixture(self.folder/'dataset',9)
        from mizar_s3_data_prepare.io_utils import iter_rows
        row=next(iter_rows(f.output/'train.json'))
        original=importlib.import_module(PARENTS[self.variant]+'.data')
        ds=self.data.text_dataset(self.tokenizer);ods=original.text_dataset(self.tokenizer)
        for gold in range(4):
            r=copy.deepcopy(row);r['choices']=['same text']*4;r['gold_option_index']=gold
            r['gold_letter']='abcd'[gold];r['gold_choice']='same text';r['answer']=r['gold_letter']+') same text'
            r['input']=r['question']+' '+' '.join(f'{letter}) same text' for letter in 'abcd')
            got=self.data.encode_record(r,ds);prior=original.encode_record(r,ods)
            self.assertEqual({k:v for k,v in got.items() if k!='choice'},prior)
            self.assertEqual(got['choice']['token_ids'],[55,56,57,58]);self.assertEqual(got['choice']['gold_index'],gold)
            self.assertEqual(got['post'][got['choice']['first_target_post']],55+gold)
        self.assertNotEqual(self.tokenizer.encode('a')[0],self.tokenizer.encode(' a')[0])
        index=self.data.build_index(f.output,self.text,self.folder/'cache');seal=self.data.verify_index(index)
        self.assertEqual(seal['rows'],9);self.assertEqual(seal['choice_protocol'],self.contract.CHOICE_PROTOCOL)
        records=self.data.Records(index);self.addCleanup(records.close)
        wrapped,instance,_=self.bundle();item=self.data.AudioDataset(records,instance)[0]
        b=self.data.collate([item],self.tokenizer)
        probe=self.model.source_probe(wrapped,b)
        self.assertEqual(probe['layer_trace'],list(self.contract.TRACE))

    def test_unequal_micro_token_mean_and_sample_choice_mean_adam_reference(self):
        m,_,_=self.bundle();ref=copy.deepcopy(m);g=self.contract.geometry(100,1,1,2)
        opt=self.optimization.build_optimizer(m,g);ropt=self.optimization.build_optimizer(ref,g)
        items=[batch([10,20,0],0),batch([10,20,30,40,50,60,0],3)]
        terms=[independent(ref,b) for b in items];expected=sum(v[0] for v in terms)/2
        expected.backward();torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.requires_grad],1.);ropt.step()
        result=self.local_update(m,items,[True,True],opt);audit=result[1]
        self.assertAlmostEqual(result[0],float(expected.detach()),places=5)
        for n,p in m.named_parameters():torch.testing.assert_close(p,dict(ref.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        self.assertEqual(audit['loss_counts'],dict(samples=2,target_tokens=8))
        self.assertAlmostEqual(audit['loss_metrics']['loss_choice'],sum(float(v[1]['choice'].detach()) for v in terms)/2,places=5)
        self.assertAlmostEqual(audit['loss_metrics']['loss_total'],result[0],places=5)

    def test_published_bf16_strict_values_and_fresh_optimizer_architecture(self):
        path=self.folder/'released.ckpt';state=published_fixture(self.text,path)
        m,_,audit=build_fixture(self.text,path,self.variant)
        for n,v in state.items():self.assertTrue(torch.equal(v.float(),m.state_dict()[n]),n)
        opt=self.optimization.build_optimizer(m,self.contract.geometry(272824));self.assertFalse(opt.state)
        self.assertEqual(len(opt.param_groups),4 if self.variant=='baseline' else 5)
        self.assertFalse(audit['stage1_checkpoint_loaded']);self.assertFalse(audit['rng_loaded'])
        core=m.audio_lm.text_model.model.model
        if self.variant=='baseline':self.assertFalse(hasattr(core,'routers'))
        else:
            self.assertEqual(len(core.routers),6)
            for n,r in core.routers.items():
                self.assertEqual(int(r.weight.count_nonzero()),0)
                self.assertTrue(torch.equal(r.bias,torch.tensor(self.contract.ROUTER_INIT_BIAS[n])))
        init=importlib.import_module(self.package+'.initialization')
        with patch.object(init,'construct',side_effect=AssertionError('SHA must reject first')):
            with self.assertRaisesRegex(ValueError,'SHA256'):self.model.build(SimpleNamespace(checkpoint=path),torch.device('cpu'))

    def test_all_s2_lr_positions_geometry_and_original_shared_assets(self):
        old=importlib.import_module(PARENTS[self.variant]+'.contract');g=self.contract.geometry(272824)
        self.assertEqual(g,old.geometry(272824));self.assertEqual(self.contract.PEAKS,old.PEAKS)
        self.assertEqual((g['total_steps'],g['warmup_steps'],g['last_update_rows']),(4264,214,56))
        for i in range(g['total_steps']+1):self.assertEqual(self.contract.lrs_at(i,g),old.lrs_at(i,g))
        for filename in ('initialization.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((self.contract.PACKAGE/filename).read_bytes(),(old.PACKAGE/filename).read_bytes())
        if self.variant=='mesh':self.assertEqual((self.contract.PACKAGE/'recurrent.py').read_bytes(),(old.PACKAGE/'recurrent.py').read_bytes())
        self.assertEqual(self.contract.RECIPE['choice_weight'],.1)

    def test_checkpoint_rejects_parent_loss_weight_and_bad_moments(self):
        m,_,_=self.bundle();g=self.contract.geometry(100,1,1,2);opt=self.optimization.build_optimizer(m,g)
        self.local_update(m,[batch([10,20,0])],[True],opt);self.optimization.set_lrs(opt,1,g)
        c=dict(recipe=self.contract.RECIPE,geometry=g)
        saved=self.checkpoint.payload(m,opt,c,1,[self.checkpoint.rng_state(torch.device('cpu'))],self.model.frozen_digest(m))
        self.assertEqual(self.checkpoint.validate(saved,m,opt,c),1)
        for mutate in (lambda v:v.update(schema_version=467 if self.variant=='baseline' else 457),
            lambda v:v['contract']['recipe'].update(choice_weight=0.),
            lambda v:v['optimizer']['state'].pop(next(iter(v['optimizer']['state'])))):
            bad=copy.deepcopy(saved);mutate(bad);bad['contract_sha256']=self.contract.digest(bad['contract'])
            with self.assertRaises(ValueError):self.checkpoint.validate(bad,m,opt,c)

    def test_longest_probe_restores_model_rng_and_empty_moments(self):
        f=training_fixture(self.folder/'dataset',9);index=self.data.build_index(f.output,self.text,self.folder/'cache')
        records=self.data.Records(index);self.addCleanup(records.close)
        m,instance,_=self.bundle();dataset=self.data.AudioDataset(records,instance);g=self.contract.geometry(100,1,1,4)
        before={n:v.clone() for n,v in m.state_dict().items()};rng=torch.get_rng_state().clone()
        with patch.object(self.optimization.dist,'get_world_size',return_value=1),patch.object(self.optimization.dist,'all_reduce',lambda x,**kw:None):
            result=self.smoke.node_smoke(LocalDDP(m),dataset,self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(result['state_rng_restored']);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for n,v in m.state_dict().items():self.assertTrue(torch.equal(v,before[n]),n)
        self.assertFalse(self.optimization.build_optimizer(m,g).state)
        self.assertIn('loss_choice',result['phases']['first']['loss_metrics'])

    def launch(self,config,stop=None,mode=None):
        path=self.folder/'worker.json';path.write_text(json.dumps(dict(config,variant=self.variant)))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
             'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_choice_ce01_cpu_worker.py'),str(path)]
                if mode:command.append(mode)
                elif stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-14000:])
        finally:
            for process in processes:
                if process.poll() is None:process.kill()
                process.wait()
            for stream,_ in streams:stream.close()

    def test_real_two_rank_independent_gen_choice_micro_means_and_empty_rank(self):
        path=self.folder/'reference.json';self.launch(dict(text_model_dir=str(self.text),reference_output=str(path)),mode='reference')
        self.assertEqual(json.loads(path.read_text())['status'],'PASS')

    def test_two_epoch_actual_micro4_ga4_tail_mid_epoch_boundary_resume(self):
        f=training_fixture(self.folder/'dataset',33);index=self.data.build_index(f.output,self.text,self.folder/'cache')
        seal=self.data.verify_index(index);source=self.folder/'published.ckpt';published_fixture(self.text,source)
        g=self.contract.geometry(33,2,4,4)
        c=dict(recipe=self.contract.RECIPE,code=self.contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),
            resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,test_published_checkpoint=str(source))
        self.launch(config);final=torch.load(Path(config['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2):
            split=dict(config,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            saved=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(saved),resume_step=stop,resume_identity=self.contract.identity(saved));self.launch(split)
            run=Path(split['output_root'])/'formal';actual=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,values in final['optimizer']['state'].items():
                for n,v in values.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
            report=json.loads((run/'training_report.json').read_text());self.assertEqual(report['total_training_rows'],66)
            logs=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(logs),4);self.assertEqual([r['loss_samples'] for r in logs],[32,1,32,1])
            for row in logs:
                self.assertAlmostEqual(row['loss'],row['loss_gen']+.1*row['loss_choice'],places=5)
                self.assertLess(row['letter_identity_abs_error'],1e-5)

    def test_launcher_cpu_failure_zero_submit_and_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((self.contract.ROOT/('run_'+self.package+'_3090.sh')).read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for x in ('loss=gen+0.1choice','micro4 GA4','s2_samsone_paths_filtered_v2','projector3e-5 LM5e-5','samsone_356m_model_bf16.ckpt'):
            self.assertIn(x,result.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True);conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        capture=self.folder/'vc.txt';env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr);args=capture.read_text().splitlines()
        self.assertEqual(args.count('submit'),1)
        for k,v in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(args[args.index(k)+1],v)


class BaselineTests(Common,unittest.TestCase):
    variant='baseline'


class MeshTests(Common,unittest.TestCase):
    variant='mesh'


