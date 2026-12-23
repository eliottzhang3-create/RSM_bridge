"""Four-view two-phase tests, exact source inheritance and loop-specific LoRA."""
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
import test_samsone356m_acoustic_qnorm as base
from build_samsone356m_acoustic_loop2_lora4 import NAME,PACKAGE,PARENT,SOURCE,DELIVERY,WRAPPER
from test_samsone_spri_stage1 import LocalDDP,collective
ROOT=Path(__file__).resolve().parents[1]
for n in ('contract','model','recurrent','acoustic','frontend','lora','data','epoch_views','optimization','checkpoint','preflight','train','smoke','staging','initialization'):
    globals()[n]=importlib.import_module(NAME+'.'+n)
source_c=importlib.import_module(SOURCE+'.contract');source_d=importlib.import_module(SOURCE+'.data')
source_r=importlib.import_module(SOURCE+'.recurrent');source_m=importlib.import_module(SOURCE+'.model')
source_cp=importlib.import_module(SOURCE+'.checkpoint')

def tiny_bundle(text):
    native,instance,audit=base.native_bundle(text);recurrent.install(native.text_model.model);lora.install(native.text_model.model.model)
    wrapped=model.TrainingModel(native);wrapped.phaseA_base_sha256=model.base_digest(wrapped)
    return wrapped,instance,audit

def source_fixture(text,path,dataset_dir,native_model=None):
    native=native_model if native_model is not None else base.native_bundle(text)[0]
    source_r.install(native.text_model.model)
    wrapped=source_m.TrainingModel(native)
    with torch.no_grad():
        for n,p in wrapped.named_parameters():
            if p.requires_grad:p.add_(.003123)
    g=source_c.geometry(272824);spec=json.loads((PACKAGE/'source_contract_495.json').read_text(encoding='utf-8'))
    binding=dict(recipe=spec['recipe'],code=spec['code'],geometry=g,context_limit=8192,
        initialization=dict(sha256=spec['published_sha256'],bytes=123),dataset_seal=source_d.verify_dataset(dataset_dir)['seal_sha256'])
    opt=importlib.import_module(SOURCE+'.optimization').build_optimizer(wrapped,g)
    saved=source_cp.payload(wrapped,opt,binding,4264,[],source_m.frozen_digest(wrapped))
    saved['optimizer']={'explicit_ignored_fixture':True};saved['random_state_by_rank']=['explicit_ignored_fixture']
    torch.save(saved,path);return saved

def constructor(args,**kwargs):
    native,instance,audit=base.native_bundle(args.text_model_dir)
    audit.update(initialization.load_checkpoint(native,args.checkpoint))
    audit['checkpoint_sha256']=contract.identity(args.checkpoint)['sha256']
    return instance,audit

def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor):
        return model.build(SimpleNamespace(text_model_dir=str(text),checkpoint=path),torch.device('cpu'))

def update(w,b,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(w),[b],[True],opt,torch.device('cpu'),collective=collective,detailed=True)

def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-lora4-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=base.tokenizer_files(self.text)
    def fixture(self,rows=9):
        f=base.fixture(self.folder/'fixture',rows);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        path=self.folder/'source.ckpt';source=source_fixture(self.text,path,f.output)
        w,instance,audit=build_fixture_bundle(self.text,path);dataset=data.AudioDataset(records,instance)
        return f,index,records,path,source,w,dataset
    def make_data(self,rows=9):
        f,index,records,path,source,w,dataset=self.fixture(rows)
        return f,index,records,w,dataset
    def batch(self):
        f,index,records,path,source,w,dataset=self.fixture()
        return w,data.collate([dataset[0],dataset[1]],self.tokenizer)
    def test_exact_phase_schedules_all8528_updates_and_inventory(self):
        g=contract.geometry(272824);self.assertEqual((g['total_steps'],g['phase_steps'],g['warmup_steps']),(8528,4264,214))
        for role in contract.BASE_ROLES:
            self.assertTrue(all(contract.lr_at(i,g,role)==0 for i in range(4264)))
            peak=2e-5 if role.startswith('core') else 1e-5
            self.assertEqual(contract.lr_at(4264,g,role),1e-6);self.assertEqual(contract.lr_at(4477,g,role),peak)
            self.assertAlmostEqual(contract.lr_at(8527,g,role),peak*.1)
        for i in range(4264):self.assertEqual(contract.lr_at(i,g,'router'),5e-6)
        for role,peak in (('acoustic_decay',2e-4),('acoustic_no_decay',2e-4),('lora',1e-4)):
            self.assertEqual(contract.lr_at(0,g,role),1e-6);self.assertEqual(contract.lr_at(213,g,role),peak)
            self.assertAlmostEqual(contract.lr_at(4263,g,role),peak*.1)
        for role in contract.EXTRA_ROLES:
            self.assertEqual(contract.lr_at(4264,g,role),5e-6);self.assertEqual(contract.lr_at(4477,g,role),6e-5)
            self.assertAlmostEqual(contract.lr_at(8527,g,role),6e-6)
        self.assertEqual(contract.cursor(4264,g),(2,0));self.assertEqual(contract.cursor(8528,g),(4,0))
        self.assertEqual(len(contract.PEAKS),10)
    def test_zero_exit_source_inheritance_initial_logits_and_only_expected_additions(self):
        f,index,records,path,saved,w,dataset=self.fixture()
        state=w.state_dict()
        for n,v in saved['state_dict'].items():self.assertTrue(torch.equal(v,state[n]),n)
        additions=set(state)-set(saved['state_dict'])
        self.assertTrue(all('.acoustic.' in n or '.lora_' in n for n in additions))
        native,instance,_=base.native_bundle(self.text);source_r.install(native.text_model.model);ref=source_m.TrainingModel(native)
        ref.load_state_dict(saved['state_dict'],strict=True)
        b=data.collate([dataset[0]],self.tokenizer);oldb={k:v for k,v in b.items() if k not in ('audio_valid_samples','post_option_mask_batch')}
        with torch.no_grad():self.assertTrue(torch.equal(w(b),ref(oldb)))
        core=w.audio_lm.text_model.model.model
        self.assertEqual(int(core.acoustic.o.weight.count_nonzero()),0)
        for m in core.modules():
            if isinstance(m,lora.Loop2Linear):self.assertEqual(int(m.lora_B.count_nonzero()),0)
        self.assertFalse(optimization.build_optimizer(w,contract.geometry(272824)).state)
    def test_lora_independent_equation_second_loop_only_and_scope_cleanup(self):
        layer=torch.nn.Linear(7,5,bias=False);m=lora.Loop2Linear(layer)
        self.assertIs(m.weight,layer.weight);x=torch.randn(3,7,requires_grad=True)
        with torch.no_grad():m.lora_B.normal_()
        m.loop_index=0;y0=m(x);m.loop_index=1;y1=m(x);m.loop_index=None
        self.assertTrue(torch.equal(y0,torch.nn.functional.linear(x,layer.weight)))
        expected=torch.nn.functional.linear(x,layer.weight)+2*torch.nn.functional.linear(torch.nn.functional.linear(x,m.lora_A),m.lora_B)
        torch.testing.assert_close(y1,expected,rtol=0,atol=0)
        self.assertIsNone(torch.autograd.grad(y0.sum(),m.lora_A,allow_unused=True,retain_graph=True)[0])
        self.assertGreater(float(torch.autograd.grad(y1.sum(),m.lora_A)[0].abs().sum()),0.)
        with self.assertRaises(RuntimeError):m(x)
        w,_,_=tiny_bundle(self.text);core=w.audio_lm.text_model.model.model
        with self.assertRaisesRegex(RuntimeError,'sentinel'):
            lora.call(core.layers[13],1,lambda:(_ for _ in ()).throw(RuntimeError('sentinel')))
        self.assertTrue(all(m.loop_index is None for m in core.modules() if isinstance(m,lora.Loop2Linear)))
        with torch.device('meta'):
            from transformers import LlamaConfig,LlamaForCausalLM
            cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,vocab_size=3,num_attention_heads=15,num_key_value_heads=5)
            lm=LlamaForCausalLM(cfg)
        # Count exact production projection sizes without materializing the LM.
        count=sum(8*(layer.get_submodule(n).in_features+layer.get_submodule(n).out_features) for layer in lm.model.layers[13:28] for n in contract.LORA['targets'])
        self.assertEqual(count,2035200)
    def test_actual_core_first_output_unchanged_by_nonzero_lora_second_output_changes(self):
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model;core.audit_mode=True
        b=data.collate([dataset[0]],self.tokenizer)
        inputs=frontend.prepare_inputs(w.audio_lm,b)
        with torch.no_grad():original=w.audio_lm.text_model.model(**inputs).logits;first=core.last_audit['core0_output'].clone();second=core.last_audit['core1_output'].clone()
        calls=[];handles=[]
        for name,m in core.named_modules():
            if isinstance(m,lora.Loop2Linear):
                with torch.no_grad():m.lora_B.normal_(0,.01)
                handles.append(m.register_forward_pre_hook(lambda m,a,name=name:calls.append((name,m.loop_index))))
        try:
            with torch.no_grad():changed=w.audio_lm.text_model.model(**inputs).logits
        finally:
            for h in handles:h.remove()
        self.assertTrue(torch.equal(first,core.last_audit['core0_output']))
        self.assertFalse(torch.equal(second,core.last_audit['core1_output']));self.assertFalse(torch.equal(original,changed))
        self.assertEqual(len(calls),210);self.assertEqual([sum(i==k for _,i in calls) for k in (0,1)],[105,105])
        self.assertTrue(torch.equal(core.last_audit['write_1_query'],core.last_audit['core1_input']))
        self.assertTrue(torch.equal(core.last_audit['read_final_query'],core.last_audit['core1_input']))
        self.assertEqual(core.last_layer_trace,contract.TRACE)
    def test_four_views_first_two_exact_legacy_maximum_gold_coverage_duplicate_bodies_and_rng(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=base.fixture(self.folder/'fixture',9);row=next(iter(iter_rows(f.output/'train.json')))
        seal=source_d.verify_dataset(f.output)['seal_sha256'];oldviews=importlib.import_module(SOURCE+'.epoch_views')
        torch_rng=torch.get_rng_state().clone();patterns=set()
        for i in range(128):
            r=copy.deepcopy(row);r['sample_key']='test-'+str(i)
            views=epoch_views.all_views(r,seal);legacy,plan=oldviews.permute_record(r,seal)
            self.assertEqual(views[0][0],r);self.assertEqual(views[1],(legacy,plan))
            positions=[p['new_gold'] for _,p in views];patterns.add(positions[0]==positions[1])
            self.assertEqual(len(set(positions)),3 if positions[0]==positions[1] else 4)
            for derived,p in views:
                self.assertEqual(p['new_to_old'][derived['gold_option_index']],r['gold_option_index'])
                self.assertEqual(derived['answer'][derived['answer'].index(')')+1:],r['answer'][r['answer'].index(')')+1:])
        self.assertEqual(patterns,{True,False});self.assertTrue(torch.equal(torch_rng,torch.get_rng_state()))
        row['choices']=['same text']*4;row.update(gold_choice='same text',gold_option_index=2,gold_letter='c',answer='c) same text')
        row['input']=row['question']+' '+' '.join(f'{c}) same text' for c in 'abcd')
        for derived,p in epoch_views.all_views(row,seal):self.assertEqual(derived['answer'],'abcd'[p['new_gold']]+') same text')
    def test_index_first_two_tokens_plan_and_original_manifest_preserved_no_audio_scan(self):
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=base.fixture(self.folder/'fixture',9);before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        with patch.object(AudioAuditor,'stat',side_effect=AssertionError('no stat')),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no decode')):
            index=data.build_index(f.output,self.text,self.folder/'cache')
        old=source_d.Records(source_d.build_index(f.output,self.text,self.folder/'oldcache'));records=data.Records(index)
        self.addCleanup(old.close);self.addCleanup(records.close)
        for i in range(len(records)):
            for actual,expected in ((records[i],old[i]),(records[i]['epoch_views'][0],old[i]['epoch2'])):
                for k in ('pre','post','response','metadata_sha256'):self.assertEqual(actual[k],expected[k])
        self.assertEqual(len(records.seal['epoch_max_sequence_tokens']),4)
        for p,v in before.items():self.assertEqual(p.read_bytes(),v)
        self.assertEqual(data.build_index(f.output,self.text,self.folder/'cache'),index)
    def test_phaseA_base_frozen_phaseB_all_unfreeze_extra_moments_retained(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        b=data.collate([dataset[0],dataset[1]],self.tokenizer);before={n:p.detach().clone() for n,p in w.named_parameters()}
        for step in range(g['phase_steps']):update(w,b,opt);optimization.set_lrs(opt,step+1,g)
        for n,p in w.named_parameters():
            if not model.extra_name(n):self.assertTrue(torch.equal(before[n],p),n)
        self.assertEqual(w.phaseA_base_sha256,model.base_digest(w))
        for n,p in w.named_parameters():
            if model.trainable_name(n) and not model.extra_name(n):self.assertNotIn(p,opt.state)
        state_before={id(p):copy.deepcopy(s) for p,s in opt.state.items()};w.set_phase(2)
        for p,s in opt.state.items():equal(s,state_before[id(p)])
        update(w,b,opt)
        self.assertTrue(any(not torch.equal(before[n],p) for n,p in w.named_parameters() if model.trainable_name(n) and not model.extra_name(n)))
        for n,p in w.named_parameters():
            if model.trainable_name(n):self.assertEqual(float(opt.state[p]['step']),g['phase_steps']+1 if model.extra_name(n) else 1)
    def test_full_checkpoint_boundary_and_wrong_phase_moments_lora_lr_rejected(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        b=data.collate([dataset[0]],self.tokenizer);bind=dict(recipe=contract.RECIPE,geometry=g)
        for step in range(g['phase_steps']):update(w,b,opt);optimization.set_lrs(opt,step+1,g)
        payload=checkpoint.payload(w,opt,bind,g['phase_steps'],[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(w))
        self.assertEqual(checkpoint.validate(payload,w,opt,bind),g['phase_steps'])
        for mutate in (lambda v:v.update(phase_next_update=1),lambda v:v.update(schema_version=496),
                lambda v:v['scheduler']['next_lrs'].update(lora=1e-5),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.lora_A' in n)),
                lambda v:v['optimizer']['state'].pop(next(iter(v['optimizer']['state'])))):
            bad=copy.deepcopy(payload);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,w,opt,bind)
    def test_source_bad_contract_tensor_and_learned_router_rejected(self):
        f=base.fixture(self.folder/'fixture',9);path=self.folder/'source.ckpt';source=source_fixture(self.text,path,f.output)
        for mutate in (lambda v:v.update(schema_version=496),lambda v:v.update(total_step=4000),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.routers.' in n)),
                lambda v:v['state_dict'].update({'audio_lm.text_model.model.model.layers.0.self_attn.q_proj.weight':torch.zeros(1)})):
            bad=copy.deepcopy(source);mutate(bad);torch.save(bad,path)
            native,_,_=base.native_bundle(self.text)
            with self.assertRaises(ValueError):initialization.load_checkpoint(native,path)
    def launch(self,config,stop=None):
        path=self.folder/f'config{time.time_ns()}.json';path.write_text(json.dumps(config),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                cmd=[sys.executable,'-B',str(ROOT/'tests/samsone356m_acoustic_loop2_lora4_cpu_worker.py'),str(path),str(stop or 0)]
                processes.append(subprocess.Popen(cmd,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for p,(_,log) in zip(processes,streams):self.assertEqual(p.wait(timeout=300),0,log.read_text(encoding='utf-8',errors='replace')[-24000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()
    def test_real_two_gloo_four_epochs_phase_switch_and_mid_boundary_phaseB_resume(self):
        f,index,records,path,source,w,dataset=self.fixture(33);g=contract.geometry(33,2,4,4);g['checkpoint_steps']=list(range(1,9))
        seal=data.verify_index(index);bind=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        cfg=dict(contract=bind,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,test_source=str(path))
        self.launch(cfg);final=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-8.ckpt',weights_only=True)
        for stop in (1,4,5):
            split=dict(cfg,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            ckpt=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(ckpt),resume_step=stop,resume_identity=contract.identity(ckpt));self.launch(split)
            actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-8.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,s in final['optimizer']['state'].items():
                for n,v in s.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
        report=json.loads((Path(cfg['output_root'])/'formal/training_report.json').read_text())
        self.assertEqual(report['total_training_rows'],132);self.assertEqual(report['optimizer_steps'],8)
    def test_actual_cpu_preflight_source_seal_new_step_and_stage_configuration(self):
        f,index,records,path,source,w,dataset=self.fixture()
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'admit',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(cfg['resume_step'],0);self.assertIsNone(cfg['resume_checkpoint'])
        self.assertEqual(cfg['contract']['geometry']['epochs'],4)
        self.assertEqual(cfg['contract']['recipe']['phases']['B']['extras'],[5e-6,6e-5,6e-6])
        self.assertTrue(cfg['model_audit']['inherited_routers']);self.assertFalse(cfg['model_audit']['optimizer_loaded'])
    def test_probe_current_phase_model_optimizer_rng_epoch_exact_restore(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        for phase,step in ((1,0),(2,g['phase_steps'])):
            w.set_phase(phase);optimization.set_lrs(opt,step,g)
            before=smoke.cpu_copy(dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
            epoch=dataset.epoch
            with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
                result=smoke.node_smoke(LocalDDP(w),dataset,self.tokenizer,g,torch.device('cpu'),collective,opt,step)
            self.assertTrue(result['model_optimizer_rng_restored']);self.assertEqual(dataset.epoch,epoch)
            equal(before,dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
    def test_actual_bash_cpu_failure_zero_submit_and_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        result=subprocess.run([bash,str(WRAPPER),'--check-args'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for s in ('schema=500','loop2_only_LoRA2035200 r8 alpha16 seven_projections','epochs4','extras5e-6/6e-5/6e-6','stage_all_before_training',contract.DEFAULT_CHECKPOINT):self.assertIn(s,result.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True);conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt';env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),WRAPPER.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        tokens=capture.read_text().splitlines();self.assertEqual(tokens.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(tokens[tokens.index(key)+1],value)
    def test_gpu_wrapper_failure_cleans_private_owned_staging(self):
        import test_samsone356m_mesh_core_range as inherited
        with patch.object(inherited,'contract',contract,create=True),patch.object(inherited,'PACKAGE',NAME,create=True):
            inherited.Tests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)
    def test_bf16_config_real_vendor_loader_inherits_fp32_before_mesh_and_lora(self):
        import shutil
        from samsone.models.text.lm import HuggingFaceLM
        f=base.fixture(self.folder/'fixture',9);path=self.folder/'source.ckpt';source=source_fixture(self.text,path,f.output)
        native,_,_=base.native_bundle(self.text);cfg=copy.deepcopy(native.text_model.model.config);cfg.vocab_size=49152;cfg.torch_dtype=torch.bfloat16
        text=self.folder/'bf16-config';shutil.copytree(self.text,text);cfg.save_pretrained(text)
        native.text_model=HuggingFaceLM(str(text),prune_tokens_map_path=str(base.common.PACKAGE/'prune_map.json'),load_pretrained_weights=False)
        self.assertEqual(native.text_model.embedding_layer.weight.dtype,torch.bfloat16)
        with torch.no_grad():
            for p in native.parameters():p.fill_(float('nan'))
        audit=initialization.load_checkpoint(native,path)
        for n,v in source['state_dict'].items():self.assertTrue(torch.equal(v,native.state_dict()[n.removeprefix('audio_lm.')]),n)
        self.assertTrue(all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in native.parameters()))
        self.assertTrue(audit['inherited_routers']);self.assertEqual(lora.validate(native.text_model.model.model)['projections'],105)
    def test_real_full_construct_preflight_bf16_config_whisper_source_and_forward(self):
        import shutil
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.text import lm as native_lm
        from samsone.models import projectors
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        f=base.fixture(self.folder/'fixture',9);native,_,_=base.native_bundle(self.text)
        encoder=WhisperAudioEncoder.__new__(WhisperAudioEncoder);torch.nn.Module.__init__(encoder)
        encoder.encoder=WhisperModel(WhisperConfig.from_pretrained(base.common.WHISPER_CONFIG_DIR,local_files_only=True)).encoder
        native.audio_encoder=AudioEncoderWithPooling(encoder,FixedLengthAudioEmbeddingsPooler())
        config=copy.deepcopy(native.text_model.model.config);config.vocab_size=49152;config.torch_dtype=torch.bfloat16
        text=self.folder/'bf16-real';shutil.copytree(self.text,text);config.save_pretrained(text)
        path=self.folder/'source.ckpt';source=source_fixture(self.text,path,f.output,native_model=native)
        real_lm=native_lm.HuggingFaceLM;real_projector=projectors.NonLinearProjector;real_build=model.build;built=[]
        def make_lm(_path,*a,**kw):
            value=real_lm(str(text),*a,**kw);self.assertEqual(value.model.model.embed_tokens.weight.dtype,torch.bfloat16);return value
        def build(*a,**kw):
            result=real_build(*a,**kw);built.append(result);return result
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'real-admit',index_cache_root=self.folder/'cache',config_output=self.folder/'real-admission.json',resume_checkpoint=None,
            stage_workers=2,loader_workers=2,job_memory_gib=256)
        with patch.object(native_lm,'HuggingFaceLM',side_effect=make_lm),patch.object(projectors,'NonLinearProjector',side_effect=lambda inp,out,**kw:real_projector(inp,16,**kw)),patch.object(model,'build',side_effect=build):
            admission=preflight.prepare(args)
        w,instance,audit=built[0]
        for n,v in source['state_dict'].items():self.assertTrue(torch.equal(v,w.state_dict()[n]),n)
        self.assertEqual(admission['resume_step'],0);self.assertTrue(audit['inherited_routers'])
        records=data.Records(admission['index_dir']);self.addCleanup(records.close);dataset=data.AudioDataset(records,instance)
        with torch.no_grad():loss=w(data.collate([dataset[0]],self.tokenizer))
        self.assertTrue(bool(torch.isfinite(loss)));self.assertEqual(w.audio_lm.text_model.model.model.last_layer_trace,contract.TRACE)
    def test_independent_full_mesh_lora_equations_all_gradients_eager_sdpa(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        for implementation in ('eager','sdpa'):
            w,_,_=tiny_bundle(self.text);w.set_phase(2);core=w.audio_lm.text_model.model.model
            core.config._attn_implementation=implementation
            with torch.no_grad():
                core.acoustic.o.weight.normal_(0,.02)
                for m in core.modules():
                    if isinstance(m,lora.Loop2Linear):m.lora_B.normal_(0,.02)
                for r in core.routers.values():r.weight.normal_(0,.02)
            x=torch.randn(2,7,16,requires_grad=True);audio=torch.randn(2,150,384,requires_grad=True)
            mask=torch.tensor([[1]*7,[1]*5+[0]*2]);amask=torch.arange(150)[None,:]<torch.tensor([7,13])[:,None]
            options=torch.tensor([[0,1,1,0,1,0,0],[0,1,0,1,0,0,0]],dtype=torch.bool)
            actual=core(inputs_embeds=x,attention_mask=mask,acoustic_features=audio,acoustic_mask=amask,option_mask=options).last_hidden_state
            pos=torch.arange(7);pid=pos[None];valid=mask[:,:,None]
            causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,cache_position=pos,past_key_values=None,position_ids=pid)
            rope=core.rotary_emb(x,pid)
            def blocks(h,indices,loop=None):
                for i in indices:
                    def call(h=h,i=i):return core.layers[i](h,attention_mask=causal,position_ids=pid,past_key_value=None,cache_position=pos,position_embeddings=rope)*valid
                    h=lora.call(core.layers[i],loop,call) if loop is not None else call()
                return h
            def route(name,q):return torch.softmax(torch.nn.functional.linear(q,core.routers[name].weight,core.routers[name].bias),-1)
            slots=[x*valid]+[torch.zeros_like(x) for _ in range(4)]
            def write(v,weights):return [s+v*weights[:,:,i:i+1] for i,s in enumerate(slots)]
            def read(weights):return sum(s*weights[:,:,i:i+1] for i,s in enumerate(slots))*valid
            pre=blocks(x*valid,range(13));slots=write(pre,route('write_pre',pre));entry=read(route('read_pre',pre))
            first=blocks(entry,range(13,28),0);slots=write(first,route('write_0',entry));x2=read(route('read_0',entry))
            delta=base.retrieval_reference(core.acoustic,first,audio,amask,options)
            second=blocks(x2+delta,range(13,28),1);slots=write(second,route('write_1',x2));coda=read(route('read_final',x2))
            expected=core.norm(blocks(coda,range(28,32)))*valid
            torch.testing.assert_close(actual,expected,rtol=3e-5,atol=1e-6)
            params=[x,audio,*[p for p in core.parameters() if p.requires_grad]]
            ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True);ge=torch.autograd.grad(expected.square().mean(),params)
            for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=7e-4,atol=3e-6)


def inherited_audio_test(name):
    def run(self):
        with patch.object(base,'model',model),patch.object(base,'frontend',frontend),patch.object(base,'acoustic',acoustic):
            getattr(base.Tests,name)(self)
    return run
for _name in ('test_pooling_true_lengths_partial_bins_and_ordered_multi_audio',
        'test_query_rmsnorm_attention_independent_equations_full_gradients_and_mask',
        'test_single_valid_acoustic_position_correctly_has_zero_q_k_gradients',
        'test_multi_audio_frontend_order_segment_masks_prefix_and_sample_isolation',
        'test_real_whisper_tiny_architecture_single_encode_unchanged50_masked150'):
    setattr(Tests,_name,inherited_audio_test(_name))
