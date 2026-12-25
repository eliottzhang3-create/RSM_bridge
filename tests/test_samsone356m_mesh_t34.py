"""Tiny native32/WAV/tokenizer/Gloo checks; explicit Whisper/features fixtures."""
import copy
import importlib
import json
import math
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
from torch import nn
from transformers.models.whisper.modeling_whisper import WhisperEncoder
import test_samsone356m_acoustic_qnorm as base
from test_samsone_spri_stage1 import LocalDDP,collective
from revise_samsone356m_mesh_t34_v2a import ROOT,CODE,NAMES,DELIVERY,SOURCE,V2A
BASELINE='samsone356m_mesh_l14_28x2_epoch2_permute'
source_c=importlib.import_module(SOURCE+'.contract')
source_r=importlib.import_module(SOURCE+'.recurrent')
source_m=importlib.import_module(SOURCE+'.model')


def configure(t):
    global NAME,PACKAGE,WRAPPER,EXPERIMENT
    EXPERIMENT=t;NAME=NAMES[t];PACKAGE=CODE/NAME;WRAPPER=CODE/('run_'+NAME+'_3090.sh')
    for n in ('contract','initialization','model','recurrent','frontend','data','epoch_views','optimization','checkpoint','preflight','train','smoke','staging'):
        globals()[n]=importlib.import_module(NAME+'.'+n)
    if t==3:globals()['lora']=importlib.import_module(NAME+'.lora')


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.ones(1,384));self.bias=nn.Parameter(torch.zeros(384))
        self.self_attn=nn.Identity();self.self_attn.dropout=0.;self.dropout=self.activation_dropout=0.
    def forward(self,x):return x+.01*torch.tanh(x*self.weight+self.bias)


class ToyWhisper(WhisperEncoder):
    """Declared routine fixture only; production receives real WhisperEncoder."""
    def __init__(self):
        nn.Module.__init__(self);self.layers=nn.ModuleList([ToyBlock() for _ in range(4)])
        self.layer_norm=nn.LayerNorm(384);self.config=SimpleNamespace();self.dropout=self.layerdrop=0.;self.gradient_checkpointing=False
    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return self.layer_norm(x)


class ToyWrapper(nn.Module):
    def __init__(self):super().__init__();self.encoder=ToyWhisper();self.calls=0
    def forward(self,features):
        self.calls+=1;raw=self.encoder(features['input_features'])
        return raw,torch.ones(raw.shape[:2],device=raw.device)


def native_bundle(text):
    native,instance,audit=base.native_bundle(text);native.audio_encoder.encoder=ToyWrapper()
    return native,instance,audit


def trained_fixture(text,path,native=None,dataset_seal='explicit504_fixture'):
    native=native if native is not None else native_bundle(text)[0]
    native.float();source_r.install(native.text_model.model,native.projector)
    wrapped=source_m.TrainingModel(native)
    with torch.no_grad():
        for n,p in wrapped.named_parameters():
            if p.requires_grad:p.add_(.006 if '.repool.projector2.' in n else .002)
        for r in native.text_model.model.model.routers.values():r.weight.normal_(0,.003)
        native.text_model.model.model.repool.gamma_logit.fill_(-1.41)
    spec=contract.SOURCE_CONTRACT
    bind=dict(recipe=spec['recipe'],code=spec['code'],geometry=spec['geometry'],
        initialization=dict(sha256=spec['published_sha256']),dataset_seal=dataset_seal)
    saved=dict(schema_version=spec['schema'],route=spec['route'],stage=spec['stage'],total_step=214,
        contract=bind,contract_sha256=contract.digest(bind),cursor=spec['cursor'],training_phase=spec['training_phase'],
        scheduler=spec['scheduler'],epochs=4,text_epochs=[1,2,3,4],precision='float32',autocast=False,grad_scaler=None,
        state_dict={n:v.detach().clone() for n,v in wrapped.state_dict().items()},frozen_sha256=source_m.frozen_digest(wrapped),
        optimizer={'explicit_ignored_source_Adam':True},random_state_by_rank=['explicit_ignored_rng'])
    torch.save(saved,path);return saved


def constructor(args,**kw):
    native,instance,audit=native_bundle(args.text_model_dir);audit.update(initialization.load_checkpoint(native,args.checkpoint))
    return instance,audit


def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor):
        return model.build(SimpleNamespace(checkpoint=path,text_model_dir=str(text)),torch.device('cpu'))


def update(w,b,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(w),[b],[True],opt,torch.device('cpu'),collective=collective,detailed=True)


def equal(a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for n in a:equal(a[n],b[n])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix=f'mesh-t{EXPERIMENT}-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=base.tokenizer_files(self.text)
    def fixture(self,rows=9):
        f=base.fixture(self.folder/'fixture',rows);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        path=self.folder/'source504.ckpt';source=trained_fixture(self.text,path,dataset_seal=records.seal['binding']['dataset_seal'])
        w,instance,audit=build_fixture_bundle(self.text,path);dataset=data.AudioDataset(records,instance)
        return f,index,records,path,source,w,dataset

    def test_source504_inheritance_new12_initial_parity_and_no_VO(self):
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        for n,v in saved['state_dict'].items():equal(v,w.state_dict()[n])
        allowed={'audio_lm.text_model.model.model.repool.'+n for n in ('fusion_scale','window_gate_scale','window_gate_bias')}
        if EXPERIMENT==3:allowed.update(n for n in w.state_dict() if n.endswith(('.lora_A','.lora_B')))
        self.assertEqual(set(w.state_dict())-set(saved['state_dict']),allowed)
        for n in ('fusion_scale','window_gate_scale','window_gate_bias'):
            self.assertEqual(int(getattr(core.repool,n).count_nonzero()),0)
        self.assertFalse(hasattr(core.repool,'v'));self.assertFalse(hasattr(core.repool,'o'))
        self.assertFalse(torch.equal(w.audio_lm.projector.linear1.weight,core.repool.projector2.linear1.weight))
        self.assertFalse({p.data_ptr() for p in w.audio_lm.projector.parameters()}&{p.data_ptr() for p in core.repool.projector2.parameters()})
        native,_,_=native_bundle(self.text);native.float();source_r.install(native.text_model.model,native.projector)
        reference=source_m.TrainingModel(native);reference.load_state_dict(saved['state_dict'],strict=True)
        b=data.collate([dataset[0],dataset[1]],self.tokenizer);core.audit_mode=True
        ref_f=importlib.import_module(SOURCE+'.frontend');right=ref_f.prepare_inputs(reference.audio_lm,b)
        own=frontend.prepare_inputs(w.audio_lm,b)
        a=w.audio_lm.text_model.model(**own);z=reference.audio_lm.text_model.model(**right)
        torch.testing.assert_close(a.logits,z.logits,rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(a.loss,z.loss,rtol=3e-6,atol=3e-6)
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        audit=core.repool.last_audit;real=audit['counts']>0
        torch.testing.assert_close(audit['window_gate'][real],torch.ones_like(audit['window_gate'][real]),rtol=1e-6,atol=1e-6)
        if EXPERIMENT==3:self.assertTrue(all(int(p.count_nonzero())==0 for n,p in core.named_parameters() if n.endswith('.lora_B')))

    def test_two_views_tokens_labels_shuffle_manifest_and_all4264_learning_rates(self):
        f,index,records,path,saved,w,dataset=self.fixture(33);ref=importlib.import_module(BASELINE+'.data')
        before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        other=ref.Records(ref.build_index(f.output,self.text,self.folder/'495-cache'));self.addCleanup(other.close)
        views=importlib.import_module(BASELINE+'.epoch_views');oldtrain=importlib.import_module(BASELINE+'.train')
        for i in range(33):
            for epoch in (0,1):
                a=epoch_views.select_view(records[i],epoch);b=views.select_view(other[i],epoch)
                for n in ('pre','post','response','metadata_sha256'):self.assertEqual(a[n],b[n])
        for e in (0,1):self.assertEqual(train.epoch_order(333,e),oldtrain.epoch_order(333,e))
        for p,v in before.items():self.assertEqual(p.read_bytes(),v)
        self.assertEqual(len(records.seal['epoch_max_sequence_tokens']),2)
        g=contract.geometry(272824);self.assertEqual((g['steps_per_epoch'],g['total_steps'],g['warmup_steps']),(2132,4264,214))
        self.assertEqual(g['checkpoint_steps'],[214,1000,2000,2132,3000,4000,4264])
        old=importlib.import_module(BASELINE+'.contract');v2=source_c
        for i in range(4264):
            for role in contract.PEAKS:
                lr=contract.lr_at(i,g,role)
                if role.startswith('audio_last1'):self.assertAlmostEqual(lr,.1*old.lr_at(i,g,'lm_decay'),places=18)
                elif role=='lora':self.assertEqual(lr,old.lr_at(i,g,'router'))
                elif role.startswith('repool'):self.assertEqual(lr,v2.lr_at(i,v2.geometry(272824),role))
                else:self.assertEqual(lr,old.lr_at(i,g,'projector_no_decay' if role=='projector_no_decay' else 'projector_decay' if role.startswith('projector') else 'router' if role=='router' else 'lm_no_decay' if role.endswith('_no_decay') else 'lm_decay'))

    def test_optimizer_groups_full_base_training_freezing_and_first_two_updates(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(272824);opt=optimization.build_optimizer(w,g)
        self.assertEqual(len(opt.param_groups),{3:12,4:13}[EXPERIMENT])
        ids=[id(p) for gr in opt.param_groups for p in gr['params']];self.assertEqual(len(ids),len(set(ids)))
        initial={n:p.detach().clone() for n,p in w.named_parameters()};b=data.collate([dataset[0],dataset[1]],self.tokenizer)
        for i in range(2):
            loss,audit,_=update(w,b,opt);optimization.set_lrs(opt,i+1,g)
            self.assertTrue(math.isfinite(loss))
            for n,p in w.named_parameters():
                self.assertEqual(p.requires_grad,model.trainable_name(n))
                if p.requires_grad:self.assertEqual(float(opt.state[p]['step']),i+1)
                else:equal(initial[n],p);self.assertIsNone(p.grad);self.assertNotIn(p,opt.state)
            if EXPERIMENT==4:self.assertGreater(audit['intervention_gradients']['whisper_last1'],0)
            else:
                self.assertGreater(audit['intervention_gradients']['lora_B'],0)
                if i==0:self.assertEqual(audit['intervention_gradients']['lora_A'],0.)
                else:self.assertGreater(audit['intervention_gradients']['lora_A'],0.)
        self.assertFalse(torch.equal(initial['audio_lm.text_model.model.model.layers.13.self_attn.q_proj.weight'],dict(w.named_parameters())['audio_lm.text_model.model.model.layers.13.self_attn.q_proj.weight']))
        if EXPERIMENT==3:
            self.assertIn('v2a',audit['repool']);self.assertGreater(audit['repool']['valid_audio_tokens'],0)

    def test_full_model_checkpoint_owning_snapshot_rejections_and_resume_update(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        b=data.collate([dataset[0]],self.tokenizer);update(w,b,opt);optimization.set_lrs(opt,1,g)
        bind=dict(recipe=contract.RECIPE,geometry=g);states=[checkpoint.rng_state(torch.device('cpu'))]
        value=checkpoint.payload(w,opt,bind,1,states,model.frozen_digest(w));checkpoint.validate(value,w,opt,bind)
        target=self.folder/'checkpoint/model--step-1.ckpt';checkpoint.save(target,value)
        loaded=torch.load(target,map_location='cpu',weights_only=True);equal(loaded,value)
        other,_,_=build_fixture_bundle(self.text,path);other.load_state_dict(loaded['state_dict'],strict=True)
        newopt=optimization.build_optimizer(other,g);newopt.load_state_dict(loaded['optimizer'])
        a=update(w,b,opt);z=update(other,b,newopt);equal(w.state_dict(),other.state_dict());equal(opt.state_dict(),newopt.state_dict())
        checkpoint.validate(value,other,newopt,bind)
        for mutate in (lambda x:x.update(schema_version=495),lambda x:x.update(route='other_experiment'),
                lambda x:x.update(text_epochs=[3,4]),lambda x:x['state_dict'].pop(next(n for n in x['state_dict'] if model.trainable_name(n))),
                lambda x:x['optimizer']['state'].pop(next(iter(x['optimizer']['state']))),lambda x:x['scheduler']['next_lrs'].update(router=1.)):
            bad=copy.deepcopy(value);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,other,newopt,bind)

    def test_actual_probe_allocates_adam_publishes_reload_and_restores_everything(self):
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        before=checkpoint.cpu_snapshot(dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
        def gather(states,value):states[0]=value
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None),patch.object(optimization.dist,'all_gather_object',side_effect=gather):
            result=smoke.node_smoke(LocalDDP(w),dataset,self.tokenizer,g,torch.device('cpu'),collective,opt,0,contract=dict(recipe=contract.RECIPE,geometry=g),checkpoint_root=self.folder)
        self.assertEqual(result['checkpoint_publish_reload'],'PASS')
        equal(before,dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))

    def test_cpu_admission_released_sha_and_no_old_init_or_state(self):
        f,index,records,path,saved,w,dataset=self.fixture()
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),output_root=self.folder/'out',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(cfg['resume_step'],0);self.assertEqual(cfg['contract']['recipe']['text_epochs'],[1,2]);self.assertIsNone(cfg['resume_checkpoint'])
        self.assertFalse(cfg['model_audit']['optimizer_loaded']);self.assertFalse(cfg['model_audit']['rng_loaded'])
        self.assertEqual(cfg['model_audit']['source_step'],214)
        native,_,_=native_bundle(self.text);bad=copy.deepcopy(saved);bad['schema_version']=505
        broken=self.folder/'bad.ckpt';torch.save(bad,broken)
        with self.assertRaises(ValueError):initialization.load_checkpoint(native,broken)

    def test_one_whisper_call_multisegment_audio_only_and_original_router_queries(self):
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        f,index,records,path,saved,w,dataset=self.fixture();b=data.collate([dataset[0],dataset[1]],self.tokenizer)
        b['audio_features_batch']={k:torch.cat([v[:1],v],0) for k,v in b['audio_features_batch'].items()}
        b['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]=torch.tensor([0,0,1])
        if EXPERIMENT in (3,4):b['audio_valid_samples']=torch.tensor([321,480000,9921])
        encoder=w.audio_lm.audio_encoder.encoder;encoder.calls=0
        inputs=frontend.prepare_inputs(w.audio_lm,b);self.assertEqual(encoder.calls,1)
        core=w.audio_lm.text_model.model.model;core.audit_mode=True
        w.audio_lm.text_model.model(**inputs)
        equal(core.last_audit['write_1_query'],core.last_audit['core1_input']);equal(core.last_audit['read_final_query'],core.last_audit['core1_input'])
        if EXPERIMENT in (3,4):
            support=torch.zeros_like(inputs['attention_mask'],dtype=torch.bool);support[inputs['audio_assignment'][:,None],inputs['audio_positions']]=True
            self.assertEqual(int(core.last_audit['repool_delta'][~support].count_nonzero()),0)
            self.assertEqual(inputs['audio_valid_frames'].sum(-1).tolist(),[2,1500,32])

    def test_no_target_or_generated_suffix_feedback(self):
        f,index,records,path,saved,w,dataset=self.fixture();b=data.collate([dataset[0]],self.tokenizer)
        report=model.source_probe(w,b)
        self.assertIn('PASS',report.values())
        if EXPERIMENT in (3,4):
            core=w.audio_lm.text_model.model.model;core.audit_mode=True;inputs=frontend.prepare_inputs(w.audio_lm,b)
            start=int((inputs['labels'][0]!=-100).nonzero()[0]);inputs.pop('labels')
            with torch.no_grad():a=w.audio_lm.text_model.model(**inputs).logits
            delta=core.last_audit['repool_delta'].clone();inputs['inputs_embeds'][:,start:]=torch.randn_like(inputs['inputs_embeds'][:,start:])*10
            with torch.no_grad():z=w.audio_lm.text_model.model(**inputs).logits
            torch.testing.assert_close(a[:,:start],z[:,:start],rtol=1e-5,atol=1e-6);equal(delta,core.last_audit['repool_delta'])

    def launch(self,config,stop=0):
        path=self.folder/f'config-{time.time_ns()}.json';path.write_text(json.dumps(config),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        procs=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'worker-{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                procs.append(subprocess.Popen([sys.executable,'-B',str(ROOT/'tests/samsone356m_mesh_t34_cpu_worker.py'),str(EXPERIMENT),str(path),str(stop)],env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for p,(_,log) in zip(procs,streams):self.assertEqual(p.wait(timeout=300),0,log.read_text(encoding='utf-8',errors='replace')[-16000:])
        finally:
            for p in procs:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()

    def test_two_gloo_actual_local_staging_two_epochs_and_three_full_resumes(self):
        f,index,records,path,saved,w,dataset=self.fixture(33);g=contract.geometry(33,2,4,4)
        g['checkpoint_steps']=[1,2,3,4];seal=data.verify_index(index)
        bind=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        cfg=dict(contract=bind,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,test_source=str(path))
        self.launch(cfg);final=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2,3):
            split=dict(cfg,output_root=str(self.folder/f'split-{stop}'));self.launch(split,stop)
            ck=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(ck),resume_step=stop,resume_identity=contract.identity(ck));self.launch(split)
            actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,state in final['optimizer']['state'].items():
                for n,v in state.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
        self.assertTrue(all(float(v['step'])==4 for v in final['optimizer']['state'].values()))
        self.assertEqual(final['cursor'],[2,0]);self.assertEqual(final['text_epochs'],[1,2])
        rows=[json.loads(s) for s in (Path(cfg['output_root'])/'formal/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([r['text_epoch'] for r in rows],[1,1,2,2]);self.assertTrue(all(r['audio_read_mode']=='local' for r in rows))
        for row in rows:
            self.assertTrue(row['intervention_gradients'])
            if EXPERIMENT in (3,4):self.assertEqual(sum(row['repool']['relative_rms_histogram'].values()),row['repool']['valid_audio_tokens'])

    def test_actual_bash_cpu_failure_preflight_only_one_submit_and_gpu_cleanup(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        r=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/t123 space'],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr);self.assertIn(f'experiment=MESH_T{EXPERIMENT}_V2A_INIT504_STEP214',r.stdout);self.assertIn(contract.DEFAULT_CHECKPOINT,r.stdout)
        self.assertIn('stage_all_before_training',r.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True);conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt';env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"','test',binaries.as_posix(),WRAPPER.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        self.assertEqual(call().returncode,0);tokens=capture.read_text().splitlines();self.assertEqual(tokens.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(tokens[tokens.index(key)+1],value)
        import test_samsone356m_mesh_core_range as inherited
        # The inherited standalone test creates its own bin/conda fixture.
        original=self.folder;self.folder=original/'gpu-cleanup';self.folder.mkdir()
        try:
            with patch.object(inherited,'contract',contract,create=True),patch.object(inherited,'PACKAGE',NAME,create=True):inherited.Tests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)
        finally:self.folder=original

    def test_full47_layer_independent_list_slots_effective_lora_and_all_gradients(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        if EXPERIMENT in (3,4):from test_samsone356m_repool_joint4_v2a import independent_reference
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        with torch.no_grad():
            for r in core.routers.values():r.weight.normal_(0,.02)
            if EXPERIMENT==3:
                for n,p in core.named_parameters():
                    if n.endswith('.lora_B'):p.normal_(0,.02)
            if EXPERIMENT in (3,4):
                core.repool.fusion_scale.fill_(.3);core.repool.window_gate_scale.fill_(.4)
        x=torch.randn(1,57,16,requires_grad=True);mask=torch.ones(1,57,dtype=torch.long)
        ctx={}
        if EXPERIMENT in (3,4):
            raw=torch.randn(1,1500,384,requires_grad=True);valid=torch.arange(1500)[None]<65
            avg=raw.reshape(1,50,30,384).mean(2);assignment=torch.tensor([0]);positions=torch.arange(1,51)[None]
            regions=torch.full((1,57),-2,dtype=torch.long);regions[0,52:]=torch.tensor([-1,-1,0,1,2])
            ctx=dict(audio_raw=raw,audio_valid_frames=valid,audio_average=avg,audio_assignment=assignment,audio_positions=positions,query_regions=regions)
        actual=core(inputs_embeds=x,attention_mask=mask,**ctx).last_hidden_state
        pos=torch.arange(57);pid=pos[None];causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,cache_position=pos,past_key_values=None,position_ids=pid);rope=core.rotary_emb(x,pid)
        args=dict(attention_mask=causal,position_ids=pid,past_key_value=None,cache_position=pos,position_embeddings=rope)
        def block(h,indices,second=False):
            for i in indices:
                layer=core.layers[i]
                if second and EXPERIMENT==3:
                    replacements={name+'.weight':layer.get_submodule(name).weight+2*layer.get_submodule(name).lora_B@layer.get_submodule(name).lora_A for name in lora.TARGETS}
                    h=torch.func.functional_call(layer,replacements,(h,),args)
                else:h=layer(h,**args)
            return h
        def route(name,q):return torch.softmax(torch.nn.functional.linear(q,core.routers[name].weight,core.routers[name].bias),-1)
        slots=[x]+[torch.zeros_like(x) for _ in range(4)]
        def write(v,r):return [s+v*r[:,:,i:i+1] for i,s in enumerate(slots)]
        def read(r):return sum(s*r[:,:,i:i+1] for i,s in enumerate(slots))
        pre=block(x,range(13));slots=write(pre,route('write_pre',pre));entry=read(route('read_pre',pre))
        first=block(entry,range(13,28));slots=write(first,route('write_0',entry));x2=read(route('read_0',entry))
        delta=independent_reference(core.repool,first,x2,raw,valid,avg,assignment,positions,regions)[0] if EXPERIMENT in (3,4) else torch.zeros_like(x2)
        second=block(x2+delta,range(13,28),True);slots=write(second,route('write_1',x2));coda=read(route('read_final',x2))
        expected=core.norm(block(coda,range(28,32)))
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=2e-6)
        params=[x,*[p for p in core.parameters() if p.requires_grad]]
        if EXPERIMENT in (3,4):params.append(raw)
        probe=torch.randn_like(actual)
        ga=torch.autograd.grad((actual*probe).sum(),params,retain_graph=True);ge=torch.autograd.grad((expected*probe).sum(),params)
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=1e-3,atol=3e-5)

    def test_intervention_scope_modes_gradients_exception_cleanup_and_counts(self):
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        if EXPERIMENT==4:
            w.eval();self.assertFalse(any(m.training for m in w.audio_lm.audio_encoder.modules()));w.train()
            for n,m in w.audio_lm.audio_encoder.named_modules():
                selected=n=='encoder.encoder.layers.3' or n.startswith('encoder.encoder.layers.3.')
                self.assertEqual(m.training,selected)
            b=data.collate([dataset[0]],self.tokenizer);w(b).backward()
            for n,p in w.audio_lm.audio_encoder.named_parameters():
                if n.startswith('encoder.encoder.layers.3.'):
                    self.assertIsNotNone(p.grad);self.assertGreater(float(p.grad.abs().sum()),0)
                else:self.assertIsNone(p.grad)
            from transformers import WhisperConfig,WhisperModel
            actual=WhisperModel(WhisperConfig.from_pretrained(base.common.WHISPER_CONFIG_DIR,local_files_only=True)).encoder
            self.assertEqual(sum(p.numel() for p in actual.layers[3].parameters()),1774080)
        else:
            # Context changes affect only a particular forward; selected tensor
            # graphs survive reset and backward through both invocations.
            target=lora.Loop2Linear(nn.Linear(7,5,bias=False));x=torch.randn(2,3,7,requires_grad=True)
            with torch.no_grad():target.lora_B.normal_(0,.2)
            target.active=False;a=target(x);target.active=True;b=target(x);target.active=False
            expected=torch.nn.functional.linear(x,target.weight+2*target.lora_B@target.lora_A)
            torch.testing.assert_close(b,expected,rtol=2e-6,atol=2e-7)
            loss=(a+b).square().sum();gr=torch.autograd.grad(loss,(x,target.weight,target.lora_A,target.lora_B),retain_graph=True)
            ref=(torch.nn.functional.linear(x,target.weight)+expected).square().sum()
            rg=torch.autograd.grad(ref,(x,target.weight,target.lora_A,target.lora_B))
            for u,v in zip(gr,rg):torch.testing.assert_close(u,v,rtol=2e-5,atol=2e-5)
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                with lora.context(core.layers[13],1):raise RuntimeError('fixture')
            self.assertTrue(all(not m.active for i in range(13,28) for m in lora.modules(core.layers[i])))
            core.audit_mode=True;bch=data.collate([dataset[0]],self.tokenizer);inputs=frontend.prepare_inputs(w.audio_lm,bch)
            with torch.no_grad():w.audio_lm.text_model.model(**inputs)
            first=core.last_audit['core0_output'].clone();second=core.last_audit['core1_output'].clone();query=core.last_audit['write_1_query'].clone()
            calls=[];handles=[]
            for i in range(13,28):
                for m in lora.modules(core.layers[i]):handles.append(m.register_forward_pre_hook(lambda m,args:calls.append(m.active)))
            try:
                with torch.no_grad():
                    for n,p in core.named_parameters():
                        if n.endswith('.lora_B'):p.normal_(0,.05)
                    w.audio_lm.text_model.model(**inputs)
            finally:
                for h in handles:h.remove()
            self.assertEqual(calls,[False]*105+[True]*105)
            equal(first,core.last_audit['core0_output']);equal(query,core.last_audit['write_1_query'])
            self.assertFalse(torch.equal(second,core.last_audit['core1_output']))
            dims=[(960,960),(960,320),(960,320),(960,960),(960,2560),(960,2560),(2560,960)]
            count=0
            for incoming,outgoing in dims:
                m=lora.Loop2Linear(nn.Linear(incoming,outgoing,bias=False));count+=m.lora_A.numel()+m.lora_B.numel()
            self.assertEqual(15*count,2035200)

    def test_real_bf16_noinit_full_construct_with_actual_whisper_and_backward(self):
        import shutil
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        from samsone.models.text import lm as native_lm
        from samsone.models import projectors
        f=base.fixture(self.folder/'real-fixture',9);native,_,_=base.native_bundle(self.text)
        enc=WhisperAudioEncoder.__new__(WhisperAudioEncoder);nn.Module.__init__(enc)
        enc.encoder=WhisperModel(WhisperConfig.from_pretrained(base.common.WHISPER_CONFIG_DIR,local_files_only=True)).encoder
        native.audio_encoder=AudioEncoderWithPooling(enc,FixedLengthAudioEmbeddingsPooler())
        cfg=copy.deepcopy(native.text_model.model.config);cfg.vocab_size=49152;cfg.torch_dtype=torch.bfloat16
        text=self.folder/'bf16-config';shutil.copytree(self.text,text);cfg.save_pretrained(text)
        path=self.folder/'real-source504.ckpt';saved=trained_fixture(self.text,path,native)
        real_lm=native_lm.HuggingFaceLM;real_projector=projectors.NonLinearProjector
        def make_lm(_path,*a,**kw):
            m=real_lm(str(text),*a,**kw)
            self.assertEqual(m.embedding_layer.weight.dtype,torch.bfloat16)
            with torch.no_grad():
                for p in m.parameters():p.fill_(float('nan'))
            return m
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR))
        with patch.object(native_lm,'HuggingFaceLM',side_effect=make_lm),patch.object(projectors,'NonLinearProjector',side_effect=lambda incoming,outgoing,**kw:real_projector(incoming,16,**kw)):
            w,instance,audit=model.build(args,torch.device('cpu'))
        for n,v in saved['state_dict'].items():equal(v.float(),w.state_dict()[n])
        idx=data.build_index(f.output,self.text,self.folder/'real-cache');records=data.Records(idx);self.addCleanup(records.close)
        dataset=data.AudioDataset(records,instance);b=data.collate([dataset[0]],self.tokenizer);loss=w(b);loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for n,p in w.audio_lm.audio_encoder.named_parameters():
            if EXPERIMENT==4 and n.startswith('encoder.encoder.layers.3.'):
                self.assertIsNotNone(p.grad);self.assertTrue(bool(torch.isfinite(p.grad).all()))
            else:self.assertIsNone(p.grad)
        if EXPERIMENT==4:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in w.audio_lm.audio_encoder.encoder.encoder.layers[3].parameters()),0.)

    def test_lora_T2_T3_same_initial_A_rng_and_V2A_inventory(self):
        from samsone.models.projectors import NonLinearProjector
        if EXPERIMENT in (3,4):
            m=importlib.import_module(NAME+'.repool').AcousticRepool(960,NonLinearProjector(384,960,dropout_p=0))
            self.assertEqual(sum(p.numel() for p in m.parameters()),1465165)
        f,index,records,path,saved,w,dataset=self.fixture();g=contract.geometry(272824)
        self.assertEqual(contract.RECIPE['added_parameters'],{3:3529195,4:1493995}[EXPERIMENT])
        if EXPERIMENT==3:
            peer=importlib.import_module('samsone356m_mesh_l14_28x2_t2_loop2_lora_r8.lora')
            native,_,_=native_bundle(self.text);r=importlib.import_module(BASELINE+'.recurrent');core=r.install(native.text_model.model)
            inherited={n:id(p) for n,p in core.named_parameters()};before=torch.get_rng_state();peer.install(core)
            equal(before,torch.get_rng_state())
            for n,p in core.named_parameters():
                if n in inherited:self.assertEqual(id(p),inherited[n])
            own=w.audio_lm.text_model.model.model
            for n,p in core.named_parameters():
                if n.endswith(('.lora_A','.lora_B')):equal(p,dict(own.named_parameters())[n])

    def test_source504_exact_whitelist_header_dtype_freeze_and_no_wrong505(self):
        f,index,records,path,saved,w,dataset=self.fixture()
        prefix='audio_lm.text_model.model.model.repool.'
        last=next(n for n in saved['state_dict'] if n.startswith('audio_lm.audio_encoder.encoder.encoder.layers.3.'))
        mutations=[lambda x:x.update(schema_version=505),lambda x:x.update(route='wrong_route'),
            lambda x:x.update(total_step=213),lambda x:x.update(training_phase=dict(phase_id=2,phase_step=0)),
            lambda x:x['scheduler']['next_lrs'].update(router=1e-6),lambda x:x['contract'].update(code='wrong_code'),
            lambda x:x['contract']['recipe'].update(lora=True),lambda x:x['contract']['initialization'].update(sha256='wrong_ancestor'),
            lambda x:x['state_dict'].pop(prefix+'projector2.linear1.weight'),
            lambda x:x['state_dict'].pop(prefix+'gamma_logit'),
            lambda x:x['state_dict'].update({prefix+'v.weight':torch.eye(384)}),
            lambda x:x['state_dict'].update({prefix+'fusion_scale':torch.zeros(4)}),
            lambda x:x['state_dict'].update({prefix+'q.weight':x['state_dict'][prefix+'q.weight'].bfloat16()}),
            lambda x:x['state_dict'].update({prefix+'gamma_logit':torch.tensor(float('nan'))}),
            lambda x:x['state_dict'].update({last:x['state_dict'][last]+.1}),
            lambda x:x['state_dict'].update({'audio_lm.text_model.model.lm_head.weight':torch.zeros_like(x['state_dict']['audio_lm.text_model.model.lm_head.weight'])})]
        for mutate in mutations:
            bad=copy.deepcopy(saved);mutate(bad);bad['contract_sha256']=contract.digest(bad['contract'])
            target=self.folder/'bad-source.ckpt';torch.save(bad,target);native,_,_=native_bundle(self.text)
            with self.assertRaises(ValueError):initialization.load_checkpoint(native,target)
        # Both destinations must use ORIGINAL504 freeze rules, including block3
        # even when the T4 destination unfreezes it.
        self.assertEqual(saved['schema_version'],504)
        native,_,_=native_bundle(self.text);rng=checkpoint.rng_state(torch.device('cpu'))
        with patch.object(torch,'load',wraps=torch.load) as loader:audit=initialization.load_checkpoint(native,path)
        equal(rng,checkpoint.rng_state(torch.device('cpu')))
        self.assertTrue(loader.call_args.kwargs['mmap']);self.assertTrue(loader.call_args.kwargs['weights_only'])
        self.assertEqual(audit['source_frozen_rule'],'original504_allWhisper_frozen')

    def test_restart_214_is_lineage_only_Adam1_RNG_E1_and_source_read_only(self):
        f,index,records,path,saved,w,dataset=self.fixture();before=contract.identity(path)
        native,_,_=native_bundle(self.text);audit=initialization.load_checkpoint(native,path)
        self.assertEqual(audit['source_step'],214);self.assertTrue(audit['independent_projector_inherited'])
        for name in ('optimizer_loaded','scheduler_loaded','rng_loaded','cursor_loaded','independent_projector_copied','fresh_original_routers_initialized'):
            self.assertFalse(audit[name],name)
        g=contract.geometry(272824);opt=optimization.build_optimizer(w,g)
        self.assertFalse(opt.state);self.assertEqual(contract.cursor(0,g),(0,0));self.assertEqual(g['total_steps'],4264)
        for group in opt.param_groups:self.assertEqual(group['lr'],1e-7 if group['role'].startswith('audio_last1') else 1e-6)
        update(w,data.collate([dataset[0]],self.tokenizer),opt)
        self.assertTrue(all(float(state['step'])==1 for state in opt.state.values()))
        self.assertEqual(before,contract.identity(path))
        newer=path.with_name('model--step-1000.ckpt');torch.save({'irrelevant_newer_source_sibling':True},newer)
        native,_,_=native_bundle(self.text);initialization.load_checkpoint(native,path)
        self.assertEqual(before,contract.identity(path))
        with self.assertRaises(ValueError):checkpoint.validate(saved,w,opt,dict(recipe=contract.RECIPE,geometry=g))

    def test_source_run_output_protection_and_source_dataset_identity(self):
        import shutil
        f,index,records,path,saved,w,dataset=self.fixture()
        source=self.folder/'original504_run/formal/checkpoints/model--step-214.ckpt';source.parent.mkdir(parents=True);shutil.copyfile(path,source)
        args=SimpleNamespace(data_dir=f.output,checkpoint=source,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),output_root=self.folder/'new_run',index_cache_root=self.folder/'cache',config_output=self.folder/'source-admission.json',resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        before=contract.identity(source)
        with patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(cfg['contract']['initialization'],before);self.assertEqual(cfg['resume_step'],0)
        for out in (source.parent.parent.parent,source.parent.parent.parent/'nested_run'):
            args.output_root=out
            with patch.object(initialization,'construct',side_effect=constructor),self.assertRaises(ValueError):preflight.prepare(args)
            with patch.object(preflight,'options',return_value=SimpleNamespace(parse_args=lambda:args)),patch.object(preflight,'write_json') as failure_write:
                with self.assertRaises(ValueError):preflight.main()
                failure_write.assert_not_called()
        args.output_root=self.folder/'new_run'
        for field,destination in (('index_cache_root',source.parent.parent.parent/'bad_cache'),('config_output',source.parent.parent.parent/'bad_config.json')):
            original=getattr(args,field);setattr(args,field,destination)
            with self.assertRaises(ValueError):preflight.prepare(args)
            with patch.object(preflight,'options',return_value=SimpleNamespace(parse_args=lambda:args)),patch.object(preflight,'write_json') as failure_write:
                with self.assertRaises(ValueError):preflight.main()
                failure_write.assert_not_called()
            self.assertFalse(destination.with_suffix('.failed.json').exists())
            self.assertFalse(destination.exists());setattr(args,field,original)
        bad=copy.deepcopy(saved);bad['contract']['dataset_seal']='wrong_source_dataset';bad['contract_sha256']=contract.digest(bad['contract'])
        broken=self.folder/'wrong_dataset.ckpt';torch.save(bad,broken);args.checkpoint=broken
        with patch.object(initialization,'construct',side_effect=constructor),self.assertRaises(ValueError):preflight.prepare(args)
        self.assertEqual(before,contract.identity(source))

    def test_T4_acoustic_main_and_retrieval_gradients_sum_without_detach(self):
        f,index,records,path,saved,w,dataset=self.fixture()
        if EXPERIMENT==3:
            self.assertFalse(any(p.requires_grad for p in w.audio_lm.audio_encoder.parameters()))
            self.assertTrue(any(n.endswith('.lora_A') for n in w.state_dict()))
            return
        self.assertFalse(any('lora_' in n for n in w.state_dict()))
        b=data.collate([dataset[0]],self.tokenizer);inputs=frontend.prepare_inputs(w.audio_lm,b)
        raw=inputs['audio_raw'];avg=inputs['audio_average'];x=inputs['inputs_embeds']
        self.assertTrue(raw.requires_grad);self.assertTrue(avg.requires_grad);self.assertTrue(x.requires_grad)
        last=list(w.audio_lm.audio_encoder.encoder.encoder.layers[3].parameters())
        main=(x*torch.randn_like(x)).sum()
        core=w.audio_lm.text_model.model.model
        states=torch.randn_like(x);regions=inputs['query_regions']
        delta,_=core.repool(states,x,raw,inputs['audio_valid_frames'],avg,inputs['audio_assignment'],inputs['audio_positions'],regions)
        side=(delta*torch.randn_like(delta)).sum()
        gm=torch.autograd.grad(main,last,retain_graph=True)
        gs=torch.autograd.grad(side,last,retain_graph=True)
        both=torch.autograd.grad(main+side,last)
        self.assertGreater(sum(float(g.abs().sum()) for g in gm),0.)
        self.assertGreater(sum(float(g.abs().sum()) for g in gs),0.)
        for m,s,total in zip(gm,gs,both):torch.testing.assert_close(m+s,total,rtol=2e-4,atol=2e-5)

    def test_both_destinations_share_exact_inherited_backbone_and_new_A12(self):
        f,index,records,path,saved,w,dataset=self.fixture();peer_id=7-EXPERIMENT;name=NAMES[peer_id]
        peer_i=importlib.import_module(name+'.initialization');peer_m=importlib.import_module(name+'.model')
        native,_,_=native_bundle(self.text);peer_i.load_checkpoint(native,path);peer=peer_m.TrainingModel(native)
        a=w.state_dict();b=peer.state_dict()
        for n in a.keys()&b.keys():equal(a[n],b[n])
        only=set(a)^set(b)
        self.assertTrue(only);self.assertTrue(all(n.endswith(('.lora_A','.lora_B')) for n in only))
        self.assertEqual(contract.SOURCE_CONTRACT,importlib.import_module(name+'.contract').SOURCE_CONTRACT)
        self.assertEqual(contract.DEFAULT_CHECKPOINT,importlib.import_module(name+'.contract').DEFAULT_CHECKPOINT)
