"""L10 constant214 preparation; original formal warmup/cosine; complete stage resumes."""
import copy
import importlib
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import test_samsone356m_acoustic_qnorm as base
import test_samsone356m_repool_joint4_v2a as original
from test_samsone_spri_stage1 import LocalDDP,collective
from build_samsone356m_repool_range214 import ROOT,CODE,NAMES,DELIVERY,PARENT

equal=original.equal

def configure(start):
    global START,NAME,PACKAGE,WRAPPER
    START=start;NAME=NAMES[start];PACKAGE=CODE/NAME;WRAPPER=CODE/('run_'+NAME+'_3090.sh')
    for n in ('contract','model','initialization','recurrent','data','epoch_views','frontend','repool','optimization','checkpoint','preflight','smoke','train','staging'):
        globals()[n]=importlib.import_module(NAME+'.'+n)

def published_fixture(text,path,native=None):
    native=native if native is not None else base.native_bundle(text)[0]
    saved=dict(state_dict={'audio_lm.'+n:v.bfloat16() if v.is_floating_point() else v for n,v in native.state_dict().items()},optimizer={'ignored':True},random_state_by_rank=['ignored'])
    torch.save(saved,path);return saved

def constructor(args,**kwargs):
    native,instance,audit=base.native_bundle(args.text_model_dir);audit.update(initialization.load_checkpoint(native,args.checkpoint))
    return instance,audit

def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
        return model.build(SimpleNamespace(text_model_dir=str(text),checkpoint=path),torch.device('cpu'))

def update(w,b,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(w),[b],[True],opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix=f'repool-l{START}-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=base.tokenizer_files(self.text)
    def fixture(self,rows=9):
        f=base.fixture(self.folder/'fixture',rows);idx=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(idx);self.addCleanup(records.close);path=self.folder/'published.ckpt';saved=published_fixture(self.text,path)
        w,instance,audit=build_fixture_bundle(self.text,path);return f,idx,records,path,saved,w,data.AudioDataset(records,instance)
    def test_published_values_router_bias_repool_initialization_independent_P2_and_exact_trace(self):
        f,idx,records,path,saved,w,ds=self.fixture();core=w.audio_lm.text_model.model.model
        for n,v in saved['state_dict'].items():self.assertTrue(torch.equal(v.float(),w.state_dict()[n]),n)
        for n,r in core.routers.items():
            self.assertEqual(int(r.weight.count_nonzero()),0);equal(r.bias.detach(),torch.tensor(contract.ROUTER_INIT_BIAS[n]))
        for n,v in w.audio_lm.projector.state_dict().items():equal(v,core.repool.projector2.state_dict()[n])
        self.assertFalse({p.data_ptr() for p in w.audio_lm.projector.parameters()}&{p.data_ptr() for p in core.repool.projector2.parameters()})
        self.assertEqual(float(core.repool.gamma_logit.detach()),-2)
        for n in ('fusion_scale','window_gate_scale','window_gate_bias'):self.assertEqual(int(getattr(core.repool,n).count_nonzero()),0)
        core.audit_mode=True;w(data.collate([ds[0]],self.tokenizer))
        expected=tuple(range(START-1))+tuple(range(START-1,28))*2+tuple(range(28,32))
        self.assertEqual(core.last_layer_trace,expected);self.assertEqual(len(expected),61-START);self.assertEqual(core.last_final_norm_calls,1)
        for n in ('write_1_query','read_final_query'):equal(core.last_audit[n],core.last_audit['core1_input'])
    def test_formal_unchanged_and_all214_preparation_groups_constant(self):
        g=contract.geometry(272824);og=original.contract.geometry(272824)
        self.assertEqual((g['prepare_steps'],g['total_steps'],g['warmup_steps'],g['steps_per_epoch']),(214,4264,214,2132))
        self.assertEqual(contract.TEXT_EPOCHS,(1,2));self.assertEqual(len(contract.PEAKS),11)
        for role in contract.PEAKS:
            for i in range(4264):self.assertEqual(contract.lr_at(i,g,role),original.contract.lr_in_phase(i,og,role,1))
            self.assertEqual(contract.lr_at(0,g,role),1e-6);self.assertAlmostEqual(contract.lr_at(213,g,role),contract.PEAKS[role],places=18)
            self.assertAlmostEqual(contract.lr_at(4263,g,role),.1*contract.PEAKS[role],places=18)
        for i in range(215):
            self.assertEqual(contract.stage_lrs_at(i,g,'prepare'),{role:1e-6 for role in contract.PEAKS})
        for role in contract.PEAKS:
            self.assertEqual(contract.stage_lr_at(0,g,role,'formal'),1e-6)
            self.assertEqual(contract.stage_lr_at(1,g,role,'prepare'),1e-6)
            self.assertGreater(contract.stage_lr_at(1,g,role,'formal'),1e-6)
            self.assertEqual(contract.stage_lr_at(213,g,role,'formal'),contract.lr_at(213,g,role))
        self.assertEqual(contract.cursor(4264,g),(2,0));self.assertEqual(checkpoint.progress('formal',4264,g)['physical_updates'],4478)
        for n,p in self.fixture()[5].named_parameters():
            if '.model.layers.' in n:
                layer=int(n.split('.model.layers.')[1].split('.')[0]);role=model.parameter_role(n,p)
                self.assertTrue(role.startswith('core' if START-1<=layer<28 else 'other_lm'))
    def test_two_views_exact_original495_tokens_labels_and_shuffle_no_manifest_changes(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        source=importlib.import_module('samsone356m_mesh_l14_28x2_epoch2_permute.data')
        f=base.fixture(self.folder/'fixture',9);before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        idx=data.build_index(f.output,self.text,self.folder/'cache');r=data.Records(idx);old=source.Records(source.build_index(f.output,self.text,self.folder/'oldcache'))
        self.addCleanup(r.close);self.addCleanup(old.close)
        for i in range(len(r)):
            for a,b in ((r[i],old[i]),(r[i]['epoch_views'][0],old[i]['epoch2'])):
                for n in ('post','pre','response','metadata_sha256'):self.assertEqual(a[n],b[n])
        self.assertEqual(r.seal['executed_text_epochs'],[1,2]);self.assertEqual(len(r.seal['epoch_max_sequence_tokens']),2)
        for e in (0,1):self.assertEqual(train.epoch_order(999,e),torch.randperm(999,generator=torch.Generator().manual_seed(1234+e)).tolist())
        with self.assertRaises(ValueError):epoch_views.select_view(r[0],2)
        for p,v in before.items():self.assertEqual(p.read_bytes(),v)
    def test_reset_preserves_every_model_value_objects_and_clears_all_moments_grads_rng_lr(self):
        f,idx,records,path,saved,w,ds=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        batch=data.collate([ds[0],ds[1]],self.tokenizer);update(w,batch,opt);optimization.set_lrs(opt,1,g)
        self.assertTrue(opt.state);snapshot=checkpoint.cpu_snapshot(w.state_dict());objects=[id(p) for p in w.parameters()]
        random.random();np.random.rand();torch.rand(3)
        with patch.object(train.dist,'get_rank',return_value=0):fresh=train.reset_for_formal(w,opt,g,torch.device('cpu'))
        self.assertFalse(fresh.state);equal(snapshot,w.state_dict());self.assertEqual(objects,[id(p) for p in w.parameters()])
        self.assertTrue(all(p.grad is None for p in w.parameters()))
        actual=(random.random(),float(np.random.rand()),torch.rand(3))
        random.seed(1234);np.random.seed(1234);torch.manual_seed(1234);equal(actual,(random.random(),float(np.random.rand()),torch.rand(3)))
        self.assertTrue(all(x['lr']==1e-6 for x in fresh.param_groups));update(w,batch,fresh)
        for n,p in w.named_parameters():
            if p.requires_grad:self.assertEqual(float(fresh.state[p]['step']),1)
    def test_independent_full_range_mesh_dynamic_repool_and_all_gradients_eager_sdpa(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        for backend in ('eager','sdpa'):
            native,_,_=base.native_bundle(self.text);recurrent.install(native.text_model.model,native.projector);w=model.TrainingModel(native)
            core=native.text_model.model.model;core.config._attn_implementation=backend
            with torch.no_grad():
                for r in core.routers.values():r.weight.normal_(0,.02)
                core.repool.fusion_scale.fill_(.2);core.repool.window_gate_scale.fill_(.3);core.repool.window_gate_bias.fill_(.1)
            x=torch.randn(1,56,16,requires_grad=True);raw=torch.randn(1,1500,384,requires_grad=True);mask=torch.ones(1,56,dtype=torch.long)
            valid=torch.arange(1500)[None]<63;avg=raw.reshape(1,50,30,384).mean(2);assign=torch.tensor([0]);positions=torch.arange(1,51)[None]
            regions=torch.full((1,56),-2,dtype=torch.long);regions[0,52:]=torch.tensor([-1,0,1,2])
            actual=core(inputs_embeds=x,attention_mask=mask,audio_raw=raw,audio_valid_frames=valid,audio_average=avg,audio_assignment=assign,audio_positions=positions,query_regions=regions).last_hidden_state
            pos=torch.arange(56);pid=pos[None];causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,cache_position=pos,past_key_values=None,position_ids=pid);rope=core.rotary_emb(x,pid)
            def blocks(h,indices):
                for i in indices:h=core.layers[i](h,attention_mask=causal,position_ids=pid,past_key_value=None,cache_position=pos,position_embeddings=rope)
                return h
            def route(n,q):return torch.softmax(torch.nn.functional.linear(q,core.routers[n].weight,core.routers[n].bias),-1)
            slots=[x]+[torch.zeros_like(x) for _ in range(4)]
            def write(v,r):return [s+v*r[:,:,i:i+1] for i,s in enumerate(slots)]
            def read(r):return sum(s*r[:,:,i:i+1] for i,s in enumerate(slots))
            pre=blocks(x,range(START-1));slots=write(pre,route('write_pre',pre));entry=read(route('read_pre',pre))
            first=blocks(entry,range(START-1,28));slots=write(first,route('write_0',entry));x2=read(route('read_0',entry))
            delta,_=original.independent_reference(core.repool,first,x2,raw,valid,avg,assign,positions,regions)
            second=blocks(x2+delta,range(START-1,28));slots=write(second,route('write_1',x2));coda=read(route('read_final',x2))
            expected=core.norm(blocks(coda,range(28,32)));torch.testing.assert_close(actual,expected,rtol=4e-5,atol=2e-6)
            params=[x,raw,*[p for p in core.parameters() if p.requires_grad]]
            ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True);ge=torch.autograd.grad(expected.square().mean(),params)
            for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=9e-4,atol=5e-6)
    def test_multisegment_raw_masks_audio_only_and_no_answer_feedback(self):
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        f,idx,records,path,saved,w,ds=self.fixture();core=w.audio_lm.text_model.model.model;core.audit_mode=True
        b=data.collate([ds[0],ds[1]],self.tokenizer)
        b['audio_features_batch']={k:torch.cat([v[:1],v],0) for k,v in b['audio_features_batch'].items()}
        b['audio_valid_samples']=torch.tensor([321,480000,9921]);b['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]=torch.tensor([0,0,1])
        w.audio_lm.audio_encoder.encoder.calls=0;x=frontend.prepare_inputs(w.audio_lm,b)
        self.assertEqual(w.audio_lm.audio_encoder.encoder.calls,1);self.assertEqual(x['audio_valid_frames'].sum(-1).tolist(),[2,1500,32])
        self.assertEqual(x['audio_positions'].tolist(),[list(range(1,51)),list(range(52,102)),list(range(1,51))])
        equal(x['audio_average'],x['audio_raw'].reshape(3,50,30,384).mean(2))
        with torch.no_grad():whole=w.audio_lm.text_model.model(**x).logits
        weights=core.repool.last_audit['weights'].clone();delta=core.last_audit['repool_delta'].clone();changed=dict(x,inputs_embeds=x['inputs_embeds'].clone())
        for i in range(2):
            selected=x['labels'][i]!=-100;changed['inputs_embeds'][i,selected]=torch.randn_like(changed['inputs_embeds'][i,selected])*20
        with torch.no_grad():future=w.audio_lm.text_model.model(**changed).logits
        equal(weights,core.repool.last_audit['weights']);equal(delta,core.last_audit['repool_delta'])
        support=torch.zeros_like(x['attention_mask'],dtype=torch.bool);support[x['audio_assignment'][:,None],x['audio_positions']]=True
        self.assertEqual(int(delta[~support].count_nonzero()),0)
        for i in range(2):
            start=int((x['labels'][i]!=-100).nonzero()[0]);torch.testing.assert_close(whole[i,:start],future[i,:start],rtol=2e-5,atol=2e-6)
    def test_real_bf16_noinit_construct_whisper_published_load_and_backward(self):
        import shutil
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        from samsone.models.text import lm as native_lm
        from samsone.models import projectors
        f=base.fixture(self.folder/'real-fixture',9);native,_,_=base.native_bundle(self.text)
        enc=WhisperAudioEncoder.__new__(WhisperAudioEncoder);torch.nn.Module.__init__(enc)
        enc.encoder=WhisperModel(WhisperConfig.from_pretrained(base.common.WHISPER_CONFIG_DIR,local_files_only=True)).encoder
        native.audio_encoder=AudioEncoderWithPooling(enc,FixedLengthAudioEmbeddingsPooler())
        cfg=copy.deepcopy(native.text_model.model.config);cfg.vocab_size=49152;cfg.torch_dtype=torch.bfloat16
        text=self.folder/'bf16-config';shutil.copytree(self.text,text);cfg.save_pretrained(text)
        path=self.folder/'real-published.ckpt';saved=published_fixture(self.text,path,native)
        real_lm=native_lm.HuggingFaceLM;real_projector=projectors.NonLinearProjector
        def make_lm(_path,*a,**kw):
            m=real_lm(str(text),*a,**kw);self.assertEqual(m.embedding_layer.weight.dtype,torch.bfloat16)
            with torch.no_grad():
                for p in m.parameters():p.fill_(float('nan'))
            return m
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR))
        with patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch.object(native_lm,'HuggingFaceLM',side_effect=make_lm),patch.object(projectors,'NonLinearProjector',side_effect=lambda incoming,outgoing,**kw:real_projector(incoming,16,**kw)):
            w,instance,audit=model.build(args,torch.device('cpu'))
        for n,v in saved['state_dict'].items():equal(v.float(),w.state_dict()[n])
        idx=data.build_index(f.output,self.text,self.folder/'real-cache');r=data.Records(idx);self.addCleanup(r.close)
        ds=data.AudioDataset(r,instance);loss=w(data.collate([ds[0]],self.tokenizer));loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for n,p in w.audio_lm.audio_encoder.named_parameters():self.assertIsNone(p.grad,n)
        for n,p in w.named_parameters():
            if p.requires_grad:self.assertIsNotNone(p.grad,n);self.assertTrue(bool(torch.isfinite(p.grad).all()))
    def test_prepare_checkpoint_and_formal_zero_receipt_full_state_validation(self):
        f,idx,r,path,saved,w,ds=self.fixture();g=contract.geometry(9,1,2,2);g['prepare_steps']=2;g['prepare_checkpoint_steps']=[1,2]
        binding=dict(recipe=contract.RECIPE,geometry=g);opt=optimization.build_optimizer(w,g);b=data.collate([ds[0]],self.tokenizer)
        for i in range(2):update(w,b,opt);optimization.set_lrs(opt,i+1,g,training_stage='prepare')
        states=[checkpoint.rng_state(torch.device('cpu'))];frozen=model.frozen_digest(w)
        value=checkpoint.payload(w,opt,binding,2,states,frozen,training_stage='prepare');self.assertEqual(checkpoint.validate(value,w,opt,binding),2)
        bad=copy.deepcopy(value);bad['scheduler']['next_lrs']=contract.lrs_at(2,g)
        with self.assertRaises(ValueError):checkpoint.validate(bad,w,opt,binding)
        bad=copy.deepcopy(value);bad['optimizer']['param_groups'][0]['lr']=contract.lr_at(2,g,'projector_decay')
        with self.assertRaises(ValueError):checkpoint.validate(bad,w,opt,binding)
        old=copy.deepcopy(value);old['contract']['recipe']['prepare_lr']=2e-6
        old['contract_sha256']=contract.digest(old['contract'])
        with self.assertRaises(ValueError):checkpoint.validate(old,w,opt,binding)
        outer=self.folder/'run';path=outer/'preparation/checkpoints/model--step-2.ckpt';checkpoint.save(path,value)
        digest=checkpoint.model_digest(w)
        with patch.object(train.dist,'get_rank',return_value=0):fresh=train.reset_for_formal(w,opt,g,torch.device('cpu'))
        w.preparation_receipt=dict(steps=2,checkpoint=str(path.resolve()),checkpoint_identity=contract.identity(path),model_sha256=digest,reset_seed=1234,optimizer_reset=True,rng_reset=True,data_cursor_reset=True)
        zero=checkpoint.payload(w,fresh,binding,0,[checkpoint.rng_state(torch.device('cpu'))],frozen)
        self.assertEqual(checkpoint.validate(zero,w,fresh,binding),0);checkpoint.verify_receipt(zero,outer,w,fresh,binding)
        zp=outer/'formal/checkpoints/model--step-0.ckpt';checkpoint.save(zp,zero);checkpoint.assert_latest(zp)
        with self.assertRaises(ValueError):checkpoint.assert_latest(path)
        for mutate in (lambda v:v.update(schema_version=505),lambda v:v['progress'].update(physical_updates=1),
                lambda v:v['preparation_receipt'].update(rng_reset=False),lambda v:v['scheduler']['next_lrs'].update(router=1e-4),
                lambda v:v['state_dict'].__setitem__(next(n for n in v['state_dict'] if '.repool.q.' in n),torch.zeros(1))):
            bad=copy.deepcopy(zero);mutate(bad)
            with self.assertRaises((ValueError,RuntimeError)):checkpoint.validate(bad,w,fresh,binding)
        bad=copy.deepcopy(zero);bad['preparation_receipt']['checkpoint_identity']['sha256']='0'*64
        with self.assertRaises(ValueError):checkpoint.verify_receipt(bad,outer,w,fresh,binding)
    def test_cpu_admission_published_source_fresh_prepare_and_bad_sha_rejected(self):
        f,idx,r,path,saved,w,ds=self.fixture()
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),output_root=self.folder/'admit',index_cache_root=self.folder/'cache',config_output=self.folder/'admit.json',resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(cfg['resume_stage'],'prepare');self.assertEqual(cfg['resume_step'],0);self.assertEqual(cfg['contract']['geometry']['epochs'],2)
        self.assertEqual(cfg['contract']['geometry']['prepare_steps'],214)
        native,_,_=base.native_bundle(self.text)
        with self.assertRaises(ValueError):initialization.load_checkpoint(native,path)
    def launch(self,cfg,stop=None):
        path=self.folder/f'cfg{time.time_ns()}.json';path.write_text(json.dumps(cfg),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        procs=[];streams=[]
        try:
            for rank in (0,1):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                procs.append(subprocess.Popen([sys.executable,'-B',str(ROOT/'tests/samsone356m_repool_range214_cpu_worker.py'),str(START),str(path),json.dumps(stop)],env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for p,(_,log) in zip(procs,streams):self.assertEqual(p.wait(timeout=300),0,log.read_text(encoding='utf-8',errors='replace')[-24000:])
        finally:
            for p in procs:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()
        for training_stage,folder in (('prepare','preparation'),('formal','formal')):
            metrics=Path(cfg['output_root'])/folder/'metrics.jsonl'
            if not metrics.exists():continue
            for line in metrics.read_text().splitlines():
                row=json.loads(line)
                self.assertEqual(row['lr_used'],contract.stage_lrs_at(row['step']-1,cfg['contract']['geometry'],training_stage))
                self.assertEqual(row['lr_next'],contract.stage_lrs_at(row['step'],cfg['contract']['geometry'],training_stage))
                if training_stage=='prepare':self.assertTrue(all(v==1e-6 for v in row['lr_used'].values()))
    def test_actual_gloo_prepare_reset_formal_and_six_resumes_including_atomic_boundary(self):
        f,idx,r,path,saved,w,ds=self.fixture(33);g=contract.geometry(33,2,4,4)
        g.update(prepare_steps=2,prepare_checkpoint_steps=[1,2],checkpoint_steps=[1,2,3,4],protected_checkpoint_steps=[1,2,3,4])
        seal=data.verify_index(idx);binding=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        cfg=dict(contract=binding,index_dir=str(idx),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,resume_stage='prepare',resume_step=0,loader_workers=2,stage_workers=2,test_source=str(path))
        self.launch(cfg);final=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stage,step in (('prepare',1),('prepare',2),('formal',0),('formal',1),('formal',2),('formal',3)):
            split=dict(cfg,output_root=str(self.folder/f'split-{stage}-{step}'));self.launch(split,[stage,step])
            cp=Path(split['output_root'])/('preparation' if stage=='prepare' else 'formal')/'checkpoints'/f'model--step-{step}.ckpt'
            split.update(resume_checkpoint=str(cp),resume_identity=contract.identity(cp),resume_stage=stage,resume_step=step);self.launch(split)
            actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,state in final['optimizer']['state'].items():
                for n,v in state.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
        root=Path(cfg['output_root']);prepared=torch.load(root/'preparation/checkpoints/model--step-2.ckpt',weights_only=True)
        zero=torch.load(root/'formal/checkpoints/model--step-0.ckpt',weights_only=True)
        equal(prepared['state_dict'],zero['state_dict']);self.assertFalse(zero['optimizer']['state'])
        self.assertTrue(all(float(s['step'])==4 for s in final['optimizer']['state'].values()))
        report=json.loads((root/'formal/training_report.json').read_text());self.assertEqual(report['physical_optimizer_updates'],6);self.assertEqual(report['optimizer_steps'],4)
        a=[json.loads(x) for x in (root/'preparation/metrics.jsonl').read_text().splitlines()]
        b=[json.loads(x) for x in (root/'formal/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([x['step'] for x in a],[1,2]);self.assertEqual([x['step'] for x in b],[1,2,3,4]);self.assertEqual([x['text_epoch'] for x in b],[1,1,2,2])
    def test_both_stage_probes_real_checkpoint_publish_reload_and_complete_restoration(self):
        f,idx,r,path,saved,w,ds=self.fixture();g=contract.geometry(9,1,2,2);g.update(prepare_steps=2,prepare_checkpoint_steps=[1,2])
        binding=dict(recipe=contract.RECIPE,geometry=g);opt=optimization.build_optimizer(w,g);outer=self.folder/'probe';outer.mkdir()
        def gather(states,state):states[0]=state
        def probe(stage):
            before=checkpoint.cpu_snapshot(dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))));epoch=ds.epoch
            with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None),patch.object(optimization.dist,'all_gather_object',side_effect=gather):
                result=smoke.node_smoke(LocalDDP(w),ds,self.tokenizer,g,torch.device('cpu'),collective,opt,0,contract=binding,checkpoint_root=outer,training_stage=stage)
            self.assertEqual(result['checkpoint_publish_reload'],'PASS');self.assertEqual(epoch,ds.epoch)
            equal(before,dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
        probe('prepare')
        b=data.collate([ds[0]],self.tokenizer)
        for i in range(2):update(w,b,opt);optimization.set_lrs(opt,i+1,g,training_stage='prepare')
        prepared=outer/'preparation/checkpoints/model--step-2.ckpt'
        checkpoint.save(prepared,checkpoint.payload(w,opt,binding,2,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(w),training_stage='prepare'))
        digest=checkpoint.model_digest(w)
        with patch.object(train.dist,'get_rank',return_value=0):opt=train.reset_for_formal(w,opt,g,torch.device('cpu'))
        w.preparation_receipt=dict(steps=2,checkpoint=str(prepared.resolve()),checkpoint_identity=contract.identity(prepared),model_sha256=digest,reset_seed=1234,optimizer_reset=True,rng_reset=True,data_cursor_reset=True)
        probe('formal');self.assertFalse(list(outer.glob('.checkpoint-probe-*')))
    def test_actual_wrapper_preview_cpu_failure_zero_submit_one_submit_and_owned_cleanup(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        result=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/range with spaces'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for word in (f'L{START}-28x2',f'logical{61-START}','prepare=214_actual_updates_original_E1_constant_all_groups_LR1e-6','formal_epochs2','no_E3_E4','final_step4264',contract.DEFAULT_CHECKPOINT,'stage_all_before_training','output_root=/tmp/range with spaces'):self.assertIn(word,result.stdout)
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
        import test_samsone356m_mesh_core_range as inherited
        folder=self.folder;self.folder=folder/'cleanup';self.folder.mkdir()
        with patch.object(inherited,'contract',contract,create=True),patch.object(inherited,'PACKAGE',NAME,create=True):
            inherited.Tests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)
