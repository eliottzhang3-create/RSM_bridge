"""Real tiny32/tokenizer/WAV/Gloo tests; explicit mock Whisper/features only."""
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
from samsone_stage1 import common
common.offline();common.vendor()
from build_samsone356m_acoustic_qnorm import NAME,PACKAGE,PARENT,SCHEMA,PREFIX
from test_samsone356m_s2_full_finetune import tiny_bundle as old_native,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture

for _name in ('contract','model','recurrent','data','optimization','checkpoint','preflight','train','smoke','staging','acoustic','frontend'):
    globals()[_name]=importlib.import_module(NAME+'.'+_name)
ROOT=Path(__file__).resolve().parents[1]


class RawEncoder(torch.nn.Module):
    def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(384));self.calls=0
    def forward(self,features):
        self.calls+=1;x=features['input_features']*self.weight
        return x,torch.ones(x.shape[:2],device=x.device)


class Features:
    def __call__(self,wave,mask):
        t=torch.linspace(-1,1,1500)[:,None];c=torch.linspace(-.5,.5,384)[None,:]
        return {'input_features':(wave.mean()+.1+t*c+torch.sin(t*7+c)).unsqueeze(0)}


def native_bundle(text):
    from samsone.models.audio.encoders import AudioEncoderWithPooling
    from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
    native,instance,audit=old_native(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    native.audio_encoder=AudioEncoderWithPooling(RawEncoder(),FixedLengthAudioEmbeddingsPooler())
    instance.feature_extractor=Features()
    return native,instance,audit


def tiny_bundle(text):
    native,instance,audit=native_bundle(text);recurrent.install(native.text_model.model)
    return model.TrainingModel(native),instance,audit


def published_fixture(text,path):
    native,_,_=native_bundle(text)
    state={'audio_lm.'+n:v.bfloat16() if v.is_floating_point() else v for n,v in native.state_dict().items()}
    torch.save({'state_dict':state,'optimizer':{'unrestored_fixture':True}},path)
    return state


def constructor(args,**kw):
    from samsone_stage1.runtime import load_checkpoint
    native,instance,audit=native_bundle(args.text_model_dir);load_checkpoint(native,args.checkpoint)
    return instance,dict(audit,checkpoint_sha256=contract.identity(args.checkpoint)['sha256'])


def build_fixture_bundle(text,path):
    init=importlib.import_module(NAME+'.initialization')
    with patch.object(init,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
        return model.build(SimpleNamespace(checkpoint=path,text_model_dir=str(text)),torch.device('cpu'))


def fixture(folder,rows=9):
    from test_samsone_s2_data_prepare import Fixture
    from test_mizar_s3_data_prepare import wav
    Path(folder).mkdir(parents=True,exist_ok=True);f=Fixture(folder)
    # Build real multi-bin waveforms before sealing. A 25ms fixture has just
    # one acoustic bin, where softmax Q/K gradients must remain zero forever.
    wav(f.mcqwav,rate=32000,channels=1,frames=16000)
    wav(f.avwav,rate=8000,channels=2,frames=6400)
    f.rows=f.rows[:2]
    for i in range(rows-2):
        row=copy.deepcopy(f.rows[0]);row.update(sample_key=f'extra-{i}',id=f'extra-{i}');f.rows.append(row)
    f.save();f.run();f.filtered=f.output;return f


def update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)


def retrieval_reference(module,h,f,mask,options):
    delta=torch.zeros_like(h)
    for b in range(h.shape[0]):
        x=h[b,options[b]];audio=f[b,mask[b]]
        n=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*module.query_norm.weight
        q=torch.nn.functional.linear(n,module.q.weight).reshape(-1,4,32)
        k=torch.nn.functional.linear(audio,module.k.weight).reshape(-1,4,32)
        v=torch.nn.functional.linear(audio,module.v.weight).reshape(-1,4,32)
        heads=[]
        for i in range(4):heads.append(torch.softmax(q[:,i]@k[:,i].T/(32**.5),-1)@v[:,i])
        delta[b,options[b]]=torch.nn.functional.linear(torch.cat(heads,-1),module.o.weight)
    return delta


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-aqn-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
    def make_data(self,rows=9):
        f=fixture(self.folder/'fixture',rows);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        wrapped,instance,_=tiny_bundle(self.text);dataset=data.AudioDataset(records,instance)
        return f,index,records,wrapped,dataset
    def batch(self):
        f,index,records,wrapped,dataset=self.make_data()
        return wrapped,data.collate([dataset[0],dataset[1]],self.tokenizer)

    def test_production345024_parameters_initialization_and_seven_groups(self):
        m=acoustic.AcousticRetrieval(960)
        self.assertEqual(sum(p.numel() for p in m.parameters()),345024)
        self.assertTrue(torch.equal(m.query_norm.weight,torch.ones(960)))
        self.assertEqual(int(m.o.weight.count_nonzero()),0)
        self.assertTrue(all(int(layer.weight.count_nonzero())>0 for layer in (m.q,m.k,m.v)))
        self.assertEqual(len(list(m.parameters())),5)
        wrapped,_=self.batch();g=contract.geometry(272824);opt=optimization.build_optimizer(wrapped,g)
        self.assertEqual(len(opt.param_groups),7);self.assertFalse(opt.state)
        names={id(p):n for n,p in wrapped.named_parameters()}
        for group in opt.param_groups:
            self.assertEqual(group['lr'],1e-6)
            if group['role']=='acoustic_no_decay':
                self.assertEqual(group['weight_decay'],0.);self.assertEqual(len(group['params']),1)
                self.assertTrue(names[id(group['params'][0])].endswith('acoustic.query_norm.weight'))
            if group['role']=='acoustic_decay':self.assertEqual(group['weight_decay'],.01);self.assertEqual(len(group['params']),4)
        parent=importlib.import_module(PARENT.name+'.contract')
        self.assertEqual(contract.RECIPE['added_parameters'],373854)
        for i in range(4265):
            for role in parent.PEAKS:self.assertEqual(contract.lr_at(i,g,role),parent.lr_at(i,g,role))
        for role in ('acoustic_decay','acoustic_no_decay'):
            self.assertEqual(contract.lr_at(213,g,role),2e-4);self.assertAlmostEqual(contract.lr_at(4263,g,role),2e-5)
        for epoch in range(2):self.assertEqual(train.epoch_order(273,epoch),importlib.import_module(PARENT.name+'.train').epoch_order(273,epoch))

    def test_pooling_true_lengths_partial_bins_and_ordered_multi_audio(self):
        raw=torch.arange(1500,dtype=torch.float32)[None,:,None].expand(8,1500,384).clone()
        lengths=torch.tensor([1,319,320,321,3199,3200,3201,480000])
        high,mask=acoustic.pool_acoustic(raw,lengths)
        for b,n in enumerate(lengths.tolist()):
            frames=(n+319)//320;self.assertEqual(int(mask[b].sum()),(frames+9)//10)
            for k in range(150):
                part=raw[b,k*10:min((k+1)*10,frames)]
                expected=part.mean(0) if len(part) else torch.zeros(384)
                self.assertTrue(torch.equal(high[b,k],expected))
        packed,valid=acoustic.pack_segments(high,mask,torch.tensor([0,1,0,2,1,2,2,0]),3)
        self.assertTrue(torch.equal(packed[0,:450],high[[0,2,7]].reshape(450,384)))
        self.assertTrue(torch.equal(valid[1,:300],mask[[1,4]].reshape(300)))
        for bad in (torch.tensor([0]*8),torch.tensor([480001]*8)):
            with self.assertRaises(ValueError):acoustic.pool_acoustic(raw,bad)

    def test_query_rmsnorm_attention_independent_equations_full_gradients_and_mask(self):
        m=acoustic.AcousticRetrieval(16)
        with torch.no_grad():m.o.weight.normal_(0,.03);m.query_norm.weight.uniform_(.7,1.3)
        h=torch.randn(2,7,16,requires_grad=True);f=torch.randn(2,150,384,requires_grad=True)
        mask=torch.arange(150)[None,:]<torch.tensor([4,11])[:,None]
        options=torch.tensor([[0,1,1,0,1,0,0],[0,0,1,1,0,1,0]],dtype=torch.bool)
        actual=m(h,f,mask,options);expected=retrieval_reference(m,h,f,mask,options)
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-6)
        params=[h,f,*m.parameters()]
        ga=torch.autograd.grad(actual.square().sum(),params,retain_graph=True)
        ge=torch.autograd.grad(expected.square().sum(),params)
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=2e-4,atol=2e-6)
        altered=f.detach().clone();altered[~mask]=1e5
        torch.testing.assert_close(m(h,altered,mask,options),actual,rtol=0,atol=0)
        self.assertEqual(int(actual[~options].count_nonzero()),0)

    def test_zero_output_gradient_staging_and_empty_query_graph(self):
        m=acoustic.AcousticRetrieval(16);h=torch.randn(1,5,16);f=torch.randn(1,150,384)
        mask=torch.ones(1,150,dtype=torch.bool);q=torch.tensor([[0,1,1,0,0]],dtype=torch.bool)
        delta=m(h,f,mask,q);self.assertEqual(int(delta.count_nonzero()),0)
        (delta*torch.randn_like(delta)).sum().backward()
        self.assertGreater(float(m.o.weight.grad.abs().sum()),0.)
        for n,p in m.named_parameters():
            if n!='o.weight':self.assertIsNotNone(p.grad);self.assertEqual(int(p.grad.count_nonzero()),0)
        m.zero_grad();m(h,f,mask,torch.zeros_like(q)).sum().backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_single_valid_acoustic_position_correctly_has_zero_q_k_gradients(self):
        m=acoustic.AcousticRetrieval(16)
        with torch.no_grad():m.o.weight.normal_(0,.02)
        h=torch.randn(1,5,16);f=torch.randn(1,150,384);mask=torch.zeros(1,150,dtype=torch.bool);mask[:,0]=True
        m(h,f,mask,torch.ones(1,5,dtype=torch.bool)).square().sum().backward()
        self.assertEqual(int(m.q.weight.grad.count_nonzero()),0);self.assertEqual(int(m.k.weight.grad.count_nonzero()),0)
        self.assertEqual(int(m.query_norm.weight.grad.count_nonzero()),0)
        self.assertGreater(float(m.v.weight.grad.abs().sum()),0.)

    def test_multi_audio_frontend_order_segment_masks_prefix_and_sample_isolation(self):
        wrapped,b=self.batch();native=wrapped.audio_lm
        multi={**b,'audio_features_batch':{k:torch.cat([v[:1],v[1:2],v[:1]],0) for k,v in b['audio_features_batch'].items()},
            'audio_valid_samples':torch.cat([b['audio_valid_samples'][:1],b['audio_valid_samples'][1:2],b['audio_valid_samples'][:1]]),
            'metadata_batch':{next(iter(b['metadata_batch'])):torch.tensor([0,0,1])}}
        native.audio_encoder.encoder.calls=0
        prepared=frontend.prepare_inputs(native,multi);self.assertEqual(native.audio_encoder.encoder.calls,1)
        self.assertEqual(prepared['acoustic_features'].shape,(2,300,384))
        self.assertFalse(bool(prepared['acoustic_mask'][1,150:].any()))
        self.assertFalse(bool(prepared['option_mask'][0,:103].any()));self.assertFalse(bool(prepared['option_mask'][1,:52].any()))
        with torch.no_grad():native.text_model.model.model.acoustic.o.weight.normal_(0,.02)
        original=native.text_model.model(**prepared).logits
        changed={**multi,'audio_features_batch':{k:v.clone() for k,v in multi['audio_features_batch'].items()}}
        changed['audio_features_batch']['input_features'][2]+=4
        other=native.text_model.model(**frontend.prepare_inputs(native,changed)).logits
        torch.testing.assert_close(original[0],other[0],rtol=0,atol=0)
        self.assertGreater(float((original[1]-other[1]).detach().abs().sum()),0.)

    def test_real_whisper_tiny_architecture_single_encode_unchanged50_masked150(self):
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        from samsone.data.preprocessing.audio.feature_extractors import WhisperFeatureExtractor
        f,index,records,wrapped,dataset=self.make_data()
        config=WhisperConfig.from_pretrained(common.WHISPER_CONFIG_DIR,local_files_only=True)
        config._attn_implementation='sdpa'
        encoder=WhisperAudioEncoder.__new__(WhisperAudioEncoder);torch.nn.Module.__init__(encoder)
        encoder.encoder=WhisperModel(config).encoder
        native=wrapped.audio_lm;native.audio_encoder=AudioEncoderWithPooling(encoder,FixedLengthAudioEmbeddingsPooler())
        wrapped=model.TrainingModel(native)
        dataset.instance.feature_extractor=WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR),sample_rate=16000)
        b=data.collate([dataset[0]],self.tokenizer);observed=[]
        handle=encoder.register_forward_hook(lambda m,a,out:observed.append(out[0].detach().clone()))
        try:prepared=frontend.prepare_inputs(native,b)
        finally:handle.remove()
        self.assertEqual(len(observed),1);self.assertEqual(observed[0].shape,(1,1500,384))
        self.assertEqual(len(encoder.encoder.layers),4)
        self.assertEqual(prepared['acoustic_features'].shape,(1,150,384))
        self.assertEqual(int(prepared['acoustic_mask'].sum()),3)
        fifty,mask=native.audio_encoder.pooler(observed[0],torch.ones(1,1500))
        projected,_=native.projector(fifty,mask)
        torch.testing.assert_close(prepared['inputs_embeds'][:,1:51],projected,rtol=0,atol=0)
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        self.assertTrue(bool(torch.isfinite(native.text_model.model(**prepared).loss)))

    def test_text_views_match_parent_and_spans_exclude_answers_and_preserve_manifest(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f,index,records,wrapped,dataset=self.make_data()
        parent=importlib.import_module(PARENT.name+'.data')
        original=parent.Records(parent.build_index(f.output,self.text,self.folder/'oldcache'));self.addCleanup(original.close)
        for i in range(len(records)):
            for item,old in ((records[i],original[i]),(records[i]['epoch2'],original[i]['epoch2'])):
                view={k:v for k,v in item.items() if k not in ('option_ids','epoch2')}
                oldview={k:v for k,v in old.items() if k!='epoch2'}
                self.assertEqual(view,oldview)
                self.assertEqual(len(item['option_ids']),len(item['post']))
                self.assertFalse(any(x>=0 and r for x,r in zip(item['option_ids'],item['response'])))
                self.assertEqual(set(item['option_ids'])-{-1},{0,1,2,3})
        self.assertEqual((index/'permutation_plan.jsonl').read_bytes(),(original.root/'permutation_plan.jsonl').read_bytes())
        self.assertEqual(records.seal['permutation_audit'],original.seal['permutation_audit'])
        self.assertEqual(records.seal['staging'],original.seal['staging'])
        row=next(iter(iter_rows(f.output/'train.json')))
        row['answer']='b) '+row['choices'][1]
        a=data.encode_record(row,data.text_dataset(self.tokenizer))
        oldmask=records[0]['option_ids'];n=records[0]['response'].index(1)
        self.assertEqual(a['option_ids'][:n],oldmask[:n])
        before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        self.assertEqual(data.build_index(f.output,self.text,self.folder/'cache'),index)
        for p,v in before.items():self.assertEqual(p.read_bytes(),v)
        for epoch in (0,1):
            dataset.set_epoch(epoch);b=data.collate([dataset[0]],self.tokenizer)
            self.assertFalse(bool((b['post_option_mask_batch']&b['response_mask_batch'].bool()).any()))

    def test_prompt_span_whitespace_unicode_nested_markers_and_duplicate_choices(self):
        row=dict(sample_key='special',source_dataset='fixture',question='WHAT   sound? a) is part of question',
            choices=['same a) text','same a) text','café ---- ###','noise'])
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        row['input']='  '+row['input'].replace('   ','     ')+'  '
        row['answer']='a) '+row['choices'][0]
        value=data.encode_record(row,data.text_dataset(self.tokenizer))
        self.assertEqual(set(value['option_ids'])-{-1},{0,1,2,3})
        start=value['response'].index(1);self.assertTrue(all(i==-1 for i in value['option_ids'][start:]))
        self.assertTrue(any(i==-1 for i in value['option_ids'][:start]))

    def test_long_full_answer_above500_and_context8192_no_truncation(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=fixture(self.folder/'fixture',9);row=next(iter(iter_rows(f.output/'train.json')))
        row['choices'][0]='a train is moving. '*160;row['gold_choice']=row['choices'][0];row['answer']='a) '+row['gold_choice']
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        encoded=data.encode_record(row,data.text_dataset(self.tokenizer))
        self.assertGreater(len(encoded['post'])+52,500)
        self.assertEqual(encoded['post'][-1],0);self.assertEqual(encoded['response'][-1],1)
        row['input']='word '*9000
        with self.assertRaisesRegex(ValueError,'no truncation'):data.encode_record(row,data.text_dataset(self.tokenizer))

    def test_one_encoder_native50_parity_zero_branch_logits_loss_and_common_gradients(self):
        wrapped,b=self.batch()
        oldmodel=importlib.import_module(PARENT.name+'.model');oldrec=importlib.import_module(PARENT.name+'.recurrent')
        native,_,_=native_bundle(self.text);oldrec.install(native.text_model.model);reference=oldmodel.TrainingModel(native)
        oldbatch={k:v for k,v in b.items() if k not in ('audio_valid_samples','post_option_mask_batch')}
        captures={};handles=[]
        for key,w in (('new',wrapped),('old',reference)):
            def hook(_m,_a,out,key=key):captures[key]=out.logits
            handles.append(w.audio_lm.text_model.model.register_forward_hook(hook))
        try:actual=wrapped(b);expected=reference(oldbatch)
        finally:
            for h in handles:h.remove()
        self.assertEqual(wrapped.audio_lm.audio_encoder.encoder.calls,1)
        torch.testing.assert_close(captures['new'],captures['old'],rtol=0,atol=0)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        actual.backward();expected.backward()
        oldparams=dict(reference.named_parameters())
        for name,p in wrapped.named_parameters():
            if '.acoustic.' in name:continue
            q=oldparams[name]
            if p.grad is not None:self.assertTrue(torch.equal(p.grad,q.grad),name)
        audit=model.gradient_audit(wrapped,detailed=True)
        self.assertGreater(audit['acoustic_roles']['o'],0.)
        for n in ('q','k','v','query_norm'):self.assertEqual(audit['acoustic_roles'][n],0.)
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))

    def test_injection_queries_trace_and_future_causality_with_nonzero_output(self):
        wrapped,b=self.batch();core=wrapped.audio_lm.text_model.model.model;core.audit_mode=True
        with torch.no_grad():core.acoustic.o.weight.normal_(0,.02)
        inputs=frontend.prepare_inputs(wrapped.audio_lm,b)
        captured=[]
        handle=core.acoustic.query_norm.register_forward_pre_hook(lambda m,a:captured.append(a[0].detach().clone()))
        try:output=wrapped.audio_lm.text_model.model(**inputs)
        finally:handle.remove()
        a=core.last_audit;options=inputs['option_mask']
        for i,query in enumerate(captured):self.assertTrue(torch.equal(query,a['core0_output'][i,options[i]]))
        torch.testing.assert_close(a['core1_injected_input'],a['core1_input']+a['acoustic_delta'],rtol=0,atol=0)
        self.assertEqual(int(a['acoustic_delta'][~options].count_nonzero()),0)
        self.assertTrue(torch.equal(a['write_1_query'],a['core1_input']))
        self.assertTrue(torch.equal(a['read_final_query'],a['core1_input']))
        self.assertGreater(float(a['acoustic_delta'].abs().sum()),0.)
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        cutoff=int(options[0].nonzero()[len(options[0].nonzero())//2])
        altered={**inputs,'inputs_embeds':inputs['inputs_embeds'].clone()}
        altered['inputs_embeds'][0,cutoff:]=torch.randn_like(altered['inputs_embeds'][0,cutoff:])
        future=wrapped.audio_lm.text_model.model(**altered).logits
        torch.testing.assert_close(future[0,:cutoff],output.logits[0,:cutoff],rtol=1e-4,atol=1e-5)
        report=model.source_probe(wrapped,b);self.assertEqual(report['prefix_logits_and_future_causality'],'PASS')
        bad={**b,'post_option_mask_batch':b['post_option_mask_batch']|b['response_mask_batch'].bool()}
        with self.assertRaises(ValueError):wrapped(bad)

    def test_independent_full_mesh_equations_and_all_gradients_eager_sdpa(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        for implementation in ('eager','sdpa'):
            wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
            core.config._attn_implementation=implementation
            with torch.no_grad():
                core.acoustic.o.weight.normal_(0,.03)
                for r in core.routers.values():r.weight.normal_(0,.03)
            x=torch.randn(2,7,16,requires_grad=True);f=torch.randn(2,150,384,requires_grad=True)
            mask=torch.tensor([[1]*7,[1]*5+[0]*2]);amask=torch.arange(150)[None,:]<torch.tensor([7,13])[:,None]
            options=torch.tensor([[0,1,1,0,1,0,0],[0,1,0,1,0,0,0]],dtype=torch.bool)
            actual=core(inputs_embeds=x,attention_mask=mask,acoustic_features=f,acoustic_mask=amask,option_mask=options).last_hidden_state
            positions=torch.arange(7);pos=positions[None,:];valid=mask[:,:,None]
            causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,cache_position=positions,past_key_values=None,position_ids=pos)
            rope=core.rotary_emb(x,pos)
            def blocks(h,indices):
                for i in indices:h=core.layers[i](h,attention_mask=causal,position_ids=pos,past_key_value=None,cache_position=positions,position_embeddings=rope)*valid
                return h
            def route(name,q):return torch.softmax(torch.nn.functional.linear(q,core.routers[name].weight,core.routers[name].bias),-1)
            slots=[x*valid]+[torch.zeros_like(x) for _ in range(4)]
            def write(v,w):return [s+v*w[:,:,i:i+1] for i,s in enumerate(slots)]
            def read(w):return sum(s*w[:,:,i:i+1] for i,s in enumerate(slots))*valid
            pre=blocks(x*valid,range(13));slots=write(pre,route('write_pre',pre));entry=read(route('read_pre',pre))
            v1=blocks(entry,range(13,28));slots=write(v1,route('write_0',entry));x2=read(route('read_0',entry))
            delta=retrieval_reference(core.acoustic,v1,f,amask,options)
            v2=blocks(x2+delta,range(13,28));slots=write(v2,route('write_1',x2));coda=read(route('read_final',x2))
            expected=core.norm(blocks(coda,range(28,32)))*valid
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-6)
            params=[x,f,*[p for p in core.parameters() if p.requires_grad]]
            ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True)
            ge=torch.autograd.grad(expected.square().mean(),params)
            for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=5e-4,atol=2e-6)

    def test_published_strict_complete_transfer_and_seven_group_checkpoint_rejection(self):
        path=self.folder/'published.ckpt';state=published_fixture(self.text,path)
        wrapped,_,audit=build_fixture_bundle(self.text,path)
        for name,value in state.items():self.assertTrue(torch.equal(value.float(),wrapped.state_dict()[name]),name)
        opt=optimization.build_optimizer(wrapped,contract.geometry(100,1,1,2));self.assertFalse(opt.state)
        self.assertEqual(audit['acoustic_added_parameters'],102416)
        f,index,records,unused,dataset=self.make_data()
        b=data.collate([dataset[0]],self.tokenizer);g=contract.geometry(100,1,1,2)
        update(wrapped,[b],[True],opt);optimization.set_lrs(opt,1,g)
        bind={'recipe':copy.deepcopy(contract.RECIPE),'geometry':g}
        saved=checkpoint.payload(wrapped,opt,bind,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,bind),1)
        for mutate in (lambda v:v.update(schema_version=495),lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.acoustic.' in n)),
            lambda v:v['optimizer']['param_groups'].pop(),lambda v:v['scheduler']['next_lrs'].update(acoustic_decay=1.)):
            bad=copy.deepcopy(saved);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,bind)
        old=importlib.import_module(PARENT.name+'.checkpoint')
        with self.assertRaises(ValueError):old.validate(saved,wrapped,opt,bind)

    def test_actual_cpu_admission_no_audio_scan_and_hash_rejection(self):
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder/'fixture',9);path=self.folder/'published.ckpt';published_fixture(self.text,path)
        init=importlib.import_module(NAME+'.initialization')
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'out',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(init,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch.object(AudioAuditor,'stat',side_effect=AssertionError('no audio stat')),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no CPU decode')):
            config=preflight.prepare(args)
        self.assertEqual(config['contract']['recipe']['acoustic']['parameters'],345024)
        self.assertEqual(config['resume_step'],0)
        with self.assertRaisesRegex(ValueError,'SHA256'):model.build(args,torch.device('cpu'))

    def test_independent_microbatch_mean_ce_update_and_frozen_state(self):
        f,index,records,wrapped,dataset=self.make_data();reference=copy.deepcopy(wrapped)
        a=data.collate([dataset[0]],self.tokenizer);b=data.collate([dataset[1]],self.tokenizer)
        g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g);refopt=optimization.build_optimizer(reference,g)
        objective=(reference(a)+reference(b))/2;objective.backward()
        torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.);refopt.step()
        frozen=model.frozen_digest(wrapped);actual,_,_=update(wrapped,[a,b],[True,True],opt)
        self.assertAlmostEqual(actual,float(objective.detach()),places=5)
        self.assertEqual(frozen,model.frozen_digest(wrapped))
        for name,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[name],rtol=2e-5,atol=2e-7,msg=name)

    def test_actual_bash_cpu_failure_zero_submit_and_single_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((PACKAGE.parent/('run_'+NAME+'_3090.sh')).read_bytes())
        preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        for value in ('schema=496','physical32 logical47','params373854 acoustic345024 heads4x32 queryRMSNorm outputZero native50 acoustic150','acoustic2e-4 seven_named_groups'):
            self.assertIn(value,preview.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True);conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt';env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        args=capture.read_text().splitlines();self.assertEqual(args.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(args[args.index(key)+1],value)

    def test_actual_gpu_wrapper_failure_cleans_owned_staging(self):
        import test_samsone356m_mesh_core_range as parent_tests
        with patch.object(parent_tests,'contract',contract,create=True),patch.object(parent_tests,'PACKAGE',NAME,create=True):
            parent_tests.Tests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)

    def test_longest_smoke_restore_and_learned_new_module_moments(self):
        f,index,records,wrapped,dataset=self.make_data();g=contract.geometry(100,1,1,4)
        state={n:v.clone() for n,v in wrapped.state_dict().items()};rng=torch.get_rng_state().clone();epoch=dataset.epoch
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
            result=smoke.node_smoke(LocalDDP(wrapped),dataset,self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(result['state_rng_restored']);self.assertEqual(dataset.epoch,epoch);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name,value in state.items():self.assertTrue(torch.equal(value,wrapped.state_dict()[name]))
        opt=optimization.build_optimizer(wrapped,g);b=data.collate([dataset[0]],self.tokenizer)
        update(wrapped,[b],[True],opt);update(wrapped,[b],[True],opt)
        audit=model.gradient_audit(wrapped,detailed=True)
        self.assertTrue(all(v>0 for v in audit['acoustic_roles'].values()),audit)
        self.assertTrue(bool(wrapped.audio_lm.text_model.model.model.acoustic.o.weight.ne(0).any()))

    def launch(self,config,stop=None):
        path=self.folder/'config.json';path.write_text(json.dumps(config),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),
            'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_acoustic_qnorm_cpu_worker.py'),str(path)]
                if stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-20000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()

    def test_real_two_rank_two_epoch_trainer_seven_group_mid_epoch_and_boundary_resume(self):
        f=fixture(self.folder/'fixture',33);index=data.build_index(f.output,self.text,self.folder/'cache');seal=data.verify_index(index)
        source=self.folder/'published.ckpt';published_fixture(self.text,source);g=contract.geometry(33,2,4,4)
        bind=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],
            dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=bind,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),
            resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,test_published_checkpoint=str(source))
        self.launch(config);final=torch.load(Path(config['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        self.assertEqual(len(final['optimizer']['param_groups']),7)
        self.assertTrue(any(v.ne(0).any() for n,v in final['state_dict'].items() if n.endswith('.acoustic.o.weight')))
        for stop in (1,2):
            split=dict(config,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            checkpoint_path=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(checkpoint_path),resume_step=stop,resume_identity=contract.identity(checkpoint_path));self.launch(split)
            run=Path(split['output_root'])/'formal';report=json.loads((run/'training_report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['total_training_rows'],66);self.assertTrue(report['complete_all_epochs_coverage'])
            actual=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
            for name,value in final['state_dict'].items():torch.testing.assert_close(value,actual['state_dict'][name],rtol=1e-5,atol=1e-8,msg=name)
            for key,state in final['optimizer']['state'].items():
                for name,value in state.items():torch.testing.assert_close(value,actual['optimizer']['state'][key][name],rtol=1e-5,atol=1e-8)

    def test_raw_staging_owner_and_private_prefix(self):
        from pathlib import PurePosixPath
        class SafePath(PurePosixPath):
            def is_symlink(self):return False
            def resolve(self):return self
        with patch.object(staging,'Path',SafePath):
            own='/dev/shm/'+PREFIX+'owned';self.assertEqual(str(staging.validate_root(own)),own)
            with self.assertRaises(ValueError):staging.validate_root('/dev/shm/samsone356m_mesh_l14_28_epoch2_s2_old')
        f,index,records,wrapped,dataset=self.make_data();root=self.folder/'stage'
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(staging,'remaining_memory',return_value=None):
            stage=staging.Stager(records,root,'owner',2);stage.thread.join();stage.close();self.assertTrue(stage.complete);self.assertIsNone(stage.error)
            for path in stage.entries:self.assertEqual(Path(path).read_bytes(),(root/staging.local_name(path)).read_bytes())
            shared=dataset[0][1];dataset.stage_root=root;dataset.local=True;local=dataset[0][1]
            for key in shared:self.assertTrue(torch.equal(shared[key],local[key]))
            with self.assertRaises(ValueError):staging.cleanup(root,'wrong')
            staging.cleanup(root,'owner')
