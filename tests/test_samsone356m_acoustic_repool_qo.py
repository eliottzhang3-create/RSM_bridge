"""Independent local30 equations, trained-source copy, prompt-only feedback and resume."""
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
import test_samsone356m_acoustic_loop2_lora4 as parent
from build_samsone356m_acoustic_repool_qo import ROOT,NAME,PACKAGE,DELIVERY,WRAPPER,PARENT,SOURCE

base=parent.base
LocalDDP=parent.LocalDDP
collective=parent.collective
equal=parent.equal
source_fixture=parent.source_fixture
source_d=parent.source_d
source_r=parent.source_r
source_m=parent.source_m
for n in ('contract','model','recurrent','repool','frontend','data','query_spans','epoch_views','optimization','checkpoint','preflight','train','smoke','staging','initialization'):
    globals()[n]=importlib.import_module(NAME+'.'+n)


def constructor(args,**kwargs):
    native,instance,audit=base.native_bundle(args.text_model_dir)
    audit.update(initialization.load_checkpoint(native,args.checkpoint))
    return instance,audit


def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor):
        return model.build(SimpleNamespace(text_model_dir=str(text),checkpoint=path),torch.device('cpu'))


def tiny_bundle(text):
    native,instance,audit=base.native_bundle(text)
    recurrent.install(native.text_model.model,native.projector)
    return model.TrainingModel(native),instance,audit


def update(w,b,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(w),[b],[True],opt,next(w.parameters()).device,collective=collective,detailed=True)


def projector_reference(p,x):
    y=torch.nn.functional.linear(x,p.linear1.weight)
    y=y+torch.nn.functional.linear(torch.nn.functional.gelu(y),p.linear2.weight)
    return torch.nn.functional.layer_norm(y,(y.shape[-1],),p.layer_norm.weight,p.layer_norm.bias,p.layer_norm.eps)


def independent_reference(m,core1,entry,raw,valid_frames,average,assignment,positions,regions):
    """Dense per-head math, explicit region means and per-window weighted sums."""
    results=[];all_weights=[]
    for seg in range(raw.shape[0]):
        b=int(assignment[seg]);idx=(regions[b]>=-1).nonzero(as_tuple=True)[0]
        valid=valid_frames[seg].reshape(50,30);count=valid.sum(-1)
        if idx.numel():
            x=core1[b,idx];x=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*m.query_norm.weight
            q=torch.nn.functional.linear(x,m.q.weight).reshape(-1,4,32)
            k=torch.nn.functional.linear(raw[seg],m.k.weight).reshape(1500,4,32)
            probs=[]
            for h in range(4):
                score=(q[:,h]@k[:,h].T/math.sqrt(32)).reshape(-1,50,30)
                score=score.masked_fill(~valid[None],-1e30)
                probs.append(torch.softmax(score,-1)*valid[None])
            dense=torch.stack(probs).mean(0)
            question=dense[regions[b,idx]==-1].mean(0) if bool((regions[b,idx]==-1).any()) else None
            options=[dense[regions[b,idx]==c].mean(0) for c in sorted(set(regions[b,idx].tolist())) if c>=0]
            choices=torch.stack(options).mean(0) if options else None
            weights=(question+choices)/2 if question is not None and choices is not None else question if question is not None else choices
            if m.force_uniform:weights=valid/count.clamp_min(1)[:,None]
        else:weights=raw.new_zeros(50,30)
        c=[]
        for j in range(50):
            if not int(count[j]) or not idx.numel():c.append(average[seg,j]);continue
            block=raw[seg,30*j:30*j+30]
            observed=block[valid[j]].mean(0)
            attentive=(weights[j,:,None]*block).sum(0)
            c.append(average[seg,j]+(count[j]/30)*(attentive-observed))
        c=torch.stack(c)
        difference=projector_reference(m.projector2,c)-projector_reference(m.projector2,average[seg])
        results.append(torch.sigmoid(m.gamma_logit)*difference);all_weights.append(weights)
    delta=torch.zeros_like(core1)
    for seg,value in enumerate(results):delta[int(assignment[seg]),positions[seg]]=value
    return delta,torch.stack(all_weights)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-repool-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=base.tokenizer_files(self.text)
    def fixture(self,rows=9):
        f=base.fixture(self.folder/'fixture',rows);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        path=self.folder/'source.ckpt';source=source_fixture(self.text,path,f.output)
        w,instance,audit=build_fixture_bundle(self.text,path);dataset=data.AudioDataset(records,instance)
        return f,index,records,path,source,w,dataset
    def math_context(self):
        from samsone.models.projectors import NonLinearProjector
        torch.manual_seed(7);m=repool.AcousticRepool(16,NonLinearProjector(384,16,dropout_p=0))
        h=torch.randn(2,108,16,requires_grad=True);entry=torch.randn_like(h,requires_grad=True)
        raw=torch.randn(3,1500,384,requires_grad=True)
        valid=torch.arange(1500)[None]<torch.tensor([31,1,67])[:,None]
        average=raw.reshape(3,50,30,384).mean(2)
        assignment=torch.tensor([0,0,1]);positions=torch.stack([torch.arange(1,51),torch.arange(52,102),torch.arange(1,51)])
        regions=torch.full((2,108),-2,dtype=torch.long)
        regions[0,102:]=torch.tensor([-1,0,0,1,2,3]);regions[1,102:]=torch.tensor([-1,-1,0,1,1,3])
        return m,h,entry,raw,valid,average,assignment,positions,regions
    def test_exact_inventory_sigmoid_initialization_and_independent_copied_P2(self):
        from samsone.models.projectors import NonLinearProjector
        m=repool.AcousticRepool(960,NonLinearProjector(384,960,dropout_p=0))
        self.assertEqual(sum(p.numel() for p in m.parameters()),1465153)
        self.assertEqual(sum(p.numel() for p in m.projector2.parameters()),1292160)
        self.assertEqual(float(m.gamma_logit.detach()),-2.)
        self.assertAlmostEqual(float(m.gamma_logit.detach().sigmoid()),.119202922,places=7)
        f,index,records,path,source,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        for n,v in source['state_dict'].items():self.assertTrue(torch.equal(v,w.state_dict()[n]),n)
        for n,v in w.audio_lm.projector.state_dict().items():self.assertTrue(torch.equal(v,core.repool.projector2.state_dict()[n]),n)
        self.assertFalse({id(p) for p in w.audio_lm.projector.parameters()} & {id(p) for p in core.repool.projector2.parameters()})
        self.assertTrue(all('.repool.' in n for n in set(w.state_dict())-set(source['state_dict'])))
        self.assertFalse(any('.acoustic.' in n or 'lora_' in n for n in w.state_dict()))
        before=w.audio_lm.projector.linear1.weight.detach().clone()
        with torch.no_grad():core.repool.projector2.linear1.weight.add_(.1)
        self.assertTrue(torch.equal(before,w.audio_lm.projector.linear1.weight))
    def test_dense_independent_repool_equations_and_all_parameter_feature_gradients(self):
        m,h,entry,raw,valid,avg,assignment,positions,regions=self.math_context()
        actual,_=m(h,entry,raw,valid,avg,assignment,positions,regions,audit=True)
        expected,weights=independent_reference(m,h,entry,raw,valid,avg,assignment,positions,regions)
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=2e-7)
        torch.testing.assert_close(m.last_audit['weights'],weights,rtol=3e-5,atol=1e-7)
        params=[h,raw,*m.parameters()];probe=torch.randn_like(actual)
        ga=torch.autograd.grad((actual*probe).sum(),params,retain_graph=True)
        ge=torch.autograd.grad((expected*probe).sum(),params)
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=8e-4,atol=2e-5)
        self.assertGreater(float(ga[0].abs().sum()),0);self.assertGreater(float(ga[1].abs().sum()),0)
    def test_uniform_partial_padding_empty_query_and_single_frame_controls(self):
        args=self.math_context();m=args[0];m.force_uniform=True
        delta,stats=m(*args[1:],audit=True)
        torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=3e-7)
        torch.testing.assert_close(m.last_audit['conditioned'],args[5],rtol=0,atol=3e-7)
        self.assertTrue(bool(torch.isfinite(delta).all()))
        m.force_uniform=False;regions=torch.full_like(args[-1],-2)
        delta,_=m(*args[1:-1],regions)
        self.assertEqual(int(delta.count_nonzero()),0)
        gradients=torch.autograd.grad(delta.sum(),list(m.parameters()))
        self.assertTrue(all(g is not None and bool(torch.isfinite(g).all()) for g in gradients))
        one=torch.arange(1500)[None,:]<1
        m2,h,entry,raw,valid,avg,assignment,positions,regions=self.math_context()
        delta,_=m2(h[:1],entry[:1],raw[:1],one,avg[:1],assignment[:1],positions[:1],regions[:1])
        gradients=torch.autograd.grad(delta.square().sum(),(m2.q.weight,m2.k.weight))
        self.assertTrue(all(int(g.count_nonzero())==0 for g in gradients))
    def test_probability_means_equal_candidates_heads_and_chunk_invariance(self):
        args=self.math_context();m,h,entry,raw,valid,avg,assignment,positions,regions=args
        first,_=m(*args[1:],audit=True);weights=m.last_audit['weights'].clone()
        with patch.dict(contract.REPOOL,query_chunk=1):second,_=m(*args[1:],audit=True)
        torch.testing.assert_close(first,second,rtol=3e-5,atol=3e-7)
        torch.testing.assert_close(weights.sum(-1),(valid.reshape(3,50,30).sum(-1)>0).float(),rtol=1e-6,atol=1e-6)
        # Duplicate a token within one option: its average and equal option weight stay fixed.
        h2=h.clone();h2[0,104]=h2[0,103];h2[0,105]=h2[0,103]
        r1=regions.clone();r1[0,104:106]=-2;r2=r1.clone();r2[0,104:106]=0
        a,_=m(h2,entry,raw,valid,avg,assignment,positions,r1);b,_=m(h2,entry,raw,valid,avg,assignment,positions,r2)
        torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-7)
    def test_all4264_schedule_values_P2_rate_and_optimizer_no_duplicates(self):
        g=contract.geometry(272824)
        self.assertEqual((g['steps_per_epoch'],g['total_steps'],g['warmup_steps']),(2132,4264,214))
        for role in contract.PEAKS:
            peak=4e-5 if role=='router' or role.startswith('repool_projector') else 8e-5 if role.startswith('repool') else 2e-5 if role.startswith('core') else 1e-5
            for i in range(4264):
                expected=1e-6+(peak-1e-6)*i/213 if i<214 else peak*.1+(peak-peak*.1)*.5*(1+math.cos(math.pi*(i-213)/4050))
                self.assertAlmostEqual(contract.lr_at(i,g,role),expected,places=17)
        f,index,records,path,source,w,dataset=self.fixture();opt=optimization.build_optimizer(w,g)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),11);self.assertFalse(opt.state)
        b=data.collate([dataset[0],dataset[1]],self.tokenizer);loss,audit,routing=update(w,b,opt)
        self.assertGreater(audit['repool_gradient_l2']['repool_q'],0)
        self.assertGreater(audit['repool_gradient_l2']['repool_P2'],0)
        for n,p in w.named_parameters():
            self.assertEqual(p.requires_grad,model.trainable_name(n))
            if p.requires_grad:self.assertEqual(float(opt.state[p]['step']),1)
    def test_query_provenance_exact_bpe_no_label_or_gold_and_empty_unicode(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=base.fixture(self.folder/'fixture',9);row=next(iter(iter_rows(f.output/'train.json')))
        row.update(question='which sound?',choices=['door closing','same text','same text',''])
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        row.update(answer='a) door closing',gold_option_index=0,gold_letter='a',gold_choice='door closing')
        text=data.text_dataset(self.tokenizer);encoded=data.encode_record(row,text);q=encoded['query_regions']
        value=text.text_preprocessor(row['input']);prompt=value+text.response_prefix
        tokens=self.tokenizer(prompt,return_offsets_mapping=True);owners=[-1]*len(row['question']);cursor=len(row['question'])
        for i,choice in enumerate(row['choices']):owners.extend([-2]*4);owners.extend([i]*len(choice));cursor+=4+len(choice)
        owners.extend([-2]*len(text.response_prefix))
        for i,(left,right) in enumerate(tokens['offset_mapping']):
            expected={owners[k] for k in range(left,right) if not prompt[k].isspace() and owners[k]>=-1}
            self.assertEqual(q[i],next(iter(expected)) if expected else -2)
        start=encoded['response'].index(1);self.assertTrue(all(x==-2 for x in q[start:]));self.assertNotIn(3,q)
        changed=dict(row,answer='d) another answer',gold_letter='d',gold_option_index=3)
        other=data.encode_record(changed,text)
        self.assertEqual(q[:start],other['query_regions'][:start])
        row['choices'][3]='中文';row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        self.assertNotIn(3,data.encode_record(row,text)['query_regions'])
    def test_exact_old_e3e4_tokens_labels_sample_order_and_original_manifest_preserved(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=base.fixture(self.folder/'fixture',9);before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        idx=data.build_index(f.output,self.text,self.folder/'cache');records=data.Records(idx);self.addCleanup(records.close)
        old=parent.data.Records(parent.data.build_index(f.output,self.text,self.folder/'parentcache'));self.addCleanup(old.close)
        self.assertEqual(len(records.seal['epoch_max_sequence_tokens']),2)
        for i in range(len(records)):
            for e in range(2):
                actual=epoch_views.select_view(records[i],e);expected=parent.epoch_views.select_view(old[i],e)
                for n in ('pre','post','response','option_ids','metadata_sha256'):self.assertEqual(actual[n],expected[n])
        for e in range(2):self.assertEqual(train.epoch_order(321,e),parent.train.epoch_order(321,e))
        for p,v in before.items():self.assertEqual(v,p.read_bytes())
        self.assertEqual(data.build_index(f.output,self.text,self.folder/'cache'),idx)
    def test_frontend_once_whisper_original50_and_multisegment_positions_isolation(self):
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        f,index,records,path,source,w,dataset=self.fixture()
        b=data.collate([dataset[0],dataset[1]],self.tokenizer)
        # Three ordered segments: sample0 gets0,1; sample1 gets2.
        b['audio_features_batch']={k:torch.cat([v[:1],v],0) for k,v in b['audio_features_batch'].items()}
        b['audio_valid_samples']=torch.tensor([321,480000,9921]);b['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]=torch.tensor([0,0,1])
        encoder=w.audio_lm.audio_encoder.encoder;encoder.calls=0
        inputs=frontend.prepare_inputs(w.audio_lm,b)
        self.assertEqual(encoder.calls,1)
        self.assertEqual(inputs['audio_raw'].shape,(3,1500,384))
        torch.testing.assert_close(inputs['audio_average'],inputs['audio_raw'].reshape(3,50,30,384).mean(2),rtol=0,atol=0)
        self.assertEqual(inputs['audio_valid_frames'].sum(-1).tolist(),[2,1500,32])
        self.assertEqual(inputs['audio_positions'].tolist(),[list(range(1,51)),list(range(52,102)),list(range(1,51))])
        self.assertTrue(bool((inputs['query_regions'][0,:103]==-2).all()));self.assertTrue(bool((inputs['query_regions'][1,:52]==-2).all()))
        core=w.audio_lm.text_model.model.model;core.audit_mode=True
        with torch.no_grad():output=w.audio_lm.text_model.model(**inputs).logits
        first=core.last_audit['core0_output'].clone();delta=core.last_audit['repool_delta'].clone()
        changed={**inputs,'audio_raw':inputs['audio_raw'].clone()};changed['audio_raw'][2]*=-3
        with torch.no_grad():w.audio_lm.text_model.model(**changed)
        self.assertTrue(torch.equal(first,core.last_audit['core0_output']))
        self.assertTrue(torch.equal(delta[0],core.last_audit['repool_delta'][0]))
        self.assertFalse(torch.equal(delta[1],core.last_audit['repool_delta'][1]))
        self.assertTrue(bool(torch.isfinite(output).all()))
    def test_audio_only_original_X2_router_query_and_gate_off_source_parity(self):
        f,index,records,path,saved,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model;core.audit_mode=True
        b=data.collate([dataset[0]],self.tokenizer);inputs=frontend.prepare_inputs(w.audio_lm,b)
        with torch.no_grad():w.audio_lm.text_model.model(**inputs)
        audit=core.last_audit;delta=audit['repool_delta'];support=torch.zeros_like(inputs['attention_mask'],dtype=torch.bool)
        support[inputs['audio_assignment'][:,None],inputs['audio_positions']]=True
        self.assertEqual(int(delta[~support].count_nonzero()),0)
        self.assertTrue(torch.equal(audit['write_1_query'],audit['core1_input']))
        self.assertTrue(torch.equal(audit['read_final_query'],audit['core1_input']))
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        native,_,_=base.native_bundle(self.text);source_r.install(native.text_model.model);ref=source_m.TrainingModel(native);ref.load_state_dict(saved['state_dict'],strict=True)
        original={k:v for k,v in b.items() if k not in ('audio_valid_samples','post_query_regions_batch')}
        with torch.no_grad():
            core.repool.gamma_logit.fill_(-1000)
            self.assertTrue(torch.equal(w(b),ref(original)))
    def test_full_prompt_no_target_or_generated_suffix_feedback(self):
        f,index,records,path,source,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model;core.audit_mode=True
        b=data.collate([dataset[0]],self.tokenizer);inputs=frontend.prepare_inputs(w.audio_lm,b)
        start=int((inputs['labels'][0]!=-100).nonzero()[0]);inputs.pop('labels')
        with torch.no_grad():whole=w.audio_lm.text_model.model(**inputs).logits
        weights=core.repool.last_audit['weights'].clone();delta=core.last_audit['repool_delta'].clone()
        changed={**inputs,'inputs_embeds':inputs['inputs_embeds'].clone()}
        changed['inputs_embeds'][:,start:]=torch.randn_like(changed['inputs_embeds'][:,start:])*10
        with torch.no_grad():future=w.audio_lm.text_model.model(**changed).logits
        self.assertTrue(torch.equal(weights,core.repool.last_audit['weights']))
        self.assertTrue(torch.equal(delta,core.last_audit['repool_delta']))
        torch.testing.assert_close(whole[:,:start],future[:,:start],rtol=1e-5,atol=1e-6)
        prefix={**inputs,'inputs_embeds':inputs['inputs_embeds'][:,:start],'attention_mask':inputs['attention_mask'][:,:start],'query_regions':inputs['query_regions'][:,:start]}
        with torch.no_grad():prompt=w.audio_lm.text_model.model(**prefix).logits
        torch.testing.assert_close(prompt[:,-1],whole[:,start-1],rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(weights,core.repool.last_audit['weights'],rtol=1e-4,atol=1e-6)
        report=model.source_probe(w,b);self.assertEqual(report['full_prompt_first_answer_and_no_target_feedback'],'PASS')
    def test_full_mesh_independent_list_slot_and_repool_all_gradients_eager_sdpa(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        for implementation in ('eager','sdpa'):
            w,_,_=tiny_bundle(self.text);core=w.audio_lm.text_model.model.model;core.config._attn_implementation=implementation
            with torch.no_grad():
                for r in core.routers.values():r.weight.normal_(0,.02)
            x=torch.randn(1,57,16,requires_grad=True);mask=torch.ones(1,57,dtype=torch.long)
            raw=torch.randn(1,1500,384,requires_grad=True);valid=torch.arange(1500)[None]<65
            avg=raw.reshape(1,50,30,384).mean(2);assignment=torch.tensor([0]);positions=torch.arange(1,51)[None]
            regions=torch.full((1,57),-2,dtype=torch.long);regions[0,52:]=torch.tensor([-1,-1,0,1,2])
            ctx=dict(audio_raw=raw,audio_valid_frames=valid,audio_average=avg,audio_assignment=assignment,audio_positions=positions,query_regions=regions)
            actual=core(inputs_embeds=x,attention_mask=mask,**ctx).last_hidden_state
            pos=torch.arange(57);pid=pos[None];causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,cache_position=pos,past_key_values=None,position_ids=pid)
            rope=core.rotary_emb(x,pid)
            def blocks(h,indices):
                for i in indices:h=core.layers[i](h,attention_mask=causal,position_ids=pid,past_key_value=None,cache_position=pos,position_embeddings=rope)
                return h
            def route(name,q):return torch.softmax(torch.nn.functional.linear(q,core.routers[name].weight,core.routers[name].bias),-1)
            slots=[x]+[torch.zeros_like(x) for _ in range(4)]
            def write(v,r):return [s+v*r[:,:,i:i+1] for i,s in enumerate(slots)]
            def read(r):return sum(s*r[:,:,i:i+1] for i,s in enumerate(slots))
            pre=blocks(x,range(13));slots=write(pre,route('write_pre',pre));entry=read(route('read_pre',pre))
            first=blocks(entry,range(13,28));slots=write(first,route('write_0',entry));x2=read(route('read_0',entry))
            delta,_=independent_reference(core.repool,first,x2,raw,valid,avg,assignment,positions,regions)
            second=blocks(x2+delta,range(13,28));slots=write(second,route('write_1',x2));coda=read(route('read_final',x2))
            expected=core.norm(blocks(coda,range(28,32)))
            torch.testing.assert_close(actual,expected,rtol=3e-5,atol=2e-6)
            params=[x,raw,*[p for p in core.parameters() if p.requires_grad]]
            ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True);ge=torch.autograd.grad(expected.square().mean(),params)
            for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=8e-4,atol=5e-6)
    def test_cpu_admission_checkpoint_snapshot_reload_and_wrong_recipe_rejected(self):
        f,index,records,path,source,w,dataset=self.fixture()
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'admit',index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(cfg['resume_step'],0);self.assertTrue(cfg['model_audit']['independent_projector_copied'])
        g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g);b=data.collate([dataset[0]],self.tokenizer)
        update(w,b,opt);optimization.set_lrs(opt,1,g);binding=dict(recipe=contract.RECIPE,geometry=g)
        payload=checkpoint.payload(w,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(w))
        self.assertEqual(checkpoint.validate(payload,w,opt,binding),1)
        for mutate in (lambda v:v.update(schema_version=501),lambda v:v.update(text_epochs=[1,2]),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.repool.projector2.' in n)),
                lambda v:v['scheduler']['next_lrs'].update(repool_projector_decay=8e-5),
                lambda v:v['optimizer']['state'].pop(next(iter(v['optimizer']['state'])))):
            value=copy.deepcopy(payload);mutate(value)
            with self.assertRaises(ValueError):checkpoint.validate(value,w,opt,binding)
        target=self.folder/'save/model--step-1.ckpt';checkpoint.save(target,payload)
        loaded=torch.load(target,map_location='cpu',weights_only=True);equal(payload,loaded)
        self.assertEqual(checkpoint.validate(loaded,w,opt,binding),1)
        saved=copy.deepcopy(payload);n=next(n for n in payload['state_dict'] if '.repool.projector2.linear1.' in n)
        with torch.no_grad():dict(w.named_parameters())[n].add_(.1)
        equal(saved,payload)
    def test_actual_probe_P2_adam_publication_reload_and_complete_state_restore(self):
        f,index,records,path,source,w,dataset=self.fixture();g=contract.geometry(9,1,2,2);opt=optimization.build_optimizer(w,g)
        before=smoke.cpu_copy(dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))));epoch=dataset.epoch
        def gather(states,state):states[0]=state
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None),patch.object(optimization.dist,'all_gather_object',side_effect=gather):
            result=smoke.node_smoke(LocalDDP(w),dataset,self.tokenizer,g,torch.device('cpu'),collective,opt,0,
                contract=dict(geometry=g,recipe=contract.RECIPE),checkpoint_root=self.folder)
        self.assertEqual(result['checkpoint_publish_reload'],'PASS');self.assertEqual(dataset.epoch,epoch)
        equal(before,dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
        self.assertFalse(list(self.folder.glob('.checkpoint-probe-*')))
    def launch(self,config,stop=None):
        path=self.folder/f'config{time.time_ns()}.json';path.write_text(json.dumps(config),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                processes.append(subprocess.Popen([sys.executable,'-B',str(ROOT/'tests/samsone356m_acoustic_repool_qo_cpu_worker.py'),str(path),str(stop or 0)],
                    env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for p,(_,log) in zip(processes,streams):self.assertEqual(p.wait(timeout=300),0,log.read_text(encoding='utf-8',errors='replace')[-24000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()
    def test_actual_two_gloo_e3e4_staging_and_three_exact_resume_points(self):
        f,index,records,path,source,w,dataset=self.fixture(33);g=contract.geometry(33,2,4,4);g['checkpoint_steps']=list(range(1,5))
        seal=data.verify_index(index);bind=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        cfg=dict(contract=bind,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,
            resume_step=0,loader_workers=2,stage_workers=2,test_source=str(path))
        self.launch(cfg);final=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2,3):
            split=dict(cfg,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            ckpt=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(ckpt),resume_step=stop,resume_identity=contract.identity(ckpt));self.launch(split)
            actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,s in final['optimizer']['state'].items():
                for n,v in s.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
        report=json.loads((Path(cfg['output_root'])/'formal/training_report.json').read_text())
        self.assertEqual(report['total_training_rows'],66);self.assertEqual(report['text_epochs'],[3,4])
        metrics=[json.loads(line) for line in (Path(cfg['output_root'])/'formal/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([x['text_epoch'] for x in metrics],[3,3,4,4])
        for row in metrics:
            self.assertEqual(sum(row['repool']['relative_rms_histogram'].values()),row['repool']['valid_audio_tokens'])
            self.assertEqual(row['audio_read_mode'],'local');self.assertIn('repool_P2',row['repool_gradient_l2'])
    def test_actual_bash_zero_cpu_failure_and_one_eight_gpu_submission(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        result=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/repool with spaces'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for s in ('schema=502','sigmoidGammaLogitInitMinus2','P21e-6/4e-5/4e-6','epochs2','raw1500','eleven_named_groups','text_epochs=3,4','stage_all_before_training',contract.DEFAULT_CHECKPOINT,'output_root=/tmp/repool with spaces'):self.assertIn(s,result.stdout)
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


def inherited(name):
    def run(self):
        from contextlib import ExitStack
        names=('model','initialization','data','contract','preflight','frontend','recurrent','epoch_views','optimization','checkpoint','train','smoke','staging','NAME','PACKAGE','WRAPPER','DELIVERY')
        with ExitStack() as stack:
            for n in names:stack.enter_context(patch.object(parent,n,globals()[n]))
            getattr(parent.Tests,name)(self)
    return run


for name in ('test_bf16_config_real_vendor_loader_inherits_fp32_before_mesh_and_new_acoustic',
        'test_real_full_construct_preflight_bf16_config_whisper_source_and_forward',
        'test_source_bad_contract_tensor_and_learned_router_rejected','test_gpu_wrapper_failure_cleans_private_owned_staging'):
    setattr(Tests,name,inherited(name))
