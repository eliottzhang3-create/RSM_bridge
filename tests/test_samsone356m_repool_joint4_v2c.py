"""V2-C relevance equations/gradients, initial V2-A parity and full four-view resume."""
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
from build_samsone356m_repool_joint4_v2c import ROOT,NAME,PACKAGE,DELIVERY,WRAPPER,PARENT as COPY_PARENT

PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo'
base=parent.base
LocalDDP=parent.LocalDDP
collective=parent.collective
equal=parent.equal

source_d=parent.source_d
source_r=parent.source_r
source_m=parent.source_m
for n in ('contract','model','recurrent','repool','frontend','data','query_spans','epoch_views','optimization','checkpoint','preflight','train','smoke','staging','initialization'):
    globals()[n]=importlib.import_module(NAME+'.'+n)


def published_fixture(text,path,native_model=None):
    native=native_model if native_model is not None else base.native_bundle(text)[0]
    state={'audio_lm.'+n:v.bfloat16() if v.is_floating_point() else v for n,v in native.state_dict().items()}
    saved=dict(state_dict=state,optimizer={'explicit_ignored_fixture':True})
    torch.save(saved,path);return saved


def constructor(args,**kwargs):
    native,instance,audit=base.native_bundle(args.text_model_dir)
    audit.update(initialization.load_checkpoint(native,args.checkpoint))
    return instance,audit


def build_fixture_bundle(text,path):
    with patch.object(initialization,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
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
            ids=sorted(set(regions[b,idx].tolist()))
            priors=[.5 if r==-1 and any(i>=0 for i in ids) else
                .5/sum(i>=0 for i in ids) if r>=0 and -1 in ids else
                1/sum(i>=0 for i in ids) if r>=0 else 1. for r in ids]
            dense=torch.stack(probs)  # head,token,window,frame
            regional=[];matches=[]
            for r in ids:
                selected=regions[b,idx]==r
                regional.append(dense[:,selected].mean(1))
                head_scores=[]
                for h in range(4):
                    qmean=q[selected,h].mean(0)
                    window_keys=k[:,h].reshape(50,30,32)
                    km=(window_keys*valid[:,:,None]).sum(1)/count.clamp_min(1)[:,None]
                    head_scores.append((km*qmean).sum(-1)/math.sqrt(32))
                matches.append(torch.stack(head_scores))
            match=torch.stack(matches);prior=raw.new_tensor(priors)
            beta=torch.softmax(prior.log()[:,None,None]+m.fusion_scale[None,:,None]*match,dim=0)
            if m.force_prior:beta=prior[:,None,None].expand_as(match)
            weights=(torch.stack(regional)*beta[:,:,:,None]).sum(0).mean(0)
            region_gate=2*torch.sigmoid(m.window_gate_scale[None,:,None]*match+m.window_gate_bias[None,:,None])
            window_gate=(beta*region_gate).sum(0).mean(0)*(count>0)
            if m.force_unit_window_gate:window_gate=(count>0).to(raw.dtype)
            if m.force_uniform:weights=valid/count.clamp_min(1)[:,None]
        else:weights=raw.new_zeros(50,30);window_gate=raw.new_zeros(50)
        c=[]
        for j in range(50):
            if not int(count[j]) or not idx.numel():c.append(average[seg,j]);continue
            block=raw[seg,30*j:30*j+30]
            observed=block[valid[j]].mean(0)
            attentive=(weights[j,:,None]*block).sum(0)
            c.append(average[seg,j]+(count[j]/30)*(attentive-observed))
        c=torch.stack(c)
        difference=projector_reference(m.projector2,c)-projector_reference(m.projector2,average[seg])
        detail=torch.sigmoid(m.gamma_logit)*window_gate[:,None]*difference
        selected=(count>0) if idx.numel() else torch.zeros_like(count,dtype=torch.bool)
        # Independent index-based centering (production uses a masked reduction).
        center=torch.zeros_like(window_gate)
        if bool(selected.any()):center[selected]=window_gate[selected]-window_gate[selected].mean()
        relevance=m.relevance_gamma_logit.sigmoid()*center[:,None]*m.relevance_vector
        if m.force_no_detail:detail=detail*0
        if m.force_no_relevance:relevance=relevance*0
        results.append(detail+relevance);all_weights.append(weights)
    delta=torch.zeros_like(core1)
    for seg,value in enumerate(results):delta[int(assignment[seg]),positions[seg]]=value
    return delta,torch.stack(all_weights)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-v2c-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=base.tokenizer_files(self.text)
    def fixture(self,rows=9):
        f=base.fixture(self.folder/'fixture',rows);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        path=self.folder/'source.ckpt';source=published_fixture(self.text,path)
        self.enterContext(patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']))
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

    def test_initial_v2a_common_tensors_retrieval_logits_loss_and_rng(self):
        import test_samsone356m_repool_joint4_v2a as old
        f,index,records,path,source,w,dataset=self.fixture()
        ref,_,_=old.build_fixture_bundle(self.text,path)
        added={n for n in w.state_dict() if n not in ref.state_dict()}
        self.assertEqual({n.rsplit('.',1)[1] for n in added},{'relevance_vector','relevance_gamma_logit'})
        for n,v in ref.state_dict().items():self.assertTrue(torch.equal(v,w.state_dict()[n]),n)
        core=w.audio_lm.text_model.model.model;other=ref.audio_lm.text_model.model.model
        core.audit_mode=other.audit_mode=True
        b=data.collate([dataset[0],dataset[1]],self.tokenizer)
        inputs=frontend.prepare_inputs(w.audio_lm,b);reference=old.frontend.prepare_inputs(ref.audio_lm,b)
        equal(inputs,reference)
        a=w.audio_lm.text_model.model(**inputs);z=ref.audio_lm.text_model.model(**reference)
        for name in ('weights','conditioned','difference','injected'):
            # Regional/head summation was reordered; P2 subtracts nearly equal
            # LayerNorm outputs. Allow eight FP32 eps absolute around unit scale.
            torch.testing.assert_close(core.repool.last_audit[name],other.repool.last_audit[name],rtol=2e-5,atol=8*torch.finfo(torch.float32).eps,msg=name)
        gates=core.repool.last_audit['window_gate'];present=core.repool.last_audit['counts']>0
        torch.testing.assert_close(gates[present],torch.ones_like(gates[present]),rtol=1e-7,atol=1e-7)
        torch.testing.assert_close(a.logits,z.logits,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(a.loss,z.loss,rtol=2e-6,atol=2e-6)
        torch.testing.assert_close(core.repool.last_audit['relevance_injected'],torch.zeros_like(core.repool.last_audit['injected']),rtol=0,atol=1e-8)
        # Nonzero u can supply a Gate gradient even when centered g initially0;
        # do not incorrectly require shared preclip gradients to equal V2-A.
        from samsone.models.projectors import NonLinearProjector
        projector=NonLinearProjector(384,16,dropout_p=0)
        torch.manual_seed(271);before=torch.get_rng_state()
        module=repool.AcousticRepool(16,projector);after=torch.get_rng_state()
        torch.set_rng_state(before);reference=old.repool.AcousticRepool(16,projector)
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        for n,v in reference.state_dict().items():self.assertTrue(torch.equal(v,module.state_dict()[n]),n)
        expected=torch.randn(16,generator=torch.Generator().manual_seed(1234))*.02
        self.assertTrue(torch.equal(module.relevance_vector.detach(),expected))

    def test_nonzero_dynamic_controls_change_fusion_and_gate_with_independent_disables(self):
        args=self.math_context();m=args[0]
        with torch.no_grad():
            m.fusion_scale.copy_(torch.tensor([2.,-1.,.8,.4]));m.window_gate_scale.copy_(torch.tensor([1.,.3,-.4,.7]));m.window_gate_bias.copy_(torch.tensor([.2,-.1,.5,-.3]))
        output,_=m(*args[1:],audit=True);full=copy.deepcopy(m.last_audit)
        self.assertGreater(float(full['window_gate'].std()),.01)
        self.assertGreater(float((full['fusion'][0]['beta']-full['fusion'][0]['prior'][:,None,None]).abs().max()),.001)
        m.force_prior=True
        _,_=m(*args[1:],audit=True)
        info=m.last_audit['fusion'][0]
        self.assertTrue(torch.equal(info['beta'],info['prior'][:,None,None].expand_as(info['beta'])))
        m.force_prior=False;m.force_unit_window_gate=True
        _,_=m(*args[1:],audit=True)
        self.assertTrue(torch.equal(m.last_audit['window_gate'],(args[4].reshape(3,50,30).sum(-1)>0).float()))
        self.assertFalse(torch.equal(full['injected'],m.last_audit['injected']))
        m.force_prior=True;m.force_no_relevance=True
        import test_samsone356m_repool_joint4 as old
        module=old.repool.AcousticRepool(16,m.projector2)
        module.load_state_dict({n:v for n,v in m.state_dict().items() if n not in ('fusion_scale','window_gate_scale','window_gate_bias','relevance_vector','relevance_gamma_logit')},strict=True)
        actual,_=m(*args[1:]);expected,_=module(*args[1:])
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-7)

    def test_option_region_permutation_equivariance_and_question_options_fallback(self):
        args=self.math_context();m=args[0]
        with torch.no_grad():
            m.fusion_scale.fill_(.7);m.window_gate_scale.fill_(.5);m.window_gate_bias.fill_(-.2)
        first,_=m(*args[1:],audit=True)
        original=args[-1];renamed=original.clone()
        for before,after in enumerate((2,3,1,0)):renamed[original==before]=after
        second,_=m(*args[1:-1],renamed,audit=True)
        torch.testing.assert_close(first,second,rtol=3e-5,atol=3e-7)
        for kind in ('question','options','empty'):
            regions=original.clone()
            if kind=='question':regions[regions>=0]=-2
            elif kind=='options':regions[regions==-1]=-2
            else:regions.fill_(-2)
            result,stats=m(*args[1:-1],regions,audit=True)
            self.assertTrue(bool(torch.isfinite(result).all()));self.assertTrue(bool(torch.isfinite(stats).all()))
            if kind=='empty':
                self.assertEqual(int(result.count_nonzero()),0);self.assertEqual(int(stats.count_nonzero()),0)
                grads=torch.autograd.grad(result.sum(),list(m.parameters()))
                self.assertTrue(all(v is not None and bool(torch.isfinite(v).all()) for v in grads))
            else:
                for info in m.last_audit['fusion']:
                    torch.testing.assert_close(info['prior'].sum(),torch.tensor(1.))
                    if kind=='question':self.assertEqual(info['prior'].tolist(),[1.])

    def test_v2a_twelve_parameters_zero_init_same_groups_no_decay_and_nonzero_learning(self):
        f,index,records,path,source,w,dataset=self.fixture();g=contract.geometry(272824)
        core=w.audio_lm.text_model.model.model;m=core.repool
        params=[m.fusion_scale,m.window_gate_scale,m.window_gate_bias]
        self.assertEqual(sum(p.numel() for p in params),12)
        self.assertTrue(all(int(p.count_nonzero())==0 for p in params))
        self.assertEqual(contract.RECIPE['added_parameters'],1494956)
        self.assertEqual(contract.REPOOL['parameters'],1466126)
        opt=optimization.build_optimizer(w,g)
        for p in params:
            group=next(gr for gr in opt.param_groups if any(p is v for v in gr['params']))
            self.assertEqual((group['role'],group['weight_decay']),('repool_no_decay',0.))
        loss,audit,_=update(w,data.collate([dataset[0],dataset[1]],self.tokenizer),opt)
        for name in ('fusion_scale','window_gate_scale','window_gate_bias'):
            p=getattr(m,name);self.assertGreater(float(p.grad.abs().sum()),0,name)
            self.assertEqual(float(opt.state[p]['step']),1)
            self.assertGreater(float(p.detach().abs().sum()),0,name)
            self.assertIn(name,audit['repool_gradient_l2'])
        info=audit['repool']['v2a'];n=audit['repool']['valid_audio_tokens']
        self.assertEqual(sum(info['window_gate_histogram'].values()),n)
        self.assertAlmostEqual(info['mean_window_gate'],1.,places=6)
        self.assertAlmostEqual(info['mean_question_beta']+info['mean_options_beta'],1.,places=6)
        self.assertGreater(info['score_cells'],0)

    def test_window_score_uses_only_valid_keys_and_can_shift_gate_without_local_softmax_change(self):
        args=self.math_context();m=args[0];states=args[1][0];regions=args[-1][0]
        valid=args[4][0].reshape(50,30)
        keys=torch.randn(4,50,30,32)
        with torch.no_grad():m.fusion_scale.fill_(.9);m.window_gate_scale.fill_(.8)
        a,gate,_,details=m.weights(states,regions,keys,valid)
        changed=keys.clone();changed[:,~valid]=1e5
        b,other,_,info=m.weights(states,regions,changed,valid)
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(gate,other))
        self.assertTrue(torch.equal(details['scores'],info['scores']))
        one_region=torch.full_like(regions,-2);one_region[-1]=-1
        shifted=keys+torch.randn(4,50,1,32)*3
        a,gate,_,_=m.weights(states,one_region,keys,valid)
        b,other,_,_=m.weights(states,one_region,shifted,valid)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-7)
        self.assertFalse(torch.equal(gate,other))

    def test_old_checkpoint_or_missing_dynamic_and_relevance_tensors_cannot_resume(self):
        f,index,records,path,source,w,dataset=self.fixture();g=contract.geometry(9,1,2,2)
        opt=optimization.build_optimizer(w,g);update(w,data.collate([dataset[0]],self.tokenizer),opt);optimization.set_lrs(opt,1,g)
        binding=dict(recipe=contract.RECIPE,geometry=g)
        saved=checkpoint.payload(w,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(w))
        for mutate in (lambda v:v.update(schema_version=504),
                lambda v:v.update(schema_version=505),lambda v:v.update(schema_version=506),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if n.endswith('.fusion_scale'))),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if n.endswith('.relevance_vector'))),
                lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if n.endswith('.relevance_gamma_logit'))),
                lambda v:v['optimizer']['param_groups'].append(copy.deepcopy(v['optimizer']['param_groups'][0]))):
            bad=copy.deepcopy(saved);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,w,opt,binding)

    def test_both4264_schedules_exact502_phase2_and_user_phase1_P2_rate(self):
        old=importlib.import_module(PARENT+'.contract');g=contract.geometry(272824)
        self.assertEqual((g['steps_per_epoch'],g['phase_steps'],g['total_steps'],g['warmup_steps']),(2132,4264,8528,214))
        self.assertEqual(g['protected_checkpoint_steps'],[214,2132,4264,4478,6396,8528])
        for role in contract.PEAKS:
            peak=6e-5 if role.startswith('repool_projector') else 2e-4 if role.startswith('repool') else 1e-4 if role=='router' else 3e-5 if role.startswith('projector') else 5e-5
            self.assertEqual(contract.PHASE1_PEAKS[role],peak)
            for i in range(4264):
                expected=1e-6+(peak-1e-6)*i/213 if i<214 else peak*.1+(peak-peak*.1)*.5*(1+math.cos(math.pi*(i-213)/4050))
                self.assertAlmostEqual(contract.lr_at(i,g,role),expected,places=17)
                self.assertEqual(contract.lr_at(4264+i,g,role),old.lr_at(i,old.geometry(272824),role))
            self.assertEqual(contract.lr_at(4264,g,role),1e-6)
        self.assertEqual(contract.phase_state(4263,g),dict(phase_id=1,phase_step=4263))
        self.assertEqual(contract.phase_state(4264,g),dict(phase_id=2,phase_step=0))
        self.assertEqual(contract.phase_state(8528,g),dict(phase_id=2,phase_step=4264))
        f,index,records,path,source,w,dataset=self.fixture();opt=optimization.build_optimizer(w,g)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),11)
        update(w,data.collate([dataset[0],dataset[1]],self.tokenizer),opt)
        for n,p in w.named_parameters():
            self.assertEqual(p.requires_grad,model.trainable_name(n))
            if p.requires_grad:self.assertEqual(float(opt.state[p]['step']),1)
            else:self.assertNotIn(p,opt.state);self.assertIsNone(p.grad)

    def test_four_view_tokens_query_regions_shuffle_and_original_manifest_match495_502(self):
        old=importlib.import_module(PARENT+'.data');oldviews=importlib.import_module(PARENT+'.epoch_views')
        f,index,records,path,source,w,dataset=self.fixture(33)
        before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        other=old.Records(old.build_index(f.output,self.text,self.folder/'parent-index'));self.addCleanup(other.close)
        first=source_d.Records(source_d.build_index(f.output,self.text,self.folder/'495-index'));self.addCleanup(first.close)
        self.assertEqual(len(records.seal['epoch_max_sequence_tokens']),4)
        for i in range(33):
            for epoch in range(4):
                actual=epoch_views.select_view(records[i],epoch)
                expected=importlib.import_module('samsone356m_mesh_l14_28x2_epoch2_permute.epoch_views').select_view(first[i],epoch) if epoch<2 else oldviews.select_view(other[i],epoch-2)
                for key in ('pre','post','response','metadata_sha256'):self.assertEqual(actual[key],expected[key])
                if epoch>=2:
                    for key in ('query_regions','option_ids'):self.assertEqual(actual[key],expected[key])
        for epoch in range(4):
            ref=parent.source_c if epoch<2 else importlib.import_module(PARENT+'.contract')
            reftrain=importlib.import_module(ref.PACKAGE.name+'.train')
            self.assertEqual(train.epoch_order(321,epoch),reftrain.epoch_order(321,epoch if epoch<2 else epoch-2))
        self.assertEqual((Path(index)/'permutation_plan.jsonl').read_bytes(),(other.root/'permutation_plan.jsonl').read_bytes())
        for p,value in before.items():self.assertEqual(value,p.read_bytes())

    def test_stage_boundary_preserves_every_model_tensor_rng_and_resets_all_adam(self):
        f,index,records,path,source,w,dataset=self.fixture();g=contract.geometry(9,1,2,2)
        opt=optimization.build_optimizer(w,g);b=data.collate([dataset[0]],self.tokenizer)
        for step in range(g['phase_steps']):
            update(w,b,opt)
            if step+1<g['phase_steps']:optimization.set_lrs(opt,step+1,g)
        self.assertTrue(opt.state)
        before=checkpoint.cpu_snapshot(w.state_dict());rng=checkpoint.rng_state(torch.device('cpu'))
        ids={n:id(p) for n,p in w.named_parameters()}
        old=opt.state_dict();opt=optimization.start_phase2(w,opt,g,g['phase_steps'])
        equal(before,w.state_dict());equal(rng,checkpoint.rng_state(torch.device('cpu')))
        self.assertEqual(ids,{n:id(p) for n,p in w.named_parameters()})
        self.assertFalse(opt.state)
        self.assertTrue(all(group['phase_id']==2 and group['lr']==1e-6 for group in opt.param_groups))
        binding=dict(recipe=contract.RECIPE,geometry=g);step=g['phase_steps']
        payload=checkpoint.payload(w,opt,binding,step,[rng],model.frozen_digest(w))
        self.assertEqual(checkpoint.validate(payload,w,opt,binding),step)
        self.assertEqual(payload['training_phase'],dict(phase_id=2,phase_step=0))
        target=self.folder/'boundary/model--step-6.ckpt';checkpoint.save(target,payload)
        loaded=torch.load(target,map_location='cpu',weights_only=True);equal(payload,loaded)
        for mutate in (lambda v:v.update(optimizer=old),lambda v:v.update(training_phase=dict(phase_id=1,phase_step=step)),
                lambda v:v['scheduler'].update(phase_step=step),lambda v:v.update(schema_version=502)):
            bad=copy.deepcopy(payload);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,w,opt,binding)
        with self.assertRaises(ValueError):optimization.start_phase2(w,opt,g,step)
        update(w,b,opt);optimization.set_lrs(opt,step+1,g)
        self.assertTrue(all(float(v['step'])==1 for v in opt.state.values()))
        self.assertEqual(contract.moment_steps(step+1,g,'router'),1)
        restored,_,_=build_fixture_bundle(self.text,path);restored.load_state_dict(loaded['state_dict'],strict=True)
        equal(before,restored.state_dict())

    def test_both_phase_probes_publish_reload_and_restore_empty_or_active_optimizer(self):
        f,index,records,path,source,w,dataset=self.fixture();g=contract.geometry(9,1,2,2)
        for step in (0,g['phase_steps']):
            opt=optimization.build_optimizer(w,g,step)
            before=smoke.cpu_copy(dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
            dataset.set_epoch(1)
            def gather(states,state):states[0]=state
            with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None),patch.object(optimization.dist,'all_gather_object',side_effect=gather):
                result=smoke.node_smoke(LocalDDP(w),dataset,self.tokenizer,g,torch.device('cpu'),collective,opt,step,
                    contract=dict(geometry=g,recipe=contract.RECIPE),checkpoint_root=self.folder)
            self.assertEqual(result['phase_id'],1 if step==0 else 2)
            self.assertEqual(result['checkpoint_publish_reload'],'PASS');self.assertEqual(dataset.epoch,1)
            equal(before,dict(model=w.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))

    def test_published_identity_full_keys_aliases_and_BF16_noinit_restore(self):
        f,index,records,path,saved,w,dataset=self.fixture()
        for mutate in (lambda v:v['state_dict'].pop(next(iter(v['state_dict']))),
                lambda v:v['state_dict'].update({'audio_lm.fake':torch.zeros(1)}),
                lambda v:v['state_dict'].update({'audio_lm.text_model.model.lm_head.weight':torch.zeros_like(v['state_dict']['audio_lm.text_model.model.lm_head.weight'])})):
            bad=copy.deepcopy(saved);mutate(bad);broken=self.folder/'bad.ckpt';torch.save(bad,broken)
            native,_,_=base.native_bundle(self.text)
            with patch.object(contract,'PUBLISHED_SHA256',contract.identity(broken)['sha256']),self.assertRaises(ValueError):initialization.load_checkpoint(native,broken)
        native,_,_=base.native_bundle(self.text)
        with patch.object(contract,'PUBLISHED_SHA256','bad'),self.assertRaises(ValueError):initialization.load_checkpoint(native,path)
        import shutil
        from samsone.models.text.lm import HuggingFaceLM
        config=copy.deepcopy(native.text_model.model.config);config.vocab_size=49152;config.torch_dtype=torch.bfloat16
        text=self.folder/'bf16';shutil.copytree(self.text,text);config.save_pretrained(text)
        native.text_model=HuggingFaceLM(str(text),prune_tokens_map_path=str(base.common.PACKAGE/'prune_map.json'),load_pretrained_weights=False)
        self.assertEqual(native.text_model.embedding_layer.weight.dtype,torch.bfloat16)
        with torch.no_grad():
            for p in native.parameters():p.fill_(float('nan'))
        audit=initialization.load_checkpoint(native,path)
        for n,value in saved['state_dict'].items():self.assertTrue(torch.equal(value.float(),native.state_dict()[n.removeprefix('audio_lm.')]),n)
        self.assertTrue(audit['fresh_original_routers_initialized'])
        self.assertTrue(all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in native.parameters()))

    def test_actual_two_gloo_four_epochs_staging_resume_before_at_after_phase_boundary(self):
        f,index,records,path,source,w,dataset=self.fixture(33);g=contract.geometry(33,2,4,4)
        g['checkpoint_steps']=list(range(1,9));g['protected_checkpoint_steps']=list(range(1,9))
        seal=data.verify_index(index);bind=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        cfg=dict(contract=bind,index_dir=str(index),data_dir=str(f.output),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,
            resume_step=0,loader_workers=2,stage_workers=2,test_source=str(path))
        self.launch(cfg);final=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-8.ckpt',weights_only=True)
        boundary=torch.load(Path(cfg['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        self.assertFalse(boundary['optimizer']['state']);self.assertEqual(boundary['training_phase'],dict(phase_id=2,phase_step=0))
        for stop in (1,3,4,5):
            split=dict(cfg,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            ckpt=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(ckpt),resume_step=stop,resume_identity=contract.identity(ckpt));self.launch(split)
            actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-8.ckpt',weights_only=True)
            for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,state in final['optimizer']['state'].items():
                for n,v in state.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
        self.assertTrue(all(float(v['step'])==4 for v in final['optimizer']['state'].values()))
        report=json.loads((Path(cfg['output_root'])/'formal/training_report.json').read_text())
        self.assertEqual(report['total_training_rows'],132);self.assertEqual(report['text_epochs'],[1,2,3,4])
        metrics=[json.loads(line) for line in (Path(cfg['output_root'])/'formal/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([x['text_epoch'] for x in metrics],[1,1,2,2,3,3,4,4])
        for i,row in enumerate(metrics):
            self.assertEqual(row['update_phase'],contract.phase_state(i,g))
            self.assertEqual(row['next_phase'],contract.phase_state(i+1,g))
            self.assertEqual(sum(row['repool']['relative_rms_histogram'].values()),row['repool']['valid_audio_tokens'])
            self.assertEqual(row['audio_read_mode'],'local')
            dynamic=row['repool']['v2a']
            self.assertEqual(sum(dynamic['window_gate_histogram'].values()),row['repool']['valid_audio_tokens'])
            self.assertGreaterEqual(dynamic['mean_fusion_kl_to_prior'],-1e-6)
            self.assertAlmostEqual(dynamic['mean_question_beta']+dynamic['mean_options_beta'],1.,places=5)
            relevance=row['repool']['v2c'];n=row['repool']['valid_audio_tokens']
            self.assertLessEqual(relevance['nonzero_relevance_windows'],n)
            self.assertLessEqual(relevance['path_cosine_windows'],n)
            self.assertLessEqual(relevance['nonzero_path_windows'],n)
            self.assertLess(abs(relevance['mean_centered_gate']),1e-6)
            for name in ('mean_detail_injected_rms','mean_relevance_injected_rms','mean_detail_relative_rms',
                         'mean_relevance_relative_rms','relevance_vector_gradient_l2','mean_relevance_vector_rms_used'):
                self.assertGreaterEqual(relevance[name],0.)
                self.assertTrue(math.isfinite(relevance[name]))
            self.assertTrue(0<relevance['sigmoid_relevance_gamma_used']<1)
            self.assertIn('relevance_vector',row['repool_gradient_l2'])
            self.assertIn('relevance_gamma_logit',row['repool_gradient_l2'])
            if relevance['mean_combined_over_path_rms_sum'] is not None:
                self.assertTrue(0<=relevance['mean_combined_over_path_rms_sum']<=1+1e-6)
            if relevance['mean_path_cosine'] is not None:self.assertLessEqual(abs(relevance['mean_path_cosine']),1+1e-6)
    def test_exact_inventory_sigmoid_initialization_and_independent_copied_P2(self):
        from samsone.models.projectors import NonLinearProjector
        m=repool.AcousticRepool(960,NonLinearProjector(384,960,dropout_p=0))
        self.assertEqual(sum(p.numel() for p in m.parameters()),1466126)
        self.assertEqual(sum(p.numel() for p in m.projector2.parameters()),1292160)
        self.assertEqual(float(m.gamma_logit.detach()),-2.)
        self.assertAlmostEqual(float(m.gamma_logit.detach().sigmoid()),.119202922,places=7)
        self.assertEqual(m.relevance_vector.shape,(960,))
        self.assertEqual(float(m.relevance_gamma_logit.detach()),-2.)
        self.assertEqual(m.relevance_vector.numel()+m.relevance_gamma_logit.numel(),961)
        self.assertAlmostEqual(float(m.relevance_vector.detach().std()),.02,delta=.002)
        f,index,records,path,source,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model
        for n,v in source['state_dict'].items():self.assertTrue(torch.equal(v.float(),w.state_dict()[n]),n)
        for n,v in w.audio_lm.projector.state_dict().items():self.assertTrue(torch.equal(v,core.repool.projector2.state_dict()[n]),n)
        self.assertFalse({id(p) for p in w.audio_lm.projector.parameters()} & {id(p) for p in core.repool.projector2.parameters()})
        self.assertTrue(all('.repool.' in n or '.routers.' in n for n in set(w.state_dict())-set(source['state_dict'])))
        self.assertFalse(any('.acoustic.' in n or 'lora_' in n for n in w.state_dict()))
        for name,router in core.routers.items():
            self.assertEqual(int(router.weight.count_nonzero()),0)
            self.assertTrue(torch.equal(router.bias.detach(),torch.tensor(contract.ROUTER_INIT_BIAS[name])))
        self.assertTrue(torch.equal(core.repool.query_norm.weight.detach(),torch.ones_like(core.repool.query_norm.weight)))
        before=w.audio_lm.projector.linear1.weight.detach().clone()
        with torch.no_grad():core.repool.projector2.linear1.weight.add_(.1)
        self.assertTrue(torch.equal(before,w.audio_lm.projector.linear1.weight))
    def test_dense_independent_repool_equations_and_all_parameter_feature_gradients(self):
        m,h,entry,raw,valid,avg,assignment,positions,regions=self.math_context()
        with torch.no_grad():
            m.fusion_scale.copy_(torch.tensor([.3,-.2,.7,1.]));m.window_gate_scale.copy_(torch.tensor([.6,.2,-.5,.3]));m.window_gate_bias.copy_(torch.tensor([.1,-.2,.05,.4]))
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
        native,_,_=base.native_bundle(self.text)
        from samsone_stage1.runtime import load_checkpoint as load_native
        load_native(native,path);source_r.install(native.text_model.model);ref=source_m.TrainingModel(native)
        original={k:v for k,v in b.items() if k not in ('audio_valid_samples','post_query_regions_batch')}
        with torch.no_grad():
            core.repool.gamma_logit.fill_(-1000)
            core.repool.relevance_gamma_logit.fill_(-1000)
            self.assertTrue(torch.equal(w(b),ref(original)))
    def test_full_prompt_no_target_or_generated_suffix_feedback(self):
        f,index,records,path,source,w,dataset=self.fixture();core=w.audio_lm.text_model.model.model;core.audit_mode=True
        with torch.no_grad():core.repool.window_gate_scale.fill_(.7)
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
                core.repool.fusion_scale.normal_(0,.3);core.repool.window_gate_scale.normal_(0,.3);core.repool.window_gate_bias.normal_(0,.2)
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
                processes.append(subprocess.Popen([sys.executable,'-B',str(ROOT/'tests/samsone356m_repool_joint4_v2c_cpu_worker.py'),str(path),str(stop or 0)],
                    env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for p,(_,log) in zip(processes,streams):self.assertEqual(p.wait(timeout=300),0,log.read_text(encoding='utf-8',errors='replace')[-24000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()
    def test_actual_bash_zero_cpu_failure_and_one_eight_gpu_submission(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        result=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/repool with spaces'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(contract.ROUTE,WRAPPER.read_text(encoding='utf-8'))
        self.assertNotIn('joint4_joint4',WRAPPER.read_text(encoding='utf-8'))
        for s in ('schema=507','relevance961','gateLogitMinus2','P2_including_LayerNorm6e-5','epochs4','raw1500','eleven_named_groups','text_epochs=1,2,3,4','stage_all_before_training',contract.DEFAULT_CHECKPOINT,'output_root=/tmp/repool with spaces'):self.assertIn(s,result.stdout)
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

    def test_preflight_resume_phase2_boundary_accepts_empty_adam_without_model_reset(self):
        f,index,records,path,source,w,dataset=self.fixture()
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),whisper_dir=str(base.common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'admit-resume',index_cache_root=self.folder/'cache',config_output=self.folder/'admit-resume.json',resume_checkpoint=None,
            job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(initialization,'construct',side_effect=constructor):cfg=preflight.prepare(args)
        self.assertEqual(contract.RECIPE,json.loads(json.dumps(contract.RECIPE)))
        g=cfg['contract']['geometry'];step=g['phase_steps']
        with torch.no_grad():
            for n,p in w.named_parameters():
                if p.requires_grad:p.add_(.003)
        opt=optimization.build_optimizer(w,g,step)
        states=[checkpoint.rng_state(torch.device('cpu')) for _ in range(g['world_size'])]
        saved=checkpoint.payload(w,opt,cfg['contract'],step,states,model.frozen_digest(w))
        target=args.output_root/f'formal/checkpoints/model--step-{step}.ckpt';checkpoint.save(target,saved)
        args.resume_checkpoint=target
        with patch.object(initialization,'construct',side_effect=constructor):resumed=preflight.prepare(args)
        self.assertEqual(resumed['resume_step'],step)
        self.assertEqual(resumed['training_phase'],dict(phase_id=2,phase_step=0))
        self.assertFalse(saved['optimizer']['state'])

    def test_gpu_wrapper_failure_reaps_owned_stage_without_submitting_again(self):
        import test_samsone356m_mesh_core_range as inherited
        with patch.object(inherited,'contract',contract,create=True),patch.object(inherited,'PACKAGE',NAME,create=True):
            inherited.Tests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)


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
        path=self.folder/'source.ckpt';source=published_fixture(self.text,path,native_model=native)
        self.enterContext(patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']))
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
        for n,v in source['state_dict'].items():self.assertTrue(torch.equal(v.float(),w.state_dict()[n]),n)
        self.assertEqual(admission['resume_step'],0);self.assertTrue(audit['fresh_original_routers_initialized'])
        records=data.Records(admission['index_dir']);self.addCleanup(records.close);dataset=data.AudioDataset(records,instance)
        with torch.no_grad():loss=w(data.collate([dataset[0]],self.tokenizer))
        self.assertTrue(bool(torch.isfinite(loss)));self.assertEqual(w.audio_lm.text_model.model.model.last_layer_trace,contract.TRACE)

    def test_relevance_masked_per_segment_mean_and_cross_window_gradient(self):
        args=self.math_context();m=args[0];m.force_no_detail=True
        valid=args[4].reshape(3,50,30);present=valid.any(-1)
        gates=torch.zeros(3,50)
        gates[0,:2]=torch.tensor([.4,1.6]);gates[1,0]=1.2;gates[2,:3]=torch.tensor([.6,1.,1.4])
        gates.requires_grad_()
        def fixed(s):
            return valid[s].float()/valid[s].sum(-1).clamp_min(1)[:,None],gates[s],True,None
        with patch.object(m,'weights',side_effect=[fixed(s) for s in range(3)]):
            delta,stats=m(*args[1:],audit=True)
        center=m.last_audit['centered_gate']
        torch.testing.assert_close(center[0,:2],torch.tensor([-.6,.6]),rtol=0,atol=1e-7)
        self.assertEqual(float(center[1].abs().sum()),0.)
        torch.testing.assert_close(center[2,:3],torch.tensor([-.4,0.,.4]),rtol=0,atol=1e-7)
        self.assertEqual(int(center[~present].count_nonzero()),0)
        torch.testing.assert_close(center.sum(-1),torch.zeros(3),rtol=0,atol=2e-7)
        scalar=(delta[0,args[7][0,0]]*m.relevance_vector).sum()
        dg=torch.autograd.grad(scalar,gates)[0]
        scale=m.relevance_gamma_logit.detach().sigmoid()*m.relevance_vector.detach().square().sum()
        torch.testing.assert_close(dg[0,:2],scale*torch.tensor([.5,-.5]))
        self.assertEqual(int(dg[1:].count_nonzero()),0)
        self.assertEqual(int(dg[0,2:].count_nonzero()),0)
        self.assertEqual(stats.numel(),39)
        self.assertEqual(int(stats[0]),6)

    def test_constant_windows_can_have_zero_detail_and_nonzero_relevance(self):
        args=self.math_context();m,h,entry,raw,valid,avg,assignment,positions,regions=args
        # Different window contents, each exactly constant within its 30 frames.
        raw=torch.randn(1,50,1,384).expand(-1,-1,30,-1).clone().reshape(1,1500,384)
        valid=torch.arange(1500)[None]<90;avg=raw.reshape(1,50,30,384).mean(2)
        with torch.no_grad():m.window_gate_scale.fill_(.8);m.fusion_scale.fill_(.4)
        delta,_=m(h[:1],entry[:1],raw,valid,avg,assignment[:1],positions[:1],regions[:1],audit=True)
        audit=m.last_audit
        self.assertLess(float(audit['difference'].abs().max()),2e-6)
        self.assertGreater(float(audit['relevance_injected'].abs().max()),1e-5)
        torch.testing.assert_close(audit['relevance_injected'],m.relevance_gamma_logit.detach().sigmoid()*audit['centered_gate'][:,:,None]*m.relevance_vector.detach())
        self.assertGreater(float(delta.detach().abs().sum()),0.)

    def test_independent_paths_detail_only_degrades_to_learned_v2a(self):
        import test_samsone356m_repool_joint4_v2a as old
        args=self.math_context();m=args[0]
        with torch.no_grad():
            m.fusion_scale.fill_(.7);m.window_gate_scale.fill_(.8);m.window_gate_bias.fill_(-.3)
            m.relevance_gamma_logit.fill_(-.4);m.relevance_vector.mul_(3)
        full,_=m(*args[1:],audit=True);saved=copy.deepcopy(m.last_audit)
        m.force_no_relevance=True
        detail,_=m(*args[1:],audit=True)
        reference=old.repool.AcousticRepool(16,m.projector2)
        reference.load_state_dict({n:v for n,v in m.state_dict().items() if not n.startswith('relevance_')},strict=True)
        expected,_=reference(*args[1:])
        torch.testing.assert_close(detail,expected,rtol=0,atol=0)
        m.force_no_relevance=False;m.force_no_detail=True
        relevance,_=m(*args[1:],audit=True)
        torch.testing.assert_close(full,detail+relevance,rtol=1e-6,atol=1e-8)
        for s,b in enumerate(args[6].tolist()):
            torch.testing.assert_close(relevance[b,args[7][s]],saved['relevance_injected'][s])
        m.force_no_relevance=True;zero,_=m(*args[1:])
        self.assertEqual(int(zero.count_nonzero()),0)

    def test_relevance_new_parameters_roles_gradients_adam_and_initial_zero_structure(self):
        f,index,records,path,source,w,dataset=self.fixture();m=w.audio_lm.text_model.model.model.repool
        g=contract.geometry(272824);opt=optimization.build_optimizer(w,g)
        for p in (m.relevance_vector,m.relevance_gamma_logit):
            group=next(gr for gr in opt.param_groups if any(p is v for v in gr['params']))
            self.assertEqual((group['role'],group['weight_decay'],group['lr']),('repool_no_decay',0.,1e-6))
        self.assertEqual(len(opt.param_groups),11)
        batch=data.collate([dataset[0],dataset[1]],self.tokenizer)
        _,audit,_=update(w,batch,opt)
        # Unit initial g means u/gamma have zero task gradients, but remain
        # connected; the detail path and nonzero u can train the window Gate.
        for p in (m.relevance_vector,m.relevance_gamma_logit):
            self.assertIsNotNone(p.grad);self.assertEqual(float(opt.state[p]['step']),1.)
        self.assertLess(float(m.relevance_vector.grad.abs().max()),1e-8)
        self.assertLess(float(m.relevance_gamma_logit.grad.abs()),1e-8)
        with torch.no_grad():m.window_gate_scale.fill_(.7)
        # Use a controlled informative feature/probe objective for component
        # learning, not the tiny native CE fixture's possibly degenerate window
        # scores. It also exercises the configured peak, after the1e-6 CE step.
        optimization.set_lrs(opt,g['warmup_steps']-1,g)
        context=self.math_context()
        before=[p.detach().clone() for p in (m.relevance_vector,m.relevance_gamma_logit)]
        opt.zero_grad(set_to_none=True)
        delta,_=m(*context[1:],audit=True)
        (delta*torch.randn_like(delta)).sum().backward()
        for name,previous in zip(('relevance_vector','relevance_gamma_logit'),before):
            p=getattr(m,name)
            self.assertGreater(float(p.grad.abs().sum()),0,name)
        opt.step()
        for name,previous in zip(('relevance_vector','relevance_gamma_logit'),before):
            p=getattr(m,name)
            self.assertFalse(torch.equal(p.detach(),previous),name)
            self.assertEqual(float(opt.state[p]['step']),2.)
            self.assertIn(name,audit['repool_gradient_l2'])
        self.assertGreater(float(m.last_audit['relevance_injected'].abs().sum()),0)
        self.assertEqual(contract.PHASE1_PEAKS['repool_no_decay'],2e-4)
        self.assertEqual(contract.PHASE2_PEAKS['repool_no_decay'],8e-5)

    def test_relevance_statistics_match_direct_path_math(self):
        args=self.math_context();m=args[0]
        with torch.no_grad():m.window_gate_scale.fill_(.8);m.fusion_scale.fill_(.3)
        _,stats=m(*args[1:],audit=True);a=m.last_audit;real=a['active_windows']
        x=torch.stack([args[2][int(b),pos] for b,pos in zip(args[6],args[7])])
        xr=x.square().mean(-1).sqrt()
        d=a['detail_injected'].square().mean(-1).sqrt();r=a['relevance_injected'].square().mean(-1).sqrt()
        total=a['injected'].square().mean(-1).sqrt()
        self.assertEqual(int(stats[0]),int(real.sum()))
        for idx,value in ((3,total),(25,d),(26,r),(27,d/xr),(28,r/xr),(29,a['centered_gate']),
                (30,a['centered_gate'].double().square()),(31,a['centered_gate'].abs())):
            torch.testing.assert_close(stats[idx],value[real].double().sum(),rtol=1e-7,atol=1e-10)
        pair=real&(d>1e-12)&(r>1e-12);nonzero=real&((d+r)>1e-12)
        cos=(a['detail_injected']*a['relevance_injected']).mean(-1)/(d*r).clamp_min(1e-24)
        torch.testing.assert_close(stats[32],cos[pair].double().sum())
        self.assertEqual(int(stats[33]),int(pair.sum()))
        torch.testing.assert_close(stats[34],(total/(d+r).clamp_min(1e-12))[nonzero].double().sum())
        self.assertEqual(int(stats[35]),int(nonzero.sum()))
        self.assertEqual(int(stats[38]),int(((r>1e-12)&real).sum()))
        self.assertTrue(bool(torch.isfinite(stats).all()))

    def test_relevance_uniform_retrieval_and_sample_isolation_with_learned_gate(self):
        args=self.math_context();m=args[0];m.force_uniform=True
        with torch.no_grad():m.window_gate_scale.fill_(.9)
        full,_=m(*args[1:],audit=True);a=copy.deepcopy(m.last_audit)
        self.assertLess(float(a['detail_injected'].abs().max()),3e-7)
        self.assertGreater(float(a['relevance_injected'].abs().max()),1e-6)
        raw=args[3].detach().clone();raw[2]*=-5
        average=raw.reshape(3,50,30,384).mean(2)
        changed,_=m(args[1],args[2],raw,args[4],average,*args[6:],audit=True)
        self.assertTrue(torch.equal(full[0],changed[0]))
        self.assertFalse(torch.equal(full[1],changed[1]))
        # Changing a second segment of the same sample cannot change the first
        # segment's centering when the query states are held fixed.
        raw=args[3].detach().clone();raw[1]*=4
        changed,_=m(args[1],args[2],raw,args[4],raw.reshape(3,50,30,384).mean(2),*args[6:])
        self.assertTrue(torch.equal(full[0,args[7][0]],changed[0,args[7][0]]))
