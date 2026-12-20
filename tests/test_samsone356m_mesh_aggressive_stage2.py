"""Real native32 MeSH math, labels, gradients, full data and DDP recovery."""
import copy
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
from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import contract,model,recurrent,data,optimization,checkpoint,preflight,train,staging,smoke
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture

def fixture(folder,rows=9):
    f=training_fixture(folder,rows);f.filtered=f.output;return f
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]

def source_fixture(text,path,published_sha=None):
    """Tiny real trained parent state under synthetic complete23086 metadata; no production file."""
    from samsone356m_mesh_l14_28x2_aggressive_init import checkpoint as pc,contract as parent,optimization as po,model as pm
    from test_samsone356m_mesh_aggressive import tiny_bundle as source_bundle
    wrapped,instance,audit=source_bundle(text)
    g=parent.geometry(1477384);opt=po.build_optimizer(wrapped,g)
    opt.zero_grad(set_to_none=True)
    wrapped(batch([10,20,30,0])).backward()
    torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad],1.)
    opt.step();po.set_lrs(opt,23086,g)
    # Explicit fixture: production-shape completion metadata with tiny real trained parameters.
    for state in opt.state.values():state['step'].fill_(23086)
    c=dict(recipe=parent.RECIPE,geometry=g,context_limit=8192,
        initialization={'sha256':published_sha or contract.PUBLISHED_SHA256},code='explicit tiny-parent completion fixture')
    value=pc.payload(wrapped,opt,c,23086,[checkpoint.rng_state(torch.device('cpu')) for _ in range(8)],pm.frozen_digest(wrapped))
    pc.validate(value,wrapped,opt,c,allow_complete=True)
    torch.save(value,path)
    return wrapped,instance,value

def tiny_bundle(text):
    native,instance,audit=parent_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    recurrent.install(native.text_model.model)
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    def test_stage1_model_only_transfer_inherits_all_learned_values_and_preserves_rng(self):
        from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import stage1_source
        path=self.folder/'stage1-23086.ckpt'
        source,_,saved=source_fixture(self.text,path)
        destination,_,_=tiny_bundle(self.text)
        rng=checkpoint.rng_state(torch.device('cpu'))
        with patch('torch.optim.AdamW',side_effect=AssertionError('source transfer must not construct optimizer')):
            transfer=stage1_source.restore_stage1(destination,str(path))
        after=checkpoint.rng_state(torch.device('cpu'))
        self.assertEqual(rng['python'],after['python']);self.assertTrue(torch.equal(rng['torch'],after['torch']))
        self.assertTrue(torch.equal(rng['numpy'][1],after['numpy'][1]))
        self.assertEqual(rng['numpy'][2:],after['numpy'][2:])
        for n,p in source.state_dict().items():self.assertTrue(torch.equal(p,destination.state_dict()[n]),n)
        with torch.no_grad():self.assertTrue(torch.equal(source(batch([10,20,0])),destination(batch([10,20,0]))))
        self.assertTrue(transfer['all_values_exact']);self.assertTrue(transfer['learned_routers_inherited'])
        for key in ('optimizer_loaded','scheduler_loaded','rng_loaded','data_cursor_loaded'):self.assertFalse(transfer[key])
        for name,r in destination.audio_lm.text_model.model.model.routers.items():
            self.assertTrue(bool(r.weight.ne(0).any()),name)
            self.assertFalse(torch.equal(r.bias,torch.tensor(contract.ROUTER_INIT_BIAS[name])),name)
        opt=optimization.build_optimizer(destination,contract.geometry(272824))
        self.assertFalse(opt.state);self.assertTrue(all(g['lr']==1e-6 for g in opt.param_groups))

    def test_source_model_rejects_wrong_schema_route_partial_freeze_tie_and_inventory(self):
        from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import stage1_source
        path=self.folder/'source.ckpt';_,_,saved=source_fixture(self.text,path)
        mutations=[lambda v:v.update(schema_version=451),lambda v:v.update(route='foreign'),
            lambda v:v.update(total_step=23085),lambda v:v.update(cursor=[1,11542]),
            lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.routers.read_0.weight' in n)),
            lambda v:v['state_dict']['audio_lm.sep_token'].add_(1),
            lambda v:v['state_dict'].__setitem__('audio_lm.text_model.model.lm_head.weight',v['state_dict']['audio_lm.text_model.model.lm_head.weight'].clone()+1),
            lambda v:v['optimizer_inventory'][0].pop()]
        for change in mutations:
            bad=copy.deepcopy(saved);change(bad);torch.save(bad,path)
            destination,_,_=tiny_bundle(self.text)
            with self.assertRaises(ValueError):stage1_source.restore_stage1(destination,path)

    def test_real_original451_source_rejected_and_aggressive453_recipe_not_relaxed(self):
        from test_samsone356m_mesh_stage2 import source_fixture as original_source
        from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import stage1_source
        path=self.folder/'source.ckpt'
        original_source(self.text,path)
        destination=tiny_bundle(self.text)[0]
        with self.assertRaisesRegex(ValueError,'schema453'):
            stage1_source.restore_stage1(destination,path)
        _,_,saved=source_fixture(self.text,path)
        self.assertEqual(saved['schema_version'],453)
        self.assertEqual(saved['stage'],'MESH')
        for change in ('recipe_bias','recipe_lr','checksum','epochs','initialization'):
            bad=copy.deepcopy(saved)
            if change=='recipe_bias':bad['contract']['recipe']['router_bias_init']['read_0']=[0.,4.8,1.85,-2.,-2.]
            elif change=='recipe_lr':bad['contract']['recipe']['peak_lr_by_role']['router']=4e-5
            elif change=='epochs':bad['epochs']=1
            elif change=='initialization':bad['contract']['initialization']['sha256']='0'*64
            if change!='checksum':bad['contract_sha256']=contract.digest(bad['contract'])
            else:bad['contract_sha256']='bad'
            torch.save(bad,path)
            with self.assertRaises(ValueError,msg=change):stage1_source.restore_stage1(destination,path)

    def test_original_stage2_math_sampling_optimizer_and_all4264_lrs_match_after_same_source(self):
        from samsone356m_mesh_l14_28x2_stage2 import contract as old,train as old_train,optimization as old_opt
        from test_samsone356m_mesh_stage2 import tiny_bundle as old_bundle
        _,_,saved=source_fixture(self.text,self.folder/'source.ckpt')
        current=tiny_bundle(self.text)[0];reference=old_bundle(self.text)[0]
        current.load_state_dict(saved['state_dict'],strict=True);reference.load_state_dict(saved['state_dict'],strict=True)
        for name in ('recurrent.py','initialization.py','optimization.py','smoke.py','native_text.py','native_preprocessing.py','data.py','model.py','train.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(old.PACKAGE/name).read_bytes(),name)
        self.assertEqual({k for k in old.RECIPE if old.RECIPE[k]!=contract.RECIPE[k]},{'route','initialization'})
        g=contract.geometry(272824)
        self.assertEqual(g,old.geometry(272824))
        self.assertEqual(contract.DECAYS,old.DECAYS)
        for step in range(4264):self.assertEqual(contract.lrs_at(step,g),old.lrs_at(step,g))
        for epoch in (0,1):
            order=train.epoch_order(33,epoch)
            self.assertEqual(order,old_train.epoch_order(33,epoch))
            for rank in range(8):
                self.assertEqual(train.update_indices(order,0,rank,contract.geometry(33)),old_train.update_indices(order,0,rank,old.geometry(33)))
        b=batch([10,20,30,0]);loss=current(b);other=reference(b)
        self.assertTrue(torch.equal(loss,other))
        loss.backward();other.backward()
        for n,p in current.named_parameters():
            q=dict(reference.named_parameters())[n]
            self.assertEqual(p.requires_grad,q.requires_grad)
            if p.grad is not None:self.assertTrue(torch.equal(p.grad,q.grad),n)
        opt=optimization.build_optimizer(current,g);refopt=old_opt.build_optimizer(reference,g)
        self.assertEqual(opt.state_dict(),refopt.state_dict())
        opt.step();refopt.step()
        for n,p in current.state_dict().items():self.assertTrue(torch.equal(p,reference.state_dict()[n]),n)

    def test_new_stage_schema_route_resume_and_owned_staging_are_separate(self):
        from samsone356m_mesh_l14_28x2_stage2 import contract as old
        self.assertEqual(contract.SCHEMA,456)
        self.assertNotEqual(contract.ROUTE,old.ROUTE)
        self.assertIn('formal_20261218_165837472741418',contract.DEFAULT_CHECKPOINT)
        self.assertIn('aggressive_init_5slot',contract.DEFAULT_CHECKPOINT)
        wrapped=tiny_bundle(self.text)[0];g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c=dict(recipe=contract.RECIPE,geometry=g)
        value=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(value['stage'],'MESH_AGGRESSIVE_STAGE2')
        self.assertEqual(checkpoint.validate(value,wrapped,opt,c),1)
        for key,bad_value in [('schema_version',451),('schema_version',453),('schema_version',454),('schema_version',455),
                              ('stage','MESH'),('stage','MESH_STAGE2'),('route',old.ROUTE)]:
            bad=copy.deepcopy(value);bad[key]=bad_value
            with self.assertRaises(ValueError,msg=(key,bad_value)):checkpoint.validate(bad,wrapped,opt,c)
        # Pure structural Linux path check; actual owner-token copying tested below.
        with patch.object(Path,'resolve',lambda p:p):
            own=Path('/dev/shm/samsone356m_mesh_aggressive_stage2_test')
            self.assertEqual(staging.validate_root(own),own)
            with self.assertRaises(ValueError):staging.validate_root('/dev/shm/samsone356m_mesh_stage2_test')

    def test_build_uses_source_checkpoint_and_separate_published_reference_without_reset(self):
        from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import initialization,stage1_source
        base=self.folder/'published-reference.ckpt';base.write_bytes(b'explicit offline constructor fixture')
        source_path=self.folder/'stage1.ckpt';pubsha=contract.identity(base)['sha256']
        source,_,saved=source_fixture(self.text,source_path,pubsha)
        calls=[]
        def constructor(args,**kw):
            self.assertEqual(Path(args.checkpoint),base);calls.append(str(args.checkpoint))
            native,instance,audit=parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            return instance,dict(audit,checkpoint_sha256=pubsha)
        args=SimpleNamespace(checkpoint=str(source_path),base_checkpoint=base,text_model_dir=str(self.text))
        with patch.object(initialization,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',pubsha),patch.object(stage1_source,'PUBLISHED_SHA256',pubsha):
            wrapped,_,audit=model.build(args,torch.device('cpu'))
        self.assertEqual(len(calls),1)
        self.assertEqual(audit['checkpoint_sha256'],contract.identity(source_path)['sha256'])
        self.assertFalse(audit['optimizer_created'])
        for n,p in source.state_dict().items():self.assertTrue(torch.equal(p,wrapped.state_dict()[n]),n)
        self.assertFalse(optimization.build_optimizer(wrapped,contract.geometry(272824)).state)

    def test_sealed_s2_original_recording_maps_and_no_audio_admission_or_500_limit(self):
        from test_samsone_s2_data_prepare import Fixture
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=Fixture(self.folder);f.rows=f.rows[:2]
        # Long but valid direct S2 answer; old500 code would reject it.
        row=f.rows[0];row['choices'][0]='a train is moving. '*160
        row['gold_choice']=row['choices'][0];row['answer']='a) '+row['gold_choice']
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        f.histories[0]['choices']=copy.deepcopy(row['choices'])
        f.save();f.run()
        with patch.object(AudioAuditor,'stat',side_effect=AssertionError('no admission audio stat')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no admission decode')):
            index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        self.assertEqual(len(records),2);self.assertGreater(records.seal['max_sequence_tokens'],500)
        expected=[str(f.mcqwav.resolve()),str(f.avwav.resolve())]
        self.assertEqual([records[i]['path'] for i in range(2)],expected)
        self.assertTrue(all('chunk' not in records[i]['path'] for i in range(2)))
        wrapped,instance,_=tiny_bundle(self.text)
        item=data.AudioDataset(records,instance)[records.seal['longest_row']]
        b=data.collate([item],self.tokenizer)
        probe=model.source_probe(wrapped,b)
        self.assertGreater(probe['sequence_tokens'],500)
        self.assertEqual(probe['layer_trace'],list(contract.TRACE))
        encoded=data.encode_record(f.rows[0],data.text_dataset(self.tokenizer))
        self.assertEqual(item[0]['post'],encoded['post']);self.assertEqual(item[0]['response'],encoded['response'])
        with self.assertRaisesRegex(ValueError,'no truncation'):
            data.encode_record(dict(f.rows[0],answer='word '*9000),data.text_dataset(self.tokenizer))

    def test_cpu_admission_real_source_transfer_and_s2_metadata_without_source_data_access(self):
        from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import initialization,stage1_source
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder,9)
        base=self.folder/'base.ckpt';base.write_bytes(b'offline source construction fixture')
        source_path=self.folder/'source.ckpt';sha=contract.identity(base)['sha256']
        source_fixture(self.text,source_path,sha)
        args=SimpleNamespace(data_dir=f.output,checkpoint=source_path,base_checkpoint=base,
            text_model_dir=str(self.text),whisper_dir=str(common.WHISPER_CONFIG_DIR),output_root=self.folder/'out',
            index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',
            resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        def construct(args,**kw):
            self.assertEqual(Path(args.checkpoint),base)
            native,instance,audit=parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            return instance,dict(audit,checkpoint_sha256=sha)
        with patch.object(initialization,'construct',side_effect=construct),patch.object(contract,'PUBLISHED_SHA256',sha),patch.object(stage1_source,'PUBLISHED_SHA256',sha),\
             patch.object(AudioAuditor,'stat',side_effect=AssertionError('no CPU audio scan')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no CPU audio decode')):
            config=preflight.prepare(args)
        self.assertEqual(config['contract']['geometry']['rows'],9)
        self.assertEqual(config['contract']['initialization'],contract.identity(source_path))
        self.assertEqual(config['contract']['base_initialization'],contract.identity(base))
        self.assertEqual(config['resume_step'],0)
        self.assertTrue(config['model_audit']['stage1_transfer']['all_values_exact'])


    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-mesh-agg-s2-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def test_install_preserves_all_values_parameter_objects_and_exact_router_initialization(self):
        native,instance,_=parent_bundle(self.text,wrap=False)
        before={n:p.detach().clone() for n,p in native.state_dict().items()}
        objects=dict(native.named_parameters());core=recurrent.install(native.text_model.model)
        for n,p in before.items():self.assertTrue(torch.equal(p,native.state_dict()[n]),n)
        for n,p in objects.items():self.assertIs(p,dict(native.named_parameters())[n])
        self.assertEqual(len({id(r) for r in core.routers.values()}),6)
        for name,r in core.routers.items():
            self.assertEqual(int(r.weight.count_nonzero()),0)
            self.assertTrue(torch.equal(r.bias,torch.tensor(contract.ROUTER_INIT_BIAS[name])))
        with self.assertRaises(ValueError):recurrent.install(native.text_model.model)

    def test_independent_five_slot_equations_queries_and_full_gradients(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
        core.audit_mode=True
        # Nonzero weights make input-vs-output query errors observable.
        with torch.no_grad():
            for router in core.routers.values():router.weight.normal_(0,.03)
        x=torch.randn(2,7,16,requires_grad=True);mask=torch.tensor([[1]*7,[1]*5+[0]*2])
        actual=core(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        a=core.last_audit
        self.assertTrue(torch.equal(a['initial_memory'][:,0],x.detach()*mask[:,:,None]))
        self.assertEqual(int(a['initial_memory'][:,1:].count_nonzero()),0)
        for i in range(2):
            for name in (f'write_{i}','read_0' if i==0 else 'read_final'):
                self.assertTrue(torch.equal(a[name+'_query'],a[f'core{i}_input']))
        positions=torch.arange(7);pos=positions[None,:]
        causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,
            cache_position=positions,past_key_values=None,position_ids=pos)
        rope=core.rotary_emb(x,pos);valid=mask[:,:,None];h=x*valid
        slots=[h]+[torch.zeros_like(h) for _ in range(4)]
        def route(name,q):
            r=core.routers[name]
            return torch.softmax(torch.nn.functional.linear(q,r.weight,r.bias),-1)
        def write(value,w):
            return [s+value*w[:,:,i:i+1] for i,s in enumerate(slots)]
        def read(w):return sum(s*w[:,:,i:i+1] for i,s in enumerate(slots))*valid
        def blocks(h,ids):
            for i in ids:h=core.layers[i](h,attention_mask=causal,position_ids=pos,
                past_key_value=None,cache_position=positions,position_embeddings=rope)*valid
            return h
        h=blocks(h,range(13));slots=write(h,route('write_pre',h));h=read(route('read_pre',h))
        for i in range(2):
            entry=h;value=blocks(entry,range(13,28))
            slots=write(value,route(f'write_{i}',entry))
            h=read(route('read_0' if i==0 else 'read_final',entry))
        expected=core.norm(blocks(h,range(28,32)))*valid
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        params=[x,*[p for p in core.parameters() if p.requires_grad]]
        ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True)
        ge=torch.autograd.grad(expected.square().mean(),params)
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=3e-4,atol=1e-6)
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        core.audit_mode=False;core.last_audit={}

    def test_native_labels_causality_all32_and_router_gradients_frozen_roles(self):
        wrapped,_,_=tiny_bundle(self.text);b=batch([10,20,30,0])
        result=model.source_probe(wrapped,b)
        self.assertEqual(result['layer_trace'],list(contract.TRACE))
        wrapped(b).backward();report=model.gradient_audit(wrapped,detailed=True)
        self.assertTrue(all(v>0 for v in report['roles'].values()))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))
        core=wrapped.audio_lm.text_model.model.model
        with self.assertRaises(ValueError):core(inputs_embeds=torch.ones(1,2,16),attention_mask=torch.ones(1,2),use_cache=True)
        self.assertIs(wrapped.audio_lm.text_model.embedding_layer.weight,wrapped.audio_lm.text_model.model.lm_head.weight)

    def test_microbatch_mean_objective_and_three_curves_not_global_token_ce(self):
        wrapped,_,_=tiny_bundle(self.text);reference=copy.deepcopy(wrapped);g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g);refopt=optimization.build_optimizer(reference,g)
        items=[batch([10,20,0]),batch([10,30,40,50,60,0])]
        losses=[reference(b) for b in items];objective=sum(losses)/2
        objective.backward();torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.);refopt.step()
        loss,_,routes=local_update(wrapped,items,[True,True],opt)
        self.assertAlmostEqual(loss,float(objective.detach()),places=5)
        weighted=(float(losses[0].detach())*2+float(losses[1].detach())*5)/7
        self.assertGreater(abs(loss-weighted),1e-7)
        for n,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        self.assertEqual(set(routes),set(contract.ROUTER_INIT_BIAS))
        for v in routes.values():self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)
        prod=contract.geometry(272824)
        self.assertEqual((prod['total_steps'],prod['warmup_steps'],prod['last_update_rows']),(4264,214,56))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,prod,role),1e-6)
            self.assertEqual(contract.lr_at(213,prod,role),peak)
            self.assertAlmostEqual(contract.lr_at(4263,prod,role),peak*.1,places=14)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),5)

    def test_production960_meta_inventory_only28830_new_parameters(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(config)
        original=sum(p.numel() for p in lm.model.parameters())
        mesh=recurrent.MeshDecoder(lm.model)
        self.assertEqual(sum(p.numel() for p in mesh.parameters())-original,28830)
        self.assertEqual(len(mesh.layers),32)
        self.assertTrue(all(tuple(r.weight.shape)==(5,960) for r in mesh.routers.values()))



    def test_checkpoint_rejects_foreign_schema_bad_moments_and_named_lr(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        value=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(value,wrapped,opt,c),1)
        for mutate in (lambda x:x.update(schema_version=451),
                       lambda x:x['scheduler']['next_lrs'].update(router=3.),
                       lambda x:x['optimizer']['state'].pop(next(iter(x['optimizer']['state'])))):
            bad=copy.deepcopy(value);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)

    def test_longest_probe_exact_model_rng_restore_and_fresh_formal_moments(self):
        wrapped,instance,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,4)
        class Dataset:
            records=SimpleNamespace(seal={'longest_row':0})
            def __getitem__(self,i):
                return {'pre':[],'post':[10,20,0],'response':[0,1,1]}, {'input_features':torch.ones(1,50,384)*.2}
        before={n:p.clone() for n,p in wrapped.state_dict().items()};rng=torch.get_rng_state().clone()
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
            result=smoke.node_smoke(LocalDDP(wrapped),Dataset(),self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(result['state_rng_restored']);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(p,wrapped.state_dict()[n]) for n,p in before.items()))
        self.assertFalse(optimization.build_optimizer(wrapped,g).state)

    def launch(self,config,stop=None,mode=None):
        path=self.folder/'config.json';path.write_text(json.dumps(config))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_mesh_aggressive_stage2_cpu_worker.py'),str(path)]
                if mode:command.append(mode)
                elif stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-16000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()

    def test_real_two_rank_micro_mean_unequal_target_lengths_and_empty_rank(self):
        output=self.folder/'reference.json'
        self.launch({'text_model_dir':str(self.text),'reference_output':str(output)},mode='reference')
        self.assertEqual(json.loads(output.read_text())['status'],'PASS')

    def test_two_epoch_full_trainer_tail_and_mid_epoch_boundary_resume(self):
        f=fixture(self.folder,33);index=data.build_index(f.filtered,self.text,self.folder/'cache');seal=data.verify_index(index)
        source_path=self.folder/'stage1-source.ckpt'
        source_fixture(self.text,source_path)
        g=contract.geometry(33,2,4,4)
        c=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],
            dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.filtered),text_model_dir=str(self.text),
            output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,
            test_source_checkpoint=str(source_path))
        self.launch(config)
        final=torch.load(Path(config['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2):
            split=dict(config,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            saved=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(saved),resume_step=stop,resume_identity=contract.identity(saved))
            self.launch(split)
            run=Path(split['output_root'])/'formal';report=json.loads((run/'training_report.json').read_text())
            self.assertTrue(report['complete_all_epochs_coverage']);self.assertEqual(report['total_training_rows'],66)
            actual=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
            for n,p in final['state_dict'].items():torch.testing.assert_close(p,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,s in final['optimizer']['state'].items():
                for n,p in s.items():torch.testing.assert_close(p,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)

    def test_staging_missing_size_raw_bytes_owner_and_source_change(self):
        f=fixture(self.folder,9);index=data.build_index(f.filtered,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close);root=self.folder/'stage'
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(staging,'remaining_memory',return_value=None):
            stager=staging.Stager(records,root,'owner',2);stager.thread.join();stager.close()
            self.assertIsNone(stager.error);self.assertTrue(stager.complete)
            for path in stager.entries:self.assertEqual(Path(path).read_bytes(),(root/staging.local_name(path)).read_bytes())
            with self.assertRaises(ValueError):staging.cleanup(root,'other')
            staging.cleanup(root,'owner')
            with patch.object(staging,'remaining_memory',return_value=0):
                with self.assertRaises(RuntimeError):staging.Stager(records,root,'small',2)
                staging.cleanup(root,'small')

    def test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/'run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh').read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in ('physical32 logical47 slots5 routers6 params28830','GBS128 micro4 GA4','microbatch_mean_CE','model--step-23086.ckpt'):
            self.assertIn(value,result.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt'
        env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        args=capture.read_text().splitlines();self.assertEqual(args.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(args[args.index(key)+1],value)


    def test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        binaries=self.folder/'bin';binaries.mkdir()
        activate=self.folder/'conda/etc/profile.d/conda.sh';activate.parent.mkdir(parents=True)
        activate.write_text('conda() { return 0; }\n',newline='\n')
        (binaries/'python').write_text('#!/usr/bin/env bash\nif [[ "$*" == *"print(load_sealed"* ]]; then printf "%s\\n" "$OUT_ROOT"; fi\nprintf "%s\\n" "$@" >> "$CAPTURE"\n',newline='\n')
        (binaries/'torchrun').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\nexit 7\n',newline='\n')
        (binaries/'flock').write_text('#!/usr/bin/env bash\nexit 0\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'calls'
        env={**os.environ,'RSMOL_CONDA_BASE':activate.parents[2].as_posix(),
            'CAPTURE':capture.as_posix(),'OUT_ROOT':(self.folder/'outer with spaces').as_posix()}
        result=subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            'test',binaries.as_posix(),(contract.PACKAGE/'run.sh').as_posix(),'config with spaces'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,7,result.stderr)
        calls=capture.read_text().splitlines()
        for value in ('--nproc_per_node=8','samsone356m_mesh_l14_28x2_aggressive_init_stage2.train','--cleanup','--token'):
            self.assertIn(value,calls)
