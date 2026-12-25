"""Two exact init214 model restores and full8-task fixtures; remote assets not loaded."""
import ast
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch

import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_joint4_v2a_init214_eval import registry,arguments,runtime,data,legacy_data,pro_data,pro_scoring,storage,benchmark,scoring,score,submit,preflight,summarize,query,repool,repool_query,source
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_joint4_v2a_init214_eval'


def instance(key,backend='sdpa'):
    obj=native_tests.instance(backend);lm=obj.model.text_model.model
    lm.config.max_position_embeddings=8192;lm.config.use_cache=False;lm.generation_config.use_cache=False
    spec=registry.MODELS[key];module=importlib.import_module(spec['package']+'.recurrent')
    core=module.install(lm,obj.model.projector)
    with torch.no_grad():
        for router in core.routers.values():router.weight.normal_(0,.02);router.bias.add_(.125)
        branch=core.repool
        branch.projector2.linear1.weight.add_(.007);branch.gamma_logit.fill_(.43);branch.query_norm.weight.fill_(.73)
        branch.fusion_scale.copy_(torch.tensor([.3,-.4,.7,.2]))
        branch.window_gate_scale.copy_(torch.tensor([.9,-.5,.4,1.1]));branch.window_gate_bias.copy_(torch.tensor([.2,-.3,.7,-.4]))
    obj._joint4_v2a_init214_eval_model=key;obj.model.eval().requires_grad_(False)
    return obj


def context_for(obj,length):
    raw=torch.randn(1,1500,384)
    context,_=repool.context(raw,[3216],raw.reshape(1,50,30,384).mean(2))
    context['query_regions']=torch.full((1,length),-2,dtype=torch.long)
    context['query_regions'][:,51:53]=-1
    if length>53:context['query_regions'][:,53:]=0
    return context


def real_instance(key,backend='sdpa'):
    from transformers import LlamaForCausalLM
    from test_samsone356m_suffix_kv_eval import real_tokens
    from samsone.models.audio.encoders import AudioEncoderWithPooling
    from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
    obj=instance(key,backend);cfg=copy.deepcopy(obj.model.text_model.model.config)
    cfg.vocab_size=34111;lm=LlamaForCausalLM(cfg).float().eval();lm.set_attn_implementation(backend);lm.generation_config.use_cache=False
    obj.model.text_model.model=lm;obj.model.text_model.embedding_layer=lm.get_input_embeddings()
    importlib.import_module(registry.MODELS[key]['package']+'.recurrent').install(lm,obj.model.projector)
    tokenizer,reverse,_=real_tokens();tokenizer.pad_token=tokenizer.eos_token
    obj.model.text_model.tokenizer=tokenizer;obj._original_to_pruned_token_id=reverse
    obj.model.text_model.tokens_map={v:k for k,v in reverse.items()}
    class Raw(torch.nn.Module):
        def forward(self,features):
            source=features['input_features'];n=source.shape[0]
            raw=source.reshape(n,-1).mean(-1)[:,None,None]+torch.arange(1500)[None,:,None]*.001+torch.arange(384)[None,None,:]*.0001
            return raw.float(),torch.ones(n,1500)
    obj.model.audio_encoder=AudioEncoderWithPooling(Raw(),FixedLengthAudioEmbeddingsPooler())
    obj.max_new_tokens=100;obj.model.eval().requires_grad_(False)
    return obj


def structured(question,choices):
    from samsone_stage1.dataset import helpers
    mmau,_=helpers()
    return dict(id='structured_fixture',row_index=0,question=question,choices=choices,prompt=mmau.build_fixed_order_prompt(question,choices))


def payload(key,initial=None):
    spec=registry.MODELS[key];obj=instance(key);contract,model=runtime.training_modules(key)
    cp=importlib.import_module(spec['package']+'.checkpoint');optimization=importlib.import_module(spec['package']+'.optimization')
    wrapped=model.TrainingModel(obj.model).eval();g=contract.geometry(272824);step=spec['step']
    opt=optimization.build_optimizer(wrapped,g,0 if step==4264 else 4264)
    projected,mask=obj.model.projector(torch.randn(1,55,384),torch.ones(1,55))
    lm=obj.model.text_model.model
    lm(inputs_embeds=projected,attention_mask=mask,use_cache=False,**context_for(obj,55)).logits.square().mean().backward();opt.step()
    # One real optimizer update; production cursor/step counts below are
    # explicitly synthetic metadata, never claimed to be4264/8528 updates.
    if step==4264:opt=optimization.start_phase2(wrapped,opt,g,4264)
    else:
        optimization.set_lrs(opt,step,g)
        for state in opt.state.values():state['step'].fill_(4264)
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=g,context_limit=8192,
        initialization=initial or dict(bytes=456,sha256=common.sha('original214_fixture')),
        code=registry.CONTRACTS[spec['variant']]['training_code'],dataset_seal='a'*64)
    saved=cp.payload(wrapped,opt,c,step,[cp.rng_state(torch.device('cpu')) for _ in range(8)],model.frozen_digest(wrapped))
    cp.validate(saved,wrapped,opt,c,allow_complete=True)
    saved['state_dict']={n:v.detach().clone() for n,v in saved['state_dict'].items()}
    return obj,saved


def source_fixture(saved,key,folder):
    training,implementation=runtime.training_modules(key);spec=registry.SOURCE
    obj=instance(key);model=implementation.TrainingModel(obj.model).eval()
    optimization=importlib.import_module(registry.MODELS[key]['package']+'.optimization')
    cp=importlib.import_module(registry.MODELS[key]['package']+'.checkpoint')
    g=training.geometry(272824);opt=optimization.build_optimizer(model,g)
    projected,mask=obj.model.projector(torch.randn(1,57,384),torch.ones(1,57))
    obj.model.text_model.model(inputs_embeds=projected,attention_mask=mask,use_cache=False,**context_for(obj,57)).logits.square().mean().backward();opt.step()
    optimization.set_lrs(opt,214,g)
    for state in opt.state.values():state['step'].fill_(214)
    c=dict(recipe=copy.deepcopy(spec['recipe']),geometry=g,context_limit=8192,code=spec['code'],dataset_seal='a'*64,
        initialization=dict(bytes=123,sha256=registry.PUBLISHED_SHA256))
    # Actual producer tiny-model update; original214 cursor/old recipe are
    # explicit synthetic source metadata, not214 production optimizer updates.
    value=cp.payload(model,opt,c,214,[cp.rng_state(torch.device('cpu')) for _ in range(8)],implementation.frozen_digest(model))
    cp.validate(value,model,opt,c,allow_complete=True)
    value['route']=spec['route'];value['stage']=spec['stage']
    path=folder/'original505-step214.ckpt';torch.save(value,path)
    saved['contract']['initialization']=training.identity(path);saved['contract_sha256']=training.digest(saved['contract'])
    return path


def source_construct(a,**kw):
    obj=native_tests.instance();obj.model.text_model.model.config.max_position_embeddings=8192
    receipt=runtime.source_constructor.load_checkpoint(obj.model,a.checkpoint)
    return obj,dict(original_tests.MODEL,checkpoint_sha256=receipt['source_identity']['sha256'],**receipt)


def recorded_admission(identity):
    return dict(status='PASS',source_schema=505,source_step=214,source_route=registry.SOURCE['route'],source_code=registry.SOURCE['code'],
        source_identity=identity,source_contract_snapshot_sha256=common.sha(registry.SOURCE),source_dataset_seal='a'*64,
        published_ancestor_sha256=registry.PUBLISHED_SHA256,source_model_loaded_for_construction=True,source_training_state_restored=False)


class RestoreChecks:
    key=None

    def test_01_actual_producer_full_state_model_only_restore(self):
        key=self.key;spec=registry.MODELS[key]
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);trained,saved=payload(key);initial=source_fixture(saved,key,folder)
            source_before=initial.read_bytes();target=folder/f"model--step-{spec['step']}.ckpt"
            torch.save(saved,target)
            a=arguments.parse(['--model',key,'--benchmark','mmau','--checkpoint',str(target),'--initial-checkpoint',str(initial)])
            with contextlib.ExitStack() as stack:
                implementation=runtime.training_modules(key)[1]
                stack.enter_context(patch.object(implementation,'build',side_effect=AssertionError('training build in eval')))
                stack.enter_context(patch.object(implementation,'TrainingModel',side_effect=AssertionError('training wrapper in eval')))
                views=importlib.import_module(spec['package']+'.epoch_views')
                for name in ('select_view','all_views','orders'):stack.enter_context(patch.object(views,name,side_effect=AssertionError('training permutation in eval')))
                stack.enter_context(patch.object(runtime.source_constructor,'construct',new=source_construct))
                stack.enter_context(patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval optimizer created')))
                obj,audit=runtime.construct(a)
            r=audit['s2_restore'];registry.validate_restored(r,key)
            self.assertEqual(initial.read_bytes(),source_before);self.assertEqual(r['source_admission']['source_step'],214)
            self.assertEqual(r['schema_version'],505);self.assertEqual(r['named_groups'],11)
            self.assertEqual(r['step'],spec['step']);self.assertEqual(r['training_phase'],registry.phase(key))
            self.assertTrue(r['target_only_for_inference']);self.assertFalse(r['optimizer_restored'])
            self.assertFalse(r['rng_restored']);self.assertFalse(r['training_cursor_restored'])
            for name,value in registry.training_fields(key).items():self.assertEqual(r[name],value)
            for name,value in obj.model.state_dict().items():self.assertTrue(torch.equal(value,saved['state_dict']['audio_lm.'+name]),name)
            self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
            self.assertTrue(all(not m.training for m in obj.model.modules()))
            # Actual constructor loads source model; final target must dominate.
            old=torch.load(initial,weights_only=True,mmap=True)['state_dict']
            self.assertFalse(torch.equal(old['audio_lm.projector.linear1.weight'],saved['state_dict']['audio_lm.projector.linear1.weight']))

    def test_02_wrong_contract_and_corrupt_state_rejected_before_mutation(self):
        key=self.key;_,saved=payload(key);training,_=runtime.training_modules(key)
        runtime.checkpoint_contract(saved,key)
        for field,value in [('schema_version',457),('stage','wrong'),('route','wrong'),('total_step',2132),('cursor',[1,0]),('epochs',3),('precision','bfloat16'),('autocast',True)]:
            bad=copy.deepcopy(saved);bad[field]=value
            with self.assertRaises(ValueError,msg=field):runtime.checkpoint_contract(bad,key)
        for kind in ('initialization','base','geometry','recipe','scheduler','training_seed','training_view','experiment'):
            bad=copy.deepcopy(saved)
            if kind=='initialization':bad['contract']['initialization']['sha256']='invalid'
            elif kind=='base':bad['contract']['base_initialization']=dict(bad['contract']['initialization'])
            elif kind=='geometry':bad['contract']['geometry']['rows']=100
            elif kind=='recipe':bad['contract']['recipe']['peak_lr_by_phase']['1']['core_decay']=1e-9
            elif kind=='training_seed':bad['contract']['recipe']['seed']=777
            elif kind=='training_view':bad['contract']['recipe']['text_view_policy']={'epoch1':'original','epoch2':'wrong'}
            elif kind=='experiment':bad['contract']['recipe']['experiment_id']='other'
            else:bad['scheduler']['phase_step']=99
            bad['contract_sha256']=training.digest(bad['contract'])
            with self.assertRaises(ValueError,msg=kind):runtime.checkpoint_contract(bad,key)
        target=instance(key).model;before={n:v.clone() for n,v in target.state_dict().items()}
        for kind in ('missing','extra','shape','dtype','nan','frozen','tie','inventory','digest'):
            bad=copy.deepcopy(saved);name='audio_lm.projector.linear1.weight'
            if kind=='missing':bad['state_dict'].pop(name)
            elif kind=='extra':bad['state_dict']['audio_lm.unexpected']=torch.ones(1)
            elif kind=='shape':bad['state_dict'][name]=torch.ones(1)
            elif kind=='dtype':bad['state_dict'][name]=bad['state_dict'][name].bfloat16()
            elif kind=='nan':bad['state_dict'][name][0,0]=float('nan')
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
            elif kind=='tie':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
            elif kind=='inventory':bad['optimizer_inventory'][0].pop()
            else:bad['frozen_sha256']='wrong'
            with self.assertRaises(ValueError,msg=kind):runtime.restore_state(target,bad,key)
            self.assertTrue(all(torch.equal(v,target.state_dict()[n]) for n,v in before.items()))

    def test_03_independent_reference_eager_sdpa_and_decoder_inventory(self):
        for backend in ('eager','sdpa'):
            obj=instance(self.key,backend)
            architecture=runtime.audit_architecture(obj.model.text_model.model,self.key)
            self.assertEqual(architecture['memory_slots'],registry.MODELS[self.key]['slots'])
            for length in (55,73,155):
                x=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long)
                with torch.inference_mode():result=runtime.full_prefix_reference(obj,x,mask,context=context_for(obj,length))
                self.assertEqual(result['status'],'PASS');self.assertTrue(result['argmax_equal'])
        if registry.MODELS[self.key]['kind']=='native':
            obj.model.text_model.model.model.extra=torch.nn.Linear(16,16)
            with self.assertRaises(ValueError):runtime.audit_architecture(obj.model.text_model.model,self.key)


class A4264Restore(RestoreChecks,unittest.TestCase):key='v2a_init214_step4264'
class A8528Restore(RestoreChecks,unittest.TestCase):key='v2a_init214_step8528'


class SourceChecks(unittest.TestCase):
    def test_original214_overwrites_bf16_nan_skeleton_and_ignores_source_optimizer_rng(self):
        key='v2a_init214_step4264';_,saved=payload(key);training,_=runtime.training_modules(key)
        with tempfile.TemporaryDirectory() as temp:
            path=source_fixture(saved,key,Path(temp));value=torch.load(path,weights_only=True)
            value['optimizer']={'explicit_invalid_ignored_training_state':True};value['random_state_by_rank']='ignored'
            torch.save(value,path);saved['contract']['initialization']=training.identity(path)
            source.verify(types.SimpleNamespace(model=key,initial_checkpoint=path),saved)
            obj=native_tests.instance();obj.model.bfloat16()
            with torch.no_grad():
                for p in obj.model.parameters():p.fill_(float('nan'))
            with patch.object(torch.optim,'AdamW',side_effect=AssertionError('source training state used')):
                audit=runtime.source_constructor.load_checkpoint(obj.model,path)
            self.assertTrue(audit['all_model_values_inherited']);self.assertFalse(audit['independent_projector_copied'])
            for name,tensor in obj.model.state_dict().items():self.assertTrue(torch.equal(tensor,value['state_dict']['audio_lm.'+name]),name)
            core=obj.model.text_model.model.model
            self.assertFalse(torch.equal(core.repool.projector2.linear1.weight,obj.model.projector.linear1.weight))
            self.assertNotEqual(core.repool.projector2.linear1.weight.data_ptr(),obj.model.projector.linear1.weight.data_ptr())
    def test_original214_exact_snapshot_new505_rejected_and_no_source_writes(self):
        for key in registry.MODELS:
            _,saved=payload(key)
            with tempfile.TemporaryDirectory() as temp:
                path=source_fixture(saved,key,Path(temp));before=path.read_bytes()
                a=types.SimpleNamespace(model=key,initial_checkpoint=path)
                admission=source.verify(a,saved);self.assertEqual(admission,recorded_admission(saved['contract']['initialization']))
                self.assertEqual(path.read_bytes(),before)
                bad=copy.deepcopy(saved);bad['contract']['recipe']=registry.SOURCE['recipe']
                training,_=runtime.training_modules(key);bad['contract_sha256']=training.digest(bad['contract'])
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)
                path.write_bytes(before+b'changed')
                with self.assertRaises(ValueError):source.verify(a,saved)

    def test_source_corrupt_header_inventory_frozen_state_ancestor_and_identity_race_rejected(self):
        key='v2a_init214_step4264';_,saved=payload(key);training,_=runtime.training_modules(key)
        with tempfile.TemporaryDirectory() as temp:
            path=source_fixture(saved,key,Path(temp));original=torch.load(path,weights_only=True)
            a=types.SimpleNamespace(model=key,initial_checkpoint=path)
            for kind in ('route','step','recipe','revision','code','geometry','phase','scheduler','dataset','inventory','frozen','nan','missing','ancestor','tie'):
                bad=copy.deepcopy(original);target=copy.deepcopy(saved)
                if kind=='route':bad['route']=training.ROUTE
                elif kind=='step':bad['total_step']=4264
                elif kind=='recipe':bad['contract']['recipe']['seed']=777
                elif kind=='revision':bad['contract']['recipe']=training.RECIPE
                elif kind=='code':bad['contract']['code']='0'*64
                elif kind=='geometry':bad['contract']['geometry']['rows']=1
                elif kind=='phase':bad['training_phase']={'phase_id':2,'phase_step':0}
                elif kind=='scheduler':bad['scheduler']=saved['scheduler']
                elif kind=='dataset':bad['contract']['dataset_seal']='0'*64
                elif kind=='inventory':bad['optimizer_inventory'][0].pop()
                elif kind=='frozen':bad['frozen_sha256']='0'*64
                elif kind=='nan':bad['state_dict']['audio_lm.projector.linear1.weight'][0,0]=float('nan')
                elif kind=='missing':bad['state_dict'].pop('audio_lm.text_model.model.model.repool.gamma_logit')
                elif kind=='ancestor':bad['contract']['initialization']['sha256']='0'*64
                else:bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                bad['contract_sha256']=training.digest(bad['contract']);torch.save(bad,path)
                target['contract']['initialization']=training.identity(path)
                with self.assertRaises(ValueError,msg=kind):source.verify(a,target)
            torch.save(original,path);identity=training.identity(path);saved['contract']['initialization']=identity
            with patch.object(training,'identity',side_effect=[identity,dict(bytes=1,sha256='0'*64)]),self.assertRaises(ValueError):source.verify(a,saved)

    def test_constructor_refuses_wrong_source_before_target_load_and_does_not_restore_source_training_state(self):
        key='v2a_init214_step8528';_,saved=payload(key);training,_=runtime.training_modules(key)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);path=source_fixture(saved,key,folder);target=folder/'model--step-8528.ckpt';torch.save(saved,target)
            a=arguments.parse(['--model',key,'--benchmark','adqa','--checkpoint',str(target),'--initial-checkpoint',str(path)])
            source_before=path.read_bytes()
            with patch.object(runtime.source_constructor,'construct',new=source_construct), \
                 patch.object(torch.optim,'AdamW',side_effect=AssertionError('source optimizer restored/created')):
                _,audit=runtime.construct(a)
            self.assertEqual(path.read_bytes(),source_before);self.assertFalse(audit['s2_restore']['source_admission']['source_training_state_restored'])
            for field in ('optimizer_restored','scheduler_restored','rng_restored','training_cursor_restored'):
                self.assertFalse(audit['s2_restore'][field])
            bad=copy.deepcopy(saved);bad['contract']['initialization']['sha256']='0'*64;bad['contract_sha256']=training.digest(bad['contract']);torch.save(bad,target)
            with patch.object(runtime.source_constructor,'construct',side_effect=AssertionError('must reject before construct')),self.assertRaises(ValueError):runtime.construct(a)

    def test_source_output_protection_and_saved_lineage_model_free_validation(self):
        for key in registry.MODELS:
            _,saved=payload(key)
            restored=runtime.checkpoint_contract(saved,key)
            restored.update(source_admission=recorded_admission(saved['contract']['initialization']),target_only_for_inference=True)
            registry.validate_restored(restored,key)
            for field,value in [('source_step',4264),('source_schema',506),('source_route','wrong'),('source_code','0'*64),
                    ('source_dataset_seal','0'*64),('published_ancestor_sha256','0'*64),('source_model_loaded_for_construction',False),
                    ('source_training_state_restored',True),('source_identity',dict(bytes=1,sha256='0'*64)),('source_contract_snapshot_sha256','0'*64)]:
                bad=copy.deepcopy(restored);bad['source_admission'][field]=value
                with self.assertRaises(ValueError,msg=field):registry.validate_restored(bad,key)
            with self.assertRaises(ValueError):arguments.parse(['--model',key,'--benchmark','adqa','--output-dir',str(registry.INITIAL.parent/'bad')])
            with self.assertRaises(ValueError):arguments.parse(['--model',key,'--benchmark','adqa','--output-dir',str(registry.INITIAL.parent.parent.parent/'new-output')])
            with self.assertRaises(ValueError):arguments.parse(['--model',key,'--benchmark','adqa','--output-dir',str(registry.checkpoint(key).parent.parent.parent/'new-output')])
            fields=registry.training_fields(key)
            self.assertEqual(fields['inherited_source_rows'],214*128)
            self.assertEqual(fields['total_training_rows_with_inherited_source'],27392+272824*(registry.MODELS[key]['step']//2132))


class PhaseChecks(unittest.TestCase):
    def test_exact_boundary_and_final_phase_headers_and_recorded_cpu_admission(self):
        for key,spec in registry.MODELS.items():
            _,saved=payload(key);training,_=runtime.training_modules(key)
            r=runtime.checkpoint_contract(saved,key)
            self.assertEqual(r['training_phase'],dict(phase_id=2,phase_step=spec['step']-4264))
            self.assertEqual(r['cursor'],[spec['step']//2132,0]);self.assertEqual(saved['epochs'],4)
            if spec['step']==4264:
                self.assertEqual(saved['optimizer']['state'],{})
                self.assertEqual(set(saved['scheduler']['next_lrs'].values()),{1e-6})
            else:self.assertTrue(saved['optimizer']['state'])
            for field,value in [('training_phase',{'phase_id':1,'phase_step':4264}),('text_epochs',[3,4]),('cursor',[0,0]),
                    ('scheduler',{'completed_updates':spec['step'],'next_lrs':training.lrs_at(spec['step'],saved['contract']['geometry'])})]:
                bad=copy.deepcopy(saved);bad[field]=value
                with self.assertRaises(ValueError,msg=(key,field)):runtime.checkpoint_contract(bad,key)
            bad=copy.deepcopy(saved);bad['contract']['code']='0'*64;bad['contract_sha256']=training.digest(bad['contract'])
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)
            if spec['step']==4264:
                bad=copy.deepcopy(saved);bad['optimizer']['state'][0]={'step':torch.tensor(4264.)}
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)
            r.update(source_admission=recorded_admission(r['initialization_recorded']),target_only_for_inference=True)
            registry.validate_restored(r,key)
            for field,value in [('step',2132),('cursor',[4,0] if spec['step']==4264 else [2,0]),('training_phase',{}),
                    ('training_code_recorded','0'*64),('optimizer_restored',True),('target_only_for_inference',False)]:
                wrong=copy.deepcopy(r);wrong[field]=value
                with self.assertRaises(ValueError,msg=(key,field)):registry.validate_restored(wrong,key)

    def test_saved4264_allowed_with_later_sibling_no_full_training_resume_or_optimizer(self):
        key='v2a_init214_step4264';_,saved=payload(key)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);initial=source_fixture(saved,key,folder)
            early=folder/'model--step-4264.ckpt';torch.save(saved,early)
            (folder/'model--step-8528.ckpt').write_bytes(b'newer sibling deliberately never read')
            a=arguments.parse(['--model',key,'--benchmark','adqa','--checkpoint',str(early),'--initial-checkpoint',str(initial)])
            with patch.object(runtime.source_constructor,'construct',new=source_construct),patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval optimizer created')):
                obj,audit=runtime.construct(a)
            self.assertEqual(audit['s2_restore']['step'],4264);self.assertFalse(audit['s2_restore']['training_cursor_restored'])


class BranchInputs(unittest.TestCase):
    def test_uniform_local_weights_keep_native_padding_and_empty_windows_unchanged(self):
        obj=instance('v2a_init214_step4264');m=obj.model.text_model.model.model.repool
        ctx=context_for(obj,73);h=torch.randn(1,73,16);entry=torch.randn_like(h)
        with torch.inference_mode():
            m.force_uniform=True
            delta,_=m(h,entry,ctx['audio_raw'],ctx['audio_valid_frames'],ctx['audio_average'],ctx['audio_assignment'],ctx['audio_positions'],ctx['query_regions'],audit=True)
            torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=2e-6)
            torch.testing.assert_close(m.last_audit['conditioned'],ctx['audio_average'],rtol=0,atol=2e-6)
            m.force_uniform=False
        self.assertNotIn('v',dict(m.named_children()));self.assertNotIn('o',dict(m.named_children()))
        self.assertFalse(hasattr(m,'relevance_vector'));self.assertFalse(hasattr(m,'relevance_gamma_logit'))
    def test_original_body_question_whole_bpe_query_empty_unicode_gold_blind_and_suffix(self):
        for key in registry.MODELS:
            obj=real_instance(key)
            for choices in (['red','blue'],['same word.','same word.','','中文','nested a) marker'],['中文','   '],['q']*11):
                sample=structured('Q a) question 中 ---?',choices);description=repool_query.describe(obj,sample)
                value=obj._normalise_prompt(sample['prompt'])+' answer: '
                tokens=obj._tokenize(value)['input_ids'][0].tolist();repool_query.validate(description,sample,tokens)
                self.assertIn(-1,description['option_ids']);self.assertEqual(description['option_ids'][-1],-2)
                self.assertEqual(description,repool_query.describe(obj,dict(sample,answer='GOLD',transcription='NO',gold_option_index=1)))
                offsets=obj.model.text_model.tokenizer(value,return_offsets_mapping=True)['offset_mapping'];prefix=sample['question'].strip()
                for i,choice in enumerate(choices):
                    left=len(obj._normalise_prompt(prefix+' '));right=len(obj._normalise_prompt(prefix+' '+chr(97+i)+') '))
                    for t,(a,b) in enumerate(offsets):
                        if left<=a<b<=right:self.assertEqual(description['option_ids'][t],-2)
                    if not obj._normalise_prompt(choice.strip()).strip():self.assertNotIn(i,description['option_ids'])
                    prefix+=' '+chr(97+i)+') '+choice.strip()
                length=52+len(tokens);ctx=context_for(obj,length);ctx['query_regions']=repool.regions(description,length,torch.device('cpu'))
                later=repool.extend(ctx,length+100)
                self.assertTrue(bool((later['query_regions'][:,:52]==-2).all()))
                self.assertTrue(bool((later['query_regions'][:,length:]==-2).all()))
                self.assertIs(later['audio_raw'],ctx['audio_raw'])
            sample=structured('sound '*1000+'?', ['red','blue']);sample['audio_paths']=['a','b','c']
            a=arguments.parse(['--model',key,'--benchmark',registry.BENCHMARK])
            with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
                audit=runtime.audit_inputs(obj,a,[sample]);self.assertGreater(audit['prompt_width_min'],500)
                obj.model.text_model.model.config.max_position_embeddings=audit['prompt_width_min']+99
                with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,[sample])

    def test_three_segment_learned_dense_reference_audio_only_delta_original_x2_and_empty_query(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;core=lm.model;core.audit_mode=True
            raw=torch.randn(3,1500,384);ctx,receipt=repool.context(raw,[1,3216,480000],raw.reshape(3,50,30,384).mean(2))
            length=235;ctx['query_regions']=torch.full((1,length),-2,dtype=torch.long)
            ctx['query_regions'][:,154:170]=-1;ctx['query_regions'][:,170:172]=0;ctx['query_regions'][:,172:230]=2
            x=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long)
            with torch.inference_mode():
                actual=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**ctx).logits[:,-1]
                audit=core.last_audit
                delta=repool.reference_delta(core.repool,audit['core0_output'],audit['core1_input'],ctx,registry.MODELS[key]['variant'])
                torch.testing.assert_close(delta,audit['repool_delta'],rtol=1e-5,atol=1e-5)
                torch.testing.assert_close(actual,runtime.reference_logits(obj,x,mask,context=ctx),rtol=1e-4,atol=1e-4)
                self.assertTrue(torch.equal(audit['write_1_query'],audit['core1_input']))
                self.assertTrue(torch.equal(audit['read_final_query'],audit['core1_input']))
                selected=torch.zeros(1,length,dtype=torch.bool);selected[:,ctx['audio_positions'].flatten()]=True
                self.assertEqual(int(delta[~selected].count_nonzero()),0);self.assertGreater(float(delta.abs().max()),0)
                self.assertEqual(receipt['valid_frames_per_segment'],[1,11,1500])
                empty=dict(ctx,query_regions=torch.full_like(ctx['query_regions'],-2))
                lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**empty)
                self.assertEqual(int(core.last_audit['repool_delta'].count_nonzero()),0)

    def test_full_prompt_first_prediction_and_weights_do_not_read_teacherforced_target(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;core=lm.model;core.audit_mode=True
            x=torch.randn(1,71,16);ctx=context_for(obj,71);mask=torch.ones(1,71,dtype=torch.long)
            with torch.inference_mode():
                original=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**ctx).logits[:,-1].clone()
                weights=core.repool.last_audit['weights'].clone();delta=core.last_audit['repool_delta'].clone()
                for _ in range(2):
                    out=lm(inputs_embeds=torch.cat([x,torch.randn(1,6,16)],1),attention_mask=torch.ones(1,77),use_cache=False,**repool.extend(ctx,77))
                    torch.testing.assert_close(out.logits[:,70],original,rtol=1e-5,atol=1e-5)
                    torch.testing.assert_close(core.repool.last_audit['weights'],weights,rtol=1e-5,atol=1e-5)
                    torch.testing.assert_close(core.last_audit['repool_delta'][:,:71],delta,rtol=1e-5,atol=1e-5)
                    self.assertEqual(int(core.last_audit['repool_delta'][:,71:].count_nonzero()),0)

    def test_real_audio_single_raw_p1_p2_counts_receipts_multiclip_parity_and_cleanup(self):
        import soundfile as sf
        for key in registry.MODELS:
            obj=real_instance(key);sample=structured('Which sound?', ['red','blue']);paths=[]
            with torch.no_grad():obj.model.text_model.model.lm_head.weight.zero_()
            with tempfile.TemporaryDirectory() as temp:
                for i,(rate,length,channels) in enumerate(((8000,31.,2),(16000,.07,1),(16000,.201,1))):
                    signal=torch.full((int(rate*length),channels),.1*(i+1));path=Path(temp)/f'{i}.wav'
                    if channels==2:signal[:,1]*=2
                    if length>30:signal[30*rate:]=.9
                    sf.write(path,signal.numpy(),rate,subtype='FLOAT');paths.append(path)
                for n in (1,2,3):
                    calls=[];handles=[obj.model.projector.register_forward_hook(lambda *_:calls.append('P1')),
                        obj.model.text_model.model.model.repool.projector2.register_forward_hook(lambda *_:calls.append('P2'))]
                    try:g=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,verify_reference=True)
                    finally:
                        for handle in handles:handle.remove()
                    self.assertEqual(calls.count('P1'),1);self.assertEqual(calls.count('P2'),8)
                    self.assertEqual(g['acoustic_context']['valid_samples'],[480000,1120,3216][:n])
                    self.assertEqual(g['full_prefix_reference']['status'],'PASS')
                    plain=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,observers=False)
                    for k in benchmark.PARITY_KEYS:self.assertEqual(g[k],plain[k])
                    stored=dict(sample,audio_paths=['x']*n);storage.validate_inputs(g,stored,key);storage.validate_inputs(g,stored)
                    for other in registry.MODELS:
                        if key!=other:
                            with self.assertRaises(ValueError):storage.validate_inputs(g,stored,other)
                    bad=copy.deepcopy(g);bad['acoustic_context']['audio_raw']['sha256']='invalid'
                    with self.assertRaises(ValueError):storage.validate_inputs(bad,stored,key)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
                with patch.object(obj.model.audio_encoder.encoder,'forward',side_effect=RuntimeError('encoder failed')),self.assertRaises(RuntimeError):
                    runtime.generate(obj,paths[:1],sample['prompt'],sample=sample)
                self.assertNotIn('generate',obj.model.text_model.model.__dict__)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_learned_all_v2a_parameters_p2_gate_restored_without_reset_and_alias_rejected(self):
        for key in registry.MODELS:
            _,saved=payload(key);obj=instance(key);spec=registry.MODELS[key]
            prefix='audio_lm.text_model.model.model.repool.'
            names=['gamma_logit','fusion_scale','window_gate_scale','window_gate_bias','projector2.linear1.weight']
            for i,name in enumerate(names):saved['state_dict'][prefix+name].add_(.1+i*.02)
            result=runtime.restore_state(obj.model,saved,key);self.assertTrue(result['loaded_values_exact'])
            for name in names:self.assertTrue(torch.equal(obj.model.state_dict()[(prefix+name).removeprefix('audio_lm.')],saved['state_dict'][prefix+name]))
            core=obj.model.text_model.model.model
            self.assertFalse(torch.equal(core.repool.projector2.linear1.weight,obj.model.projector.linear1.weight))
            core.repool.projector2=obj.model.projector
            with self.assertRaises(ValueError):runtime.restore_state(obj.model,saved,key)

    def test_real_greedy100_budget_eos_and_query_suffix_never_selected(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;ctx=context_for(obj,55)
            x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long);lengths=[]
            def check(_m,_v,kw):
                regions=kw['query_regions'];lengths.append(regions.shape[1])
                self.assertTrue(bool((regions[:,55:]==-2).all()))
                self.assertFalse(kw['use_cache']);self.assertIsNone(kw.get('past_key_values'))
            def force_one(_m,_v,out):
                changed=torch.zeros_like(out);changed[...,1]=1.;return changed
            hook=lm.model.register_forward_pre_hook(check,with_kwargs=True)
            output=lm.lm_head.register_forward_hook(force_one)
            try:
                with torch.inference_mode():ids=runtime.greedy_full_prefix(obj,x,mask,context=ctx)
            finally:hook.remove();output.remove()
            self.assertEqual(ids,[1]*100);self.assertEqual(lengths,list(range(55,155)))
            with self.assertRaises(ValueError):runtime.greedy_full_prefix(obj,x,mask,101,context=ctx)
            with torch.no_grad():lm.lm_head.weight.zero_()
            with torch.inference_mode():self.assertEqual(runtime.greedy_full_prefix(obj,x,mask,context=ctx),[0])

    def test_diagnostic_switches_and_wrong_variant_classes_rejected(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;m=lm.model.repool
            switches=['force_uniform','force_prior','force_unit_window_gate']
            for name in switches:
                setattr(m,name,True)
                with self.assertRaises(ValueError,msg=(key,name)):runtime.audit_architecture(lm,key)
                setattr(m,name,False)
            original=m.query_norm
            m.query_norm=torch.nn.LayerNorm(16)
            with self.assertRaises(ValueError):runtime.audit_architecture(lm,key)
            m.query_norm=original


class Architecture(unittest.TestCase):
    def test_exact_experiment_seed_and_view(self):
        for key in registry.MODELS:
            c,_=runtime.training_modules(key);fields=registry.training_fields(key,c.RECIPE)
            self.assertEqual(fields['evaluation_seed'],1234);self.assertEqual(fields['training_seed'],1234)
            self.assertEqual(fields['evaluation_option_order'],'original_benchmark_order')
            self.assertEqual(fields['training_text_view_policy'],c.RECIPE['text_view_policy'])
            fields['training_text_view_policy']['epoch2']='mutated_copy'
            self.assertEqual(registry.training_fields(key)['training_text_view_policy'],c.RECIPE['text_view_policy'])

    def test_training_permutation_never_enters_original_benchmark_catalog(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=pro_fixture(Path(temp),full=False)
            with patch.multiple(registry,**changes),contextlib.ExitStack() as stack:
                for key in registry.MODELS:
                    views=importlib.import_module(registry.MODELS[key]['package']+'.epoch_views')
                    for name in ('select_view','all_views','orders'):
                        stack.enter_context(patch.object(views,name,side_effect=AssertionError('eval reordered training options')))
                reference=None
                for key in registry.MODELS:
                    a.model=key;a.checkpoint=registry.checkpoint(key);a.output_dir=registry.output(key,a.benchmark,a.output_root)
                    with admitted(a,None):_,_,catalog=data.prepare(a)
                    if reference is None:reference=catalog
                    else:self.assertEqual(catalog,reference)
                    for row in catalog:
                        self.assertEqual(row['choices'],row['original_record']['choices'])
                        self.assertEqual(row['prompt'],reference[row['row_index']]['prompt'])

    def test_reject_registered_sources_and_incompatible_model_inventories(self):
        good={key:payload(key)[1] for key in registry.MODELS}
        for target in registry.MODELS:
            for source in registry.MODELS:
                if target==source:continue
                with self.assertRaises(ValueError):runtime.checkpoint_contract(good[source],target)
                bad=copy.deepcopy(good[source]);correct=good[target]
                for name in ('schema_version','route','stage','contract','contract_sha256','scheduler'):
                    bad[name]=copy.deepcopy(correct[name])
                if set(bad['state_dict'])!=set(correct['state_dict']):
                    with self.assertRaises(ValueError):runtime.restore_state(instance(target).model,bad,target)
        from test_samsone356m_mesh_stage2_from_released_eval import payload as old_payload
        _,old=old_payload('mesh')
        for key in registry.MODELS:
            with self.assertRaises(ValueError):runtime.checkpoint_contract(old,key)

    def test_production960_meta_inventory_exact_slots_and_no_additions_to_native(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,num_attention_heads=15,
            num_key_value_heads=5,vocab_size=34111,tie_word_embeddings=True,use_cache=False)
        for key,spec in registry.MODELS.items():
            with torch.device('meta'):lm=LlamaForCausalLM(cfg)
            if spec['kind']=='mesh':
                # Meta tensors have no values for install()'s torch.equal check;
                # direct construction tests the same decoder class/shape inventory.
                module=importlib.import_module(spec['package']+'.recurrent')
                from samsone.models.projectors import NonLinearProjector
                with torch.device('meta'):projector=NonLinearProjector(384,960)
                decoder=module.MeshDecoder(lm.model,projector) if spec['repool'] else module.MeshDecoder(lm.model)
                lm.set_decoder(decoder)
                if spec['output_projection']:module.install_output_projection(decoder)
            audit=runtime.audit_architecture(lm,key)
            self.assertEqual(audit['added_parameters'],spec['added_parameters'])

    def test_protocols_reader_and_scorer_semantics_equal_existing_four_tasks(self):
        from samsone356m_mesh_stage2_from_released_eval.arguments import protocol as legacy
        from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval.arguments import protocol as previous_pro
        for task in registry.ROWS:self.assertEqual(arguments.protocol(task),previous_pro() if task==registry.BENCHMARK else legacy(task))
        def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
        a=functions(registry.PACKAGE/'pro_scoring.py');b=functions(common.ROOT/'samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/scoring.py')
        for name in ('string_match','calculate','run','verify_reference'):self.assertEqual(a[name],b[name])
        self.assertEqual((registry.PACKAGE/'legacy_data.py').read_text(encoding='utf-8'),(common.ROOT/'samsone356m_mesh_stage2_from_released_eval/data.py').read_text(encoding='utf-8'))

def pro_fixture(folder,full=True):
    original,changes=pro_tests.fixture(folder,full)
    changes['ROWS']={**registry.ROWS,registry.BENCHMARK:changes['ROWS'][registry.BENCHMARK]}
    a=arguments.parse(['--model','v2a_init214_step4264','--benchmark',registry.BENCHMARK,'--dataset-dir',str(original.dataset_dir),
        '--evaluation-script',str(original.evaluation_script),'--output-root',str(folder/'outputs')])
    return a,changes


def legacy_fixture(folder,task,root):
    if task=='adqa':
        adqa_tests.fixture(folder)
        extra=['--dataset-dir',str(folder)]
    else:
        original,_=original_tests.FullEvaluation().fixtures(folder,task)
        extra=['--dataset-dir',str(folder),'--metadata-json',str(original.metadata_json),'--audio-root',str(original.audio_root),
               '--evaluation-script',str(original.evaluation_script),'--reference-root',str(folder.parent/'reference')]
        if task=='mmau':extra+=['--parquet',str(original.parquet)]
    return arguments.parse(['--model','v2a_init214_step4264','--benchmark',task,'--output-root',str(root),*extra])


def fixture_query(sample,is_repool=True):
    ids=[-1,*range(len(sample['choices'])),-1]
    return dict(policy=repool_query.POLICY if is_repool else query.POLICY,option_ids=ids,sha256=common.sha(ids))


def text_audit(_obj,a,catalog):
    fingerprints=[dict(id=s['id'],prompt_normalized=storage.normalized_prompt(s['prompt']),prompt_token_ids=[7]*(len(s['choices'])+2)) for s in catalog]
    masks=query.fingerprint([(s['id'],fixture_query(s,bool(registry.MODELS[a.model]['repool']))) for s in catalog]) if registry.MODELS[a.model]['acoustic'] or registry.MODELS[a.model]['repool'] else common.sha(None)
    return dict(status='PASS',native_prompt_sha256=common.sha(fingerprints),option_mask_sha256=masks)


@contextlib.contextmanager
def admitted(a,generator):
    spec=registry.MODELS[a.model]
    audit=dict(original_tests.MODEL,checkpoint_sha256=common.sha(a.model),s2_restore=dict(route=spec['route'],schema_version=spec['schema'],
        stage=spec['stage'],step=4264,cursor=[2,0]))
    initial=dict(bytes=456,sha256=common.sha('original214_fixture'))
    restored=audit['s2_restore']
    restored.update(step=spec['step'],cursor=[spec['step']//2132,0],training_phase=registry.phase(a.model),scheduler_recorded=registry.scheduler(a.model),
        geometry=registry.CONTRACTS[spec['variant']]['geometry'],training_code_recorded=registry.CONTRACTS[spec['variant']]['training_code'],
        training_dataset_seal_recorded='a'*64,source_admission=recorded_admission(initial),target_only_for_inference=True,
        optimizer_restored=False,scheduler_restored=False,rng_restored=False,training_cursor_restored=False,
        **registry.source_fields(a.model,initial),**registry.training_fields(a.model))
    stack=contextlib.ExitStack()
    if a.benchmark in ('mmau','mmar'):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers()
        stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
            'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
    stack.enter_context(patch.object(runtime,'validate_gpu',return_value={'fixture':'CPU worker'}))
    stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
    stack.enter_context(patch.object(runtime,'construct',return_value=(types.SimpleNamespace(key=a.model,acoustic=False,repool=True),audit)))
    stack.enter_context(patch.object(runtime,'audit_inputs',new=text_audit))
    stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
    original_run=subprocess.run
    def child(*values,**kw):
        kw.setdefault('env',dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)))
        return original_run(*values,**kw)
    stack.enter_context(patch.object(subprocess,'run',side_effect=child))
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    with stack:yield


def generator(catalog,task,calls,interrupt=None):
    by_prompt={s['prompt']:s for s in catalog}
    def generate(_obj,paths,prompt,**kw):
        sample=by_prompt[prompt];i=sample['row_index']
        if interrupt is not None and i==interrupt:raise RuntimeError('explicit interruption')
        calls.append(i)
        adapted=sample if task==registry.BENCHMARK else dict(sample,audio_paths=['fixture'],audio=[dict(channels=2)])
        value=pro_tests.generated(adapted,kw.get('verify_reference',False))
        spec=registry.MODELS[_obj.key]
        value.update(model_variant=spec['variant'],checkpoint_step=spec['step'],branch_policy_sha256=common.sha(spec['repool']))
        value['prompt_token_ids']=[7]*(len(sample['choices'])+2)
        value['prefix']['shape'][1]=1+51*len(adapted['audio_paths'])+len(value['prompt_token_ids'])
        if kw.get('sample')!=sample:raise AssertionError('worker did not forward original structured sample')
        if getattr(_obj,'acoustic',False):
            n=len(adapted['audio_paths']);value['option_query']=fixture_query(sample)
            value['acoustic_context']=dict(version='native_single_whisper_masked150_v1',raw_encoder_calls=1,valid_samples=[320]*n,valid_bins_per_segment=[1]*n,
                features=dict(shape=[1,150*n,384],dtype='torch.float32',sha256='4'*64),mask=dict(shape=[1,150*n],dtype='torch.bool',sha256='5'*64))
        if getattr(_obj,'repool',False):
            n=len(adapted['audio_paths']);value['option_query']=fixture_query(sample,True)
            context=dict(version='native_single_whisper_local30_repool_v1',raw_encoder_calls=1,valid_samples=[320]*n,valid_frames_per_segment=[1]*n)
            for name,shape,dtype in [('audio_raw',[n,1500,384],'torch.float32'),('audio_valid_frames',[n,1500],'torch.bool'),('audio_average',[n,50,384],'torch.float32'),('audio_assignment',[n],'torch.int64'),('audio_positions',[n,50],'torch.int64')]:
                context[name]=dict(shape=shape,dtype=dtype,sha256='4'*64)
            value['acoustic_context']=context
        if task=='adqa':value['generated_text']=adqa_tests.raw_generation(prompt)['generated_text']
        elif task in ('mmau','mmar'):value['generated_text']=original_tests.generation(prompt)['generated_text']
        return value
    return generate


class Workflow(unittest.TestCase):
    def test_all_eight_full19184_raw_results_scores_resume_and_summaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);root=folder/'results'
            pro,changes=pro_fixture(folder/'pro')
            pro.output_root=root
            with patch.multiple(registry,**changes):
                for task in registry.ROWS:
                    a=copy.copy(pro) if task==registry.BENCHMARK else legacy_fixture(folder/task/'data',task,root)
                    a.output_root=root
                    for key in registry.MODELS:
                        a.model=key;a.step=registry.MODELS[key]['step'];a.checkpoint=registry.checkpoint(key).absolute();a.output_dir=registry.output(key,task,root)
                        with admitted(a,None):
                            if task in ('mmau','mmar') and not a.reference_dir.exists():parent_tests.reference_artifacts(a,a.reference_dir)
                            _,audit,catalog=data.prepare(a)
                        calls=[]
                        with admitted(a,generator(catalog,task,calls)):report=benchmark.run(a)
                        self.assertEqual(report['status'],'PASS',report);self.assertEqual(report['rows_completed'],registry.ROWS[task])
                        self.assertEqual(len(calls),registry.ROWS[task]+(3 if task==registry.BENCHMARK else 1))
                        self.assertAlmostEqual(report['scoring']['total_accuracy_percent' if task in ('mmau','mmar') else 'accuracy_percent'],60. if task=='adqa' else 25.)
                        raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                        with admitted(a,lambda *x,**kw:self.fail('completed run regenerated')):again=benchmark.run(a)
                        self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],registry.ROWS[task])
                        self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                        config,stored,rows=scoring.read_completed(a.output_dir)
                        self.assertEqual(config['model'],key);self.assertEqual(len(rows),registry.ROWS[task])
                        for field,value in registry.training_fields(key).items():
                            self.assertEqual(config[field],value);self.assertEqual(report[field],value)
                    # Only one complete model is required for its own four-task summary.
                for key in registry.MODELS:
                    result=summarize.collect(root,key);self.assertEqual(result['complete_tasks_verified'],4)
                combined=summarize.collect(root);self.assertEqual(combined['complete_tasks_verified'],8)
                self.assertTrue(combined['paired_inputs_verified'])
                self.assertEqual(combined['progress_8528_minus4264_percentage_points'],{k:dict.fromkeys(registry.ROWS,0.) for k in registry.VARIANTS})
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summarize.main(['all','--output-root',str(root)]),0)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_joint4_v2a_init214_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
# Parent protocol is intentionally identical; update only the synthetic seal fixture.
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output('v2a_init214_step4264','adqa',root))]),
                    ('score',['--source-output-dir',str(registry.output('v2a_init214_step8528',registry.BENCHMARK,root))]),
                    ('summarize',['all','--output-root',str(root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                directory=registry.output('v2a_init214_step4264','adqa',root);path=directory/'evaluation_report.json';good=json.loads(path.read_text())
                for field,value in [('model','v2a_init214_step8528'),('model_run','other'),('rows_completed',2999),('checkpoint_step',2132)]:
                    bad=copy.deepcopy(good);bad[field]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(root,'v2a_init214_step4264')
                common.write_json(path,good)
                for key in registry.MODELS:
                    directory=registry.output(key,'adqa',root);config_path=directory/'run_config.json'
                    saved_config=json.loads(config_path.read_text())
                    for field,value in (('training_seed',999),('evaluation_seed',2026),
                            ('training_text_view_policy',{'epoch2':'wrong'}),('evaluation_option_order','permuted')):
                        bad=copy.deepcopy(saved_config);bad[field]=value;common.write_json(config_path,bad)
                        with self.assertRaises(ValueError):scoring.read_completed(directory)
                    common.write_json(config_path,saved_config)
                directory=registry.output('v2a_init214_step4264','adqa',root)
                path=directory/'run_config.json';good=json.loads(path.read_text());bad=copy.deepcopy(good);bad['s2_restore']['schema_version']=494;common.write_json(path,bad)
                with self.assertRaises(ValueError):scoring.read_completed(directory)
                common.write_json(path,good)

    def test_interruption_partial_tail_cross_model_and_five_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=pro_fixture(Path(temp),full=False)
            with patch.multiple(registry,**changes):
                with admitted(a,None):_,_,catalog=data.prepare(a)
                with admitted(a,generator(catalog,a.benchmark,[],interrupt=2)):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                with admitted(a,generator(catalog,a.benchmark,[])):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(last['rows_reused'],2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes();config=(a.output_dir/'run_config.json').read_bytes()
                for key in list(registry.MODELS)[1:]:
                    b=copy.copy(a);b.model=key;b.step=registry.MODELS[key]['step'];b.checkpoint=registry.checkpoint(key)
                    with admitted(b,generator(catalog,b.benchmark,[])):rejected=benchmark.run(b)
                    self.assertEqual(rejected['failed_phase'],'claim_output')
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes());self.assertEqual(config,(a.output_dir/'run_config.json').read_bytes())
                for binding in arguments.BINDINGS:
                    b=copy.copy(a);setattr(b,'expected_'+binding+'_sha256','wrong')
                    with admitted(b,None):bad=benchmark.run(b)
                    self.assertEqual(bad['status'],'FAILED');self.assertIn('changed since CPU',bad['error'])


class Entries(unittest.TestCase):
    def test_eight_immutable_routes_resources_roundtrip_and_single_targets(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),8);self.assertEqual(len({j.checkpoint for j in jobs}),2);self.assertEqual(len({j.output_dir for j in jobs}),8)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS],[505,505])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual((back.model,back.benchmark,back.checkpoint,back.output_dir),(j.model,j.benchmark,j.checkpoint,j.output_dir))
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
        for model in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([model,'--check-args']))),4)
        for task in registry.ROWS:self.assertEqual(len(submit.planned(submit.parse_args([task,'--check-args']))),2)
        for variant in registry.VARIANTS:self.assertEqual(len(submit.planned(submit.parse_args([variant,'--check-args']))),8)
        for key in registry.TARGETS:self.assertEqual(len(submit.planned(submit.parse_args([key,'--check-args']))),1)
        for target in ('all','v2a_init214_step4264','mmau'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args([target,'--checkpoint','ambiguous.ckpt'])

    def test_two_checkpoints_four_catalogs_released_before_eight_vc_failure_isolation(self):
        for scenario in ('pass','cpu_only','first_model_fail','all_fail','pro_fail','vc_fail','prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,prepared,calls=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='all_fail' or scenario=='first_model_fail' and j.model=='v2a_init214_step4264':raise ValueError('fixture model failed')
                    obj=Model();obj.key=j.model;refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepared.append(j.benchmark)
                    if scenario=='pro_fail' and j.benchmark==registry.BENCHMARK:raise ValueError('fixture pro dataset failed')
                    assets={'task':j.benchmark};return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[]
                def audit(obj,j,catalog):return dict(native_prompt_sha256='mismatch' if scenario=='prompt_mismatch' and obj.key=='v2a_init214_step8528' else 'tokens',option_mask_sha256='model_specific_'+obj.key)
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in refs));calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail' and len(calls)==1),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',new=lambda j:{'task':j.benchmark}),patch.object(runtime,'audit_inputs',new=audit), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submission.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,list(registry.MODELS))
                self.assertEqual(len(calls),{'pass':8,'cpu_only':0,'first_model_fail':4,'all_fail':0,'pro_fail':6,'vc_fail':8,'prompt_mismatch':4}[scenario])
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                if scenario!='all_fail':self.assertEqual(len(prepared),4)

    def test_stdlib_only_preview_actual_bash_chain_and_gpu_selection(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_joint4_v2a_init214_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),8)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            child=subprocess.run([bash,str(common.ROOT/f'run_{NAME}_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),8)
        for variables,want in [({},None),({'NVIDIA_VISIBLE_DEVICES':'GPU-host'},None),({'GPU_DEVICE_ORDINAL':'2'},'2'),({'CUDA_VISIBLE_DEVICES':'GPU-explicit','GPU_DEVICE_ORDINAL':'2'},'GPU-explicit')]:
            with patch.object(os,'environ',dict(variables)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,count in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=count),self.assertRaises(RuntimeError):runtime.validate_gpu()
