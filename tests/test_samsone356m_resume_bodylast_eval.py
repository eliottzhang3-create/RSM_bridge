"""Two exact small-model restores and full8-task fixtures; remote assets not loaded."""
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
from samsone356m_resume_bodylast_eval import registry,arguments,runtime,data,legacy_data,pro_data,pro_scoring,storage,benchmark,scoring,score,submit,preflight,summarize,query,provenance
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_resume_bodylast_eval'


def instance(key,backend='sdpa'):
    obj=native_tests.instance(backend)
    lm=obj.model.text_model.model
    lm.config.max_position_embeddings=8192;lm.config.use_cache=False;lm.generation_config.use_cache=False
    spec=registry.MODELS[key]
    if spec['kind']=='mesh':
        core=importlib.import_module(spec['package']+'.recurrent').install(lm)
        with torch.no_grad():
            for r in core.routers.values():r.weight.normal_(0,.02);r.bias.add_(.125)
            if spec['acoustic']:
                core.acoustic.o.weight.normal_(0,.03);core.acoustic.query_norm.weight.fill_(.8)
    obj._resume_bodylast_eval_model=key
    obj.model.eval().requires_grad_(False)
    return obj


def context_for(obj,length):
    if not registry.MODELS[obj._resume_bodylast_eval_model]['acoustic']:return None
    options=torch.zeros(1,length,dtype=torch.bool);options[:,1:max(2,length-1)]=True
    return dict(acoustic_features=torch.randn(1,300,384),acoustic_mask=torch.tensor([[True]*8+[False]*142+[True]*4+[False]*146]),option_mask=options)


def real_acoustic(backend='sdpa'):
    from transformers import LlamaForCausalLM
    from test_samsone356m_suffix_kv_eval import real_tokens
    from samsone.models.audio.encoders import AudioEncoderWithPooling
    from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
    obj=native_tests.instance(backend);cfg=copy.deepcopy(obj.model.text_model.model.config)
    cfg.vocab_size=34111;cfg.max_position_embeddings=8192;cfg.use_cache=False
    lm=LlamaForCausalLM(cfg).float().eval();lm.set_attn_implementation(backend);lm.generation_config.use_cache=False
    obj.model.text_model.model=lm;obj.model.text_model.embedding_layer=lm.get_input_embeddings()
    tokenizer,reverse,_=real_tokens();tokenizer.pad_token=tokenizer.eos_token
    obj.model.text_model.tokenizer=tokenizer;obj._original_to_pruned_token_id=reverse
    obj.model.text_model.tokens_map={v:k for k,v in reverse.items()}
    core=importlib.import_module(registry.MODELS['acoustic_bodylast_qnorm']['package']+'.recurrent').install(lm)
    with torch.no_grad():
        for r in core.routers.values():r.weight.normal_(0,.02)
        core.acoustic.o.weight.normal_(0,.04);core.acoustic.query_norm.weight.fill_(.7)
    class Raw(torch.nn.Module):
        def forward(self,features):
            source=features['input_features'];n=source.shape[0]
            raw=source.reshape(n,-1).mean(-1)[:,None,None]+torch.arange(1500)[None,:,None]*.001+torch.arange(384)[None,None,:]*.0001
            return raw.float(),torch.ones(n,1500)
    obj.model.audio_encoder=AudioEncoderWithPooling(Raw(),FixedLengthAudioEmbeddingsPooler())
    obj._resume_bodylast_eval_model='acoustic_bodylast_qnorm';obj.max_new_tokens=100
    obj.model.eval().requires_grad_(False)
    return obj


def structured(question,choices):
    from samsone_stage1.dataset import helpers
    mmau,_=helpers()
    return dict(id='structured_fixture',row_index=0,question=question,choices=choices,prompt=mmau.build_fixed_order_prompt(question,choices))


class AcousticInputs(unittest.TestCase):
    def test_body_last_character_endpoint_only_injection_empty_body_and_no_label_fallback(self):
        from samsone356m_resume_bodylast_eval import acoustic
        obj=real_acoustic();lm=obj.model.text_model.model;core=lm.model
        for choices in (['same word.  ','same word. ','中文','nested a) marker d) tail! '],['中文','音频','   ','声音']):
            sample=structured('Which a) question sound?',choices);description=query.describe(obj,sample)
            normalized=obj._normalise_prompt(sample['prompt'])+' answer: '
            offsets=obj.model.text_model.tokenizer(normalized,return_offsets_mapping=True)['offset_mapping']
            prefix=sample['question'].strip();expected=[]
            for i,body in enumerate(choices):
                prefix+=' '+chr(97+i)+') '+body.strip()
                if not obj._normalise_prompt(body.strip()).strip():expected.append(-1);continue
                last=len(obj._normalise_prompt(prefix).rstrip())-1
                positions=[j for j,(left,right) in enumerate(offsets) if left<=last<right]
                self.assertEqual(len(positions),1);expected.append(positions[0])
            self.assertEqual(description['body_end_positions'],expected)
            length=52+len(description['option_ids']);mask=acoustic.options(description,length,torch.device('cpu'))
            self.assertEqual(mask.nonzero()[:,1].tolist(),[52+j for j in expected if j>=0])
            inputs=context_for(obj,length);inputs['option_mask']=mask;captures=[];core.audit_mode=True
            handle=core.acoustic.query_norm.register_forward_pre_hook(lambda m,a:captures.append(a[0].clone()))
            try:
                with torch.inference_mode():out=lm(inputs_embeds=torch.randn(1,length,16),attention_mask=torch.ones(1,length),use_cache=False,**inputs)
            finally:handle.remove()
            self.assertTrue(bool(torch.isfinite(out.logits).all()))
            audit=core.last_audit;self.assertEqual(int(audit['acoustic_delta'][~mask].count_nonzero()),0)
            if mask.any():
                self.assertEqual(len(captures),1);self.assertTrue(torch.equal(captures[0],audit['core0_output'][0,mask[0]]))
                self.assertEqual(captures[0].shape[0],sum(j>=0 for j in expected))
            else:self.assertEqual(captures,[]);self.assertEqual(int(audit['acoustic_delta'].count_nonzero()),0)
            changed=dict(sample,answer='unrelated GOLD',gold_option_index=1)
            self.assertEqual(query.describe(obj,changed),description)

    def test_full_native_bpe_original_slots_unicode_empty_duplicates_gold_blind_and_context(self):
        obj=real_acoustic();a=arguments.parse(['--model','acoustic_bodylast_qnorm','--benchmark',registry.BENCHMARK])
        for choices in (['red','blue'],['','C♯','C#','red a) embedded label','red a) embedded label'],['选项','  ','x    中    y','a---b ### c']+[f'option {i}' for i in range(7)]):
            sample=structured('  Q 中    文    a) question marker?  ',choices)
            result=query.describe(obj,sample);ids=result['option_ids']
            tokens=obj._tokenize(obj._normalise_prompt(sample['prompt'])+' answer: ')['input_ids'][0].tolist()
            query.validate(result,sample,tokens)
            self.assertTrue(all(i in ids for i in range(len(choices))));self.assertEqual(ids[-1],-1)
            changed=dict(sample,answer='DO NOT READ GOLD',transcription='DO NOT READ TRANSCRIPTION')
            self.assertEqual(query.describe(obj,changed),result)
            for name,value in [('prompt',sample['prompt']+' x'),('choices',list(reversed(choices)))]:
                with self.assertRaises(ValueError):query.describe(obj,dict(sample,**{name:value}))
        sample=structured('sound '*1000+'?', ['red','blue']);sample['audio_paths']=['a','b','c']
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            audit=runtime.audit_inputs(obj,a,[sample]);self.assertGreater(audit['prompt_width_min'],500)
            self.assertEqual(audit['option_mask_sha256'],query.fingerprint([(sample['id'],query.describe(obj,sample))]))
            obj.model.text_model.model.config.max_position_embeddings=audit['prompt_width_min']+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,[sample])

    def test_single_encode_native50_masked150_multiclip_crop_partial_bins_and_plain_parity(self):
        import soundfile as sf
        from samsone_stage1.runtime import tensor_fingerprint
        from samsone356m_resume_bodylast_eval import acoustic
        obj=real_acoustic();sample=structured('WHAT?', ['red','blue']);paths=[]
        with tempfile.TemporaryDirectory() as temp:
            for i,(rate,length,channels) in enumerate(((8000,31.,2),(16000,.07,1),(16000,.201,1))):
                signal=torch.full((int(rate*length),channels),.1*(i+1))
                if channels==2:signal[:,1]*=2
                if length>30:signal[30*rate:]=.9
                path=Path(temp)/f'{i}.wav';sf.write(path,signal.numpy(),rate,subtype='FLOAT');paths.append(path)
            with torch.no_grad():obj.model.text_model.model.lm_head.weight.zero_()
            for n in (1,2,3):
                with torch.inference_mode():
                    features=obj._prepare_audio(paths[:n]);raw,raw_mask=obj.model.audio_encoder.encoder(features)
                    fifty,mask=obj.model.audio_encoder.pooler(raw,raw_mask);projected,_=obj.model.projector(fifty,mask)
                    tokens=obj._tokenize(obj._normalise_prompt(sample['prompt'])+' answer: ')['input_ids']
                    pieces=[obj.model.sep_token[None]]
                    for clip in projected:pieces.extend([clip,obj.model.sep_token[None]])
                    pieces.append(obj.model.text_model.get_embeddings_from_tokens(tokens)[0]);prefix=torch.cat(pieces)[None]
                    context,description=acoustic.context(raw,[480000,1120,3216][:n])
                generation=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,verify_reference=True)
                plain=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,observers=False)
                for k in benchmark.PARITY_KEYS:self.assertEqual(generation[k],plain[k])
                self.assertEqual(generation['prefix'],tensor_fingerprint(prefix))
                self.assertEqual(generation['acoustic_context'],dict(description,raw_encoder_calls=1))
                self.assertEqual(generation['acoustic_context']['valid_bins_per_segment'],[150,1,2][:n])
                self.assertEqual(generation['full_prefix_reference']['status'],'PASS')
                self.assertEqual(generation['generated_token_ids'],[0]);self.assertEqual(generation['audio_encoder_calls'],1)
                storage.validate_inputs(generation,dict(sample,audio_paths=['x']*n),True)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            with patch.object(obj.model.audio_encoder.encoder,'forward',side_effect=RuntimeError('explicit encoder failure')),self.assertRaises(RuntimeError):
                runtime.generate(obj,paths[:1],sample['prompt'],sample=sample)
            self.assertNotIn('generate',obj.model.text_model.model.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_learned_acoustic_delta_original_x2_queries_and_false_generated_suffix(self):
        from samsone356m_resume_bodylast_eval import acoustic
        obj=instance('acoustic_bodylast_qnorm');lm=obj.model.text_model.model;core=lm.model
        x=torch.randn(1,17,16);mask=torch.ones(1,17,dtype=torch.long);context=context_for(obj,17)
        core.audit_mode=True
        with torch.inference_mode():
            actual=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**context).logits[:,-1]
            audit=core.last_audit
            expected=runtime.reference_logits(obj,x,mask,context=context)
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            delta=acoustic.reference_delta(core.acoustic,audit['core0_output'],context['acoustic_features'],context['acoustic_mask'],context['option_mask'])
            torch.testing.assert_close(delta,audit['acoustic_delta'],rtol=1e-5,atol=1e-5)
            torch.testing.assert_close(audit['core1_injected_input'],audit['core1_input']+delta,rtol=1e-5,atol=1e-5)
            self.assertTrue(torch.equal(audit['write_1_query'],audit['core1_input']))
            self.assertTrue(torch.equal(audit['read_final_query'],audit['core1_input']))
            self.assertEqual(int(delta[~context['option_mask']].count_nonzero()),0)
            learned=core.acoustic.o.weight.clone();core.acoustic.o.weight.zero_()
            omitted=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**context).logits[:,-1]
            core.acoustic.o.weight.copy_(learned)
            self.assertGreater(float((actual-omitted).abs().max()),1e-6)
        later=acoustic.extend(context,22)
        self.assertTrue(torch.equal(later['option_mask'][:,:17],context['option_mask']))
        self.assertFalse(bool(later['option_mask'][:,17:].any()))
        self.assertIs(later['acoustic_features'],context['acoustic_features'])
        with self.assertRaises(ValueError):runtime.greedy_full_prefix(obj,x,mask,1)
        obj2=instance('t1_resume3000_original')
        with self.assertRaises(ValueError):runtime.greedy_full_prefix(obj2,x,mask,1,context=context)

    def test_real_whisper_tiny_random_weight_frontend_native50_and_masked150(self):
        import soundfile as sf
        from transformers import WhisperConfig,WhisperModel
        from samsone.models.audio.encoders import WhisperAudioEncoder,AudioEncoderWithPooling
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        from samsone.data.preprocessing.audio.feature_extractors import WhisperFeatureExtractor
        obj=real_acoustic();config=WhisperConfig.from_pretrained(common.WHISPER_CONFIG_DIR,local_files_only=True)
        config._attn_implementation='sdpa';encoder=WhisperAudioEncoder.__new__(WhisperAudioEncoder);torch.nn.Module.__init__(encoder)
        encoder.encoder=WhisperModel(config).encoder
        obj.model.audio_encoder=AudioEncoderWithPooling(encoder,FixedLengthAudioEmbeddingsPooler()).eval().requires_grad_(False)
        obj.feature_extractor=WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR),sample_rate=16000)
        with torch.no_grad():obj.model.text_model.model.lm_head.weight.zero_()
        sample=structured('What?', ['one','two'])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'actual.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),16000,subtype='FLOAT')
            result=runtime.generate(obj,[path],sample['prompt'],sample=sample,verify_reference=True)
        self.assertEqual(result['acoustic_context']['valid_samples'],[8000]);self.assertEqual(result['acoustic_context']['valid_bins_per_segment'],[3])
        self.assertEqual(result['acoustic_context']['features']['shape'],[1,150,384]);self.assertEqual(result['audio_encoder_calls'],1)
        self.assertEqual(len(encoder.encoder.layers),4);self.assertEqual(result['generated_token_ids'],[0])

    def test_real_decoder_100_token_budget_eos_and_no_generated_acoustic_queries(self):
        obj=instance('acoustic_bodylast_qnorm');lm=obj.model.text_model.model
        with torch.no_grad():
            for parameter in lm.parameters():parameter.zero_()
            lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
        context=context_for(obj,7);seen=[]
        def inspect(_m,_args,kwargs):
            options=kwargs['option_mask'];seen.append(options.shape[1])
            self.assertTrue(torch.equal(options[:,:7],context['option_mask']))
            self.assertFalse(bool(options[:,7:].any()))
        handle=lm.register_forward_pre_hook(inspect,with_kwargs=True)
        try:
            with torch.inference_mode():tokens=runtime.greedy_full_prefix(obj,torch.ones(1,7,16),torch.ones(1,7,dtype=torch.long),context=context)
        finally:handle.remove()
        self.assertEqual(tokens,[3]*100);self.assertEqual(seen,list(range(7,107)))
        with torch.no_grad():lm.get_input_embeddings().weight.zero_()
        with torch.inference_mode():tokens=runtime.greedy_full_prefix(obj,torch.ones(1,7,16),torch.ones(1,7,dtype=torch.long),context=context)
        self.assertEqual(tokens,[0])

    def test_saved_acoustic_mode_masks_context_and_sha_corruption_rejected(self):
        sample=dict(structured('What?', ['red','blue']),audio_paths=['one','two'],audio=[dict(channels=1)]*2)
        g=generator([sample],registry.BENCHMARK,[])(types.SimpleNamespace(acoustic=True),[],sample['prompt'],sample=sample)
        storage.validate_inputs(g,sample,True)
        for kind in ('missing','mode','mask_sha','owner','length','bins','feature_shape'):
            bad=copy.deepcopy(g)
            if kind=='missing':bad.pop('option_query')
            elif kind=='mode':
                with self.assertRaises(ValueError):storage.validate_inputs(g,sample,False)
                continue
            elif kind=='mask_sha':bad['option_query']['sha256']='0'*64
            elif kind=='owner':bad['option_query']['option_ids'][1]=11
            elif kind=='length':bad['acoustic_context']['valid_samples'][0]=0
            elif kind=='bins':bad['acoustic_context']['valid_bins_per_segment'][0]=150
            else:bad['acoustic_context']['features']['shape']=[1,150,384]
            with self.assertRaises(ValueError,msg=kind):storage.validate_inputs(bad,sample,True)


def fake_lineage(key,g):
    spec=provenance.specification(key);epoch,offset=divmod(3000,g['steps_per_epoch'])
    history=epoch*g['rows']+min(offset*g['global_batch_size'],g['rows'])
    return dict(source_path=registry.MODELS[key]['provenance_checkpoint'],source_identity=dict(bytes=123,sha256='c'*64),
        source_schema=491,source_step=3000,source_cursor=[epoch,offset],source_contract_sha256='d'*64,source_code=spec['code'],
        history_rows=history,remaining_rows=2*g['rows']-history,remaining_updates=g['total_steps']-3000,
        option_order_after_source='original',state='full model/four named Adam groups/nextLR/per-rank RNG/cursor retained')


def source_fixture(saved,key,folder,published):
    training,_=runtime.training_modules(key);expected=provenance.specification(key);source=copy.deepcopy(saved)
    c=copy.deepcopy(saved['contract']);c.pop('continuation',None)
    c.update(recipe=expected['recipe'],code=expected['code'],initialization=published)
    step=3000 if registry.MODELS[key]['schema']==499 else 214
    source.update(schema_version=expected.get('schema',expected.get('schema_version')),route=expected['route'],stage=expected['stage'],
        total_step=step,cursor=list(divmod(step,c['geometry']['steps_per_epoch'])),contract=c,contract_sha256=training.digest(c),
        scheduler=dict(completed_updates=step,next_lrs=training.lrs_at(step,c['geometry'])))
    # Different trainable source value proves eval ultimately restores target4264.
    source['state_dict']['audio_lm.projector.linear1.weight'].add_(.003)
    source.pop('optimizer',None);source.pop('random_state_by_rank',None)
    path=folder/'ancestry.ckpt';torch.save(source,path);identity=training.identity(path)
    if registry.MODELS[key]['schema']==499:
        saved['contract']['continuation'].update(source_identity=identity,source_contract_sha256=source['contract_sha256'])
    else:saved['contract']['initialization']=identity
    saved['contract_sha256']=training.digest(saved['contract'])
    return path


class Provenance(unittest.TestCase):
    def test_source_identity_header_ancestry_and_readonly_no_training_state_restore(self):
        for key in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                _,saved=payload(key);published=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
                source=source_fixture(saved,key,Path(temp),published)
                a=types.SimpleNamespace(model=key,provenance_checkpoint=source)
                before=source.read_bytes();audit=provenance.verify(a,saved,published)
                self.assertEqual(source.read_bytes(),before);self.assertFalse(audit['source_model_restored'])
                restored=runtime.checkpoint_contract(saved,key);restored['provenance_admission']=audit
                provenance.validate_restored(restored,key)
                for field,value in [('source_schema',999),('source_step',1),('source_model_restored',True),('source_identity',dict(bytes=1,sha256='0'*64))]:
                    bad=copy.deepcopy(restored);bad['provenance_admission'][field]=value
                    with self.assertRaises(ValueError):provenance.validate_restored(bad,key)
                source.write_bytes(before+b'changed')
                with self.assertRaises(ValueError):provenance.verify(a,saved,published)

    def test_recorded_exact499_history_and_bodylast_initialization_recipe_rejection(self):
        key='t1_resume3000_original';_,saved=payload(key);training,_=runtime.training_modules(key)
        lineage=saved['contract']['continuation']
        self.assertEqual((lineage['source_cursor'],lineage['history_rows'],lineage['remaining_rows'],lineage['remaining_updates']),([1,868],383928,161720,1264))
        for field,value in [('source_path','/other/run.ckpt'),('source_schema',499),('source_step',2132),('source_cursor',[1,0]),
                ('history_rows',3000),('remaining_rows',272824),('option_order_after_source','permuted'),('source_code','0'*64),('source_contract_sha256','bad')]:
            bad=copy.deepcopy(saved);bad['contract']['continuation'][field]=value;bad['contract_sha256']=training.digest(bad['contract'])
            with self.assertRaises(ValueError,msg=field):runtime.checkpoint_contract(bad,key)
        alias=copy.deepcopy(saved);alias['contract']['continuation']['source_path']=lineage['source_path'].replace('/hpc_stor03','/mnt/cloudstorfs')
        alias['contract_sha256']=training.digest(alias['contract']);runtime.checkpoint_contract(alias,key)
        key='acoustic_bodylast_qnorm';_,saved=payload(key);training,_=runtime.training_modules(key)
        old=provenance.specification(key)
        # Same498 route/schema but old published-init recipe must still fail.
        bad=copy.deepcopy(saved);bad['contract']['recipe']=old['recipe'];bad['contract_sha256']=training.digest(bad['contract'])
        with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)

    def test_source_corrupt_metadata_rejected_even_with_matching_file_sha_and_race(self):
        for key in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                _,saved=payload(key);published=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
                path=source_fixture(saved,key,Path(temp),published);original=torch.load(path,weights_only=True)
                training,_=runtime.training_modules(key);a=types.SimpleNamespace(model=key,provenance_checkpoint=path)
                for kind in ('schema','step','recipe','code','dataset','geometry','frozen','inventory','published'):
                    source=copy.deepcopy(original);target=copy.deepcopy(saved)
                    if kind=='schema':source['schema_version']=496
                    elif kind=='step':source['total_step']=1
                    elif kind=='recipe':source['contract']['recipe']['initialization']='wrong'
                    elif kind=='code':source['contract']['code']='0'*64
                    elif kind=='dataset':source['contract']['dataset_seal']='0'*64
                    elif kind=='geometry':source['contract']['geometry']['rows']=100
                    elif kind=='frozen':source['frozen_sha256']='0'*64
                    elif kind=='inventory':source['optimizer_inventory'][0].pop()
                    else:source['contract']['initialization']['sha256']='0'*64
                    source['contract_sha256']=training.digest(source['contract']);torch.save(source,path);identity=training.identity(path)
                    if registry.MODELS[key]['schema']==499:target['contract']['continuation'].update(source_identity=identity,source_contract_sha256=source['contract_sha256'])
                    else:target['contract']['initialization']=identity
                    with self.assertRaises(ValueError,msg=(key,kind)):provenance.verify(a,target,published)
                torch.save(original,path);identity=training.identity(path)
                if registry.MODELS[key]['schema']==499:saved['contract']['continuation']['source_identity']=identity
                else:saved['contract']['initialization']=identity
                with patch.object(training,'identity',side_effect=[identity,dict(bytes=1,sha256='0'*64)]),self.assertRaises(ValueError):provenance.verify(a,saved,published)


def payload(key,initial=None):
    spec=registry.MODELS[key]
    obj=instance(key);contract,model=runtime.training_modules(key)
    cp=importlib.import_module(registry.MODELS[key]['package']+'.checkpoint')
    opt_module=importlib.import_module(registry.MODELS[key]['package']+'.optimization')
    wrapped=model.TrainingModel(obj.model).eval();g=contract.geometry(272824)
    opt=opt_module.build_optimizer(wrapped,g)
    projected,mask=obj.model.projector(torch.randn(1,3,384),torch.ones(1,3))
    lm=obj.model.text_model.model
    lm(inputs_embeds=projected,attention_mask=mask,use_cache=False,**runtime.forward_context(obj,context_for(obj,projected.shape[1]),projected.shape[1])).logits.square().mean().backward();opt.step()
    opt_module.set_lrs(opt,registry.STEP,g)
    for state in opt.state.values():state['step'].fill_(registry.STEP)
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=g,context_limit=8192,
        initialization=initial or dict(bytes=123,sha256=registry.PUBLISHED_SHA256),
        code=common.sha('explicit_tiny_final4264_metadata_fixture'),dataset_seal='a'*64)
    if spec['schema']==499:c['continuation']=fake_lineage(key,g)
    saved=cp.payload(wrapped,opt,c,registry.STEP,[cp.rng_state(torch.device('cpu')) for _ in range(8)],model.frozen_digest(wrapped))
    assert cp.validate(saved,wrapped,opt,c,allow_complete=True)==registry.STEP
    saved['state_dict']={n:v.detach().clone() for n,v in saved['state_dict'].items()}
    return obj,saved


class RestoreChecks:
    key=None

    def test_01_actual_producer_full_state_model_only_restore(self):
        key=self.key;spec=registry.MODELS[key]
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);base=folder/'released.ckpt';base.write_bytes(b'explicit released constructor fixture')
            identity=dict(bytes=base.stat().st_size,sha256=common.file_sha(base))
            with patch.object(registry,'PUBLISHED_SHA256',identity['sha256']):
                trained,saved=payload(key,identity);source=source_fixture(saved,key,folder,identity)
                saved.pop('optimizer');saved.pop('random_state_by_rank')
                target=folder/'model--step-4264.ckpt';torch.save(saved,target)
                a=arguments.parse(['--model',key,'--benchmark','mmau','--checkpoint',str(target),'--initial-checkpoint',str(base),'--provenance-checkpoint',str(source)])
                destination=native_tests.instance();destination.model.text_model.model.config.max_position_embeddings=8192
                def original(a,**kw):
                    self.assertEqual(a.checkpoint,base)
                    return destination,dict(original_tests.MODEL,checkpoint_sha256=identity['sha256'])
                with contextlib.ExitStack() as stack:
                    implementation=runtime.training_modules(key)[1]
                    stack.enter_context(patch.object(implementation,'build',side_effect=AssertionError('training build in eval')))
                    stack.enter_context(patch.object(implementation,'TrainingModel',side_effect=AssertionError('training wrapper in eval')))
                    if key in registry.MODELS:
                        views=importlib.import_module(spec['package']+'.epoch_views')
                        for name in ('permutation','permute_record','select_view','original_record'):
                            if not hasattr(views,name):continue
                            stack.enter_context(patch.object(views,name,side_effect=AssertionError('training permutation in eval')))
                    stack.enter_context(patch.object(runtime.native,'construct',side_effect=original))
                    stack.enter_context(patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval created optimizer')))
                    obj,audit=runtime.construct(a)
                restored=audit['s2_restore']
                self.assertEqual(restored['schema_version'],spec['schema']);self.assertEqual(restored['stage'],spec['stage'])
                self.assertEqual(restored['named_groups'],len(runtime.training_modules(key)[0].PEAKS))
                self.assertEqual(restored['initialization_kind'],spec['initialization_kind'])
                self.assertFalse(restored['optimizer_restored']);self.assertFalse(restored['stage1_checkpoint_loaded'])
                for name,value in registry.training_fields(key).items():self.assertEqual(restored[name],value)
                self.assertEqual(audit['execution']['memory_slots'],spec['slots'])
                self.assertEqual(audit['logical_layers'],len(spec['schedule']))
                for n,v in obj.model.state_dict().items():self.assertTrue(torch.equal(v,saved['state_dict']['audio_lm.'+n]),n)
                self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
                self.assertTrue(all(not m.training for m in obj.model.modules()))
                if spec['kind']=='mesh':self.assertTrue(all(r.weight.count_nonzero() for r in obj.model.text_model.model.model.routers.values()))
                if spec['output_projection']:
                    self.assertTrue(obj.model.text_model.model.model.final_read_output.weight.count_nonzero())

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
            elif kind=='recipe':bad['contract']['recipe']['peak_lr_by_role']['lm_decay']=1e-9
            elif kind=='training_seed':bad['contract']['recipe']['seed']=777
            elif kind=='training_view':bad['contract']['recipe']['text_view_policy']={'epoch1':'original','epoch2':'wrong'}
            elif kind=='experiment':bad['contract']['recipe']['experiment_id']='other'
            else:bad['scheduler']['completed_updates']=0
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
            for length in (3,17,155):
                x=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long)
                with torch.inference_mode():result=runtime.full_prefix_reference(obj,x,mask,context=context_for(obj,length))
                self.assertEqual(result['status'],'PASS');self.assertTrue(result['argmax_equal'])
        if registry.MODELS[self.key]['kind']=='native':
            obj.model.text_model.model.model.extra=torch.nn.Linear(16,16)
            with self.assertRaises(ValueError):runtime.audit_architecture(obj.model.text_model.model,self.key)


class T1Restore(RestoreChecks,unittest.TestCase):key='t1_resume3000_original'
class AcousticRestore(RestoreChecks,unittest.TestCase):key='acoustic_bodylast_qnorm'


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
                    for name in ('permutation','permute_record','select_view','original_record'):
                        if not hasattr(views,name):continue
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
                decoder=module.MeshDecoder(lm.model)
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

    def test_native_audio_multi_clip_sep_crop_and_full_bpe(self):
        # Reuse independent native composition tests, applying this exact runtime and each decoder.
        from types import SimpleNamespace
        proxy=SimpleNamespace(**vars(pro_tests.arguments))
        proxy.parse=lambda argv:arguments.parse([*argv,'--benchmark',registry.BENCHMARK])
        for key in ('t1_resume3000_original',):
            one={key:registry.MODELS[key]}
            def make(ignored,backend='sdpa',key=key):return instance(key,backend)
            with patch.multiple(pro_tests,runtime=runtime,registry=registry,arguments=proxy,data=data),patch.object(pro_tests.old,'instance',new=make),patch.object(registry,'MODELS',one):
                pro_tests.ModelTests.test_real_ordered_multi_audio_prefix_sep_crop_each_clip_and_native_mono(self)
                pro_tests.ModelTests.test_single_audio_old_protocol_eos100_and_failure_cleanup(self)
        # Complete production BPE is independent of the small numerical fixture vocabulary.
        from transformers import AutoTokenizer
        obj=instance('t1_resume3000_original');tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
        tokenizer.pad_token=tokenizer.eos_token;obj.model.text_model.tokenizer=tokenizer
        mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
        prompt='sound '*1000+'a) red b) blue';catalog=[dict(id='bpe',row_index=0,prompt=prompt,audio_paths=['a','b','c'])]
        a=arguments.parse(['--model','t1_resume3000_original','--benchmark',registry.BENCHMARK])
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            value=runtime.audit_inputs(obj,a,catalog);self.assertGreater(value['prompt_width_min'],500)
            obj.model.text_model.model.config.max_position_embeddings=value['prompt_width_min']+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)


def pro_fixture(folder,full=True):
    original,changes=pro_tests.fixture(folder,full)
    changes['ROWS']={**registry.ROWS,registry.BENCHMARK:changes['ROWS'][registry.BENCHMARK]}
    a=arguments.parse(['--model','t1_resume3000_original','--benchmark',registry.BENCHMARK,'--dataset-dir',str(original.dataset_dir),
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
    return arguments.parse(['--model','t1_resume3000_original','--benchmark',task,'--output-root',str(root),*extra])


def fixture_query(sample):
    ids=[-1,*range(len(sample['choices'])),-1]
    value=dict(policy=query.POLICY,option_ids=ids,body_token_ids=ids,body_end_positions=list(range(1,len(sample['choices'])+1)))
    value['sha256']=common.sha(value);return value


def text_audit(_obj,a,catalog):
    fingerprints=[dict(id=s['id'],prompt_normalized=storage.normalized_prompt(s['prompt']),prompt_token_ids=[7]*(len(s['choices'])+2)) for s in catalog]
    masks=query.fingerprint([(s['id'],fixture_query(s)) for s in catalog]) if registry.MODELS[a.model]['acoustic'] else common.sha(None)
    return dict(status='PASS',native_prompt_sha256=common.sha(fingerprints),option_mask_sha256=masks)


@contextlib.contextmanager
def admitted(a,generator):
    spec=registry.MODELS[a.model]
    audit=dict(original_tests.MODEL,checkpoint_sha256=common.sha(a.model),s2_restore=dict(route=spec['route'],schema_version=spec['schema'],
        stage=spec['stage'],step=4264,cursor=[2,0]))
    initial=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
    c=dict(geometry=dict(rows=272824,steps_per_epoch=2132,global_batch_size=128,total_steps=4264),
        initialization=initial,dataset_seal='a'*64,code='b'*64)
    if spec['schema']==499:c['continuation']=fake_lineage(a.model,c['geometry'])
    recorded=provenance.recorded(c,a.model)
    audit['s2_restore'].update(registry.source_fields(a.model,initial),**registry.training_fields(a.model),**recorded,
        geometry=c['geometry'],training_dataset_seal_recorded=c['dataset_seal'],training_code_recorded=c['code'],
        provenance_admission=dict(status='PASS',source_schema=491 if spec['schema']==499 else 498,source_step=3000 if spec['schema']==499 else 214,
            source_identity=recorded['provenance_identity_recorded'],source_contract_verified=True,source_model_restored=False,source_training_state_restored=False,published_identity=initial))
    stack=contextlib.ExitStack()
    if a.benchmark in ('mmau','mmar'):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers()
        stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
            'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
    stack.enter_context(patch.object(runtime,'validate_gpu',return_value={'fixture':'CPU worker'}))
    stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
    stack.enter_context(patch.object(runtime,'construct',return_value=(types.SimpleNamespace(acoustic=bool(spec['acoustic'])),audit)))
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
        value['prompt_token_ids']=[7]*(len(sample['choices'])+2)
        value['prefix']['shape'][1]=1+51*len(adapted['audio_paths'])+len(value['prompt_token_ids'])
        if kw.get('sample')!=sample:raise AssertionError('worker did not forward original structured sample')
        if getattr(_obj,'acoustic',False):
            n=len(adapted['audio_paths']);value['option_query']=fixture_query(sample)
            value['acoustic_context']=dict(version='native_single_whisper_masked150_v1',raw_encoder_calls=1,valid_samples=[320]*n,valid_bins_per_segment=[1]*n,
                features=dict(shape=[1,150*n,384],dtype='torch.float32',sha256='4'*64),mask=dict(shape=[1,150*n],dtype='torch.bool',sha256='5'*64))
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
                        a.model=key;a.checkpoint=registry.checkpoint(key).absolute();a.output_dir=registry.output(key,task,root)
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
                self.assertNotIn('paired_percentage_points',combined)
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summarize.main(['all','--output-root',str(root)]),0)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_resume_bodylast_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
# Parent protocol is intentionally identical; update only the synthetic seal fixture.
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output('t1_resume3000_original','adqa',root))]),
                    ('score',['--source-output-dir',str(registry.output('acoustic_bodylast_qnorm',registry.BENCHMARK,root))]),
                    ('summarize',['all','--output-root',str(root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                directory=registry.output('t1_resume3000_original','adqa',root);path=directory/'evaluation_report.json';good=json.loads(path.read_text())
                for field,value in [('model','acoustic_bodylast_qnorm'),('model_run','other'),('rows_completed',2999),('checkpoint_step',2132)]:
                    bad=copy.deepcopy(good);bad[field]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(root,'t1_resume3000_original')
                common.write_json(path,good)
                for key in registry.MODELS:
                    directory=registry.output(key,'adqa',root);config_path=directory/'run_config.json'
                    saved_config=json.loads(config_path.read_text())
                    for field,value in (('training_seed',999),('evaluation_seed',2026),
                            ('training_text_view_policy',{'epoch2':'wrong'}),('evaluation_option_order','permuted')):
                        bad=copy.deepcopy(saved_config);bad[field]=value;common.write_json(config_path,bad)
                        with self.assertRaises(ValueError):scoring.read_completed(directory)
                    common.write_json(config_path,saved_config)
                directory=registry.output('t1_resume3000_original','adqa',root)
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
                    b=copy.copy(a);b.model=key;b.checkpoint=registry.checkpoint(key)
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
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS],[499,498])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual((back.model,back.benchmark,back.checkpoint,back.output_dir),(j.model,j.benchmark,j.checkpoint,j.output_dir))
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
        for model in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([model,'--check-args']))),4)
        for task in registry.ROWS:self.assertEqual(len(submit.planned(submit.parse_args([task,'--check-args']))),2)
        for key in registry.TARGETS:self.assertEqual(len(submit.planned(submit.parse_args([key,'--check-args']))),1)
        for target in ('all','t1_resume3000_original','mmau'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args([target,'--checkpoint','ambiguous.ckpt'])

    def test_two_cpu_models_four_catalogs_released_before_eight_vc_failure_isolation(self):
        for scenario in ('pass','cpu_only','first_model_fail','all_fail','pro_fail','vc_fail','prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,prepared,calls=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='all_fail' or scenario=='first_model_fail' and j.model=='t1_resume3000_original':raise ValueError('fixture model failed')
                    obj=Model();obj.key=j.model;refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepared.append(j.benchmark)
                    if scenario=='pro_fail' and j.benchmark==registry.BENCHMARK:raise ValueError('fixture pro dataset failed')
                    assets={'task':j.benchmark};return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[]
                def audit(obj,j,catalog):return dict(native_prompt_sha256='mismatch' if scenario=='prompt_mismatch' and obj.key=='acoustic_bodylast_qnorm' else 'tokens',option_mask_sha256='model_specific_'+obj.key)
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
runpy.run_module('samsone356m_resume_bodylast_eval.submit',run_name='__main__')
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
