"""Real native32/62-slot delta reentry numerics; production assets remain remote."""
import contextlib
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import weakref
import unittest
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_l14_28_delta_logitnorm_eval import arguments, registry, recurrent, runtime, benchmark, submit, preflight as eval_preflight, data
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import contract, model, checkpoint, preflight, adapters, recurrent as training
from samsone356m_eval import arguments as native_arguments
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests
from samsone356m_adqa_eval import scoring as adqa_scoring, arguments as adqa_arguments
from test_samsone356m_l14_28_delta_logitnorm import tiny_bundle, nonzero_adapters, dense_reference
from test_samsone356m_s2_l14_25x3_concat_gate import tokenizer_files

ROOT=Path(__file__).resolve().parents[1]
MODEL=registry.KEY


def job_args(step,task,*extra):
    return arguments.parse(['--step',str(step),'--benchmark',task,*extra])


def learned_adapters(decoder):
    nonzero_adapters(decoder)


def native_instance(*args,**kwargs):
    obj=native_tests.instance(*args,**kwargs)
    # The small encoder otherwise has no state; retain an explicit frozen buffer.
    obj.model.audio_encoder.register_buffer('frozen_fixture',torch.tensor([.125]))
    return obj


def instance(attention='sdpa', cached=True):
    obj=native_instance(attention)
    lm=obj.model.text_model.model;lm.config.use_cache=False
    training.install(lm);learned_adapters(lm.model)
    if cached:recurrent.enable(lm)
    obj.model.eval().requires_grad_(False);obj._s2_eval_model=MODEL
    return obj


def complete_tokenizer_instance(folder):
    token_dir=folder/'tokens';tokenizer_files(token_dir)
    wrapped,bundle,_=tiny_bundle(token_dir)
    from samsone.inference.models import Samsone356M
    obj=Samsone356M.__new__(Samsone356M);obj.__dict__.update(vars(bundle))
    obj.device=torch.device('cpu');obj.dtype=torch.float32;obj.max_new_tokens=100
    obj.model.text_model.tokens_map={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    obj._original_to_pruned_token_id={v:k for k,v in obj.model.text_model.tokens_map.items()}
    features=obj.feature_extractor
    class Features(torch.nn.Module):
        def forward(self,*values):return features(*values)
    obj.feature_extractor=Features();learned_adapters(obj.model.text_model.model.model)
    wrapped.eval();recurrent.enable(obj.model.text_model.model);obj.model.eval().requires_grad_(False)
    obj._s2_eval_model=MODEL
    return obj


def actual_payload(wrapped,init_sha=contract.RELEASED_SHA256,step=12789):
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(272824),
           initialization={'sha256':init_sha},execution=dict(kind='formal',smoke_updates=None),dataset_seal='historical_sealed_s2',code='historical_training_sha')
    optimizer=preflight.build_optimizer(wrapped,c['geometry'])
    return checkpoint.payload(wrapped,optimizer,c,step,[],model.frozen_digest(wrapped))


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_nonzero_cached_raw_T3_vs_independent_dense_matrices_and_wrong_bank_or_residual(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend);dec=obj.model.text_model.model.model
            x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long)
            with torch.inference_mode():
                got=dec(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
                dense=dense_reference(dec,x,mask)[2]
                torch.testing.assert_close(got,dense,rtol=1e-4,atol=1e-4)
                for wrong_formula in ('wrong_residual','wrong_delta','wrong_order'):
                    wrong=dense_reference(dec,x,mask,**{wrong_formula:True})[2]
                    self.assertGreater(float((got-wrong).abs().max()),.001,wrong_formula)
                disabled=copy.deepcopy(dec)
                for name,p in disabled.named_parameters():
                    if '.lora_banks.' in name and name.endswith('.B'):p.zero_()
                self.assertGreater(float((got-dense_reference(disabled,x,mask)[2]).abs().max()),1e-4)
                swapped=copy.deepcopy(dec)
                for layer in list(swapped.layers)[13:28]:
                    for module in adapters.modules(layer):
                        values={b:{k:v.clone() for k,v in module.lora_banks[b].state_dict().items()} for b in adapters.BANKS}
                        module.lora_banks['pass2'].load_state_dict(values['pass3'])
                        module.lora_banks['pass3'].load_state_dict(values['pass2'])
                self.assertGreater(float((got-dense_reference(swapped,x,mask)[2]).abs().max()),1e-4)

    def test_long501_prefix_increment_mask_positions_and_independent_cache_rejections(self):
        obj=instance();dec=obj.model.text_model.model.model
        x=torch.randn(1,501,16);mask=torch.ones(1,501,dtype=torch.long)
        with torch.inference_mode():
            result=dec(inputs_embeds=x,attention_mask=mask,use_cache=True)
            result.past_key_values.audit(501)
            next_x=torch.randn(1,2,16);whole=torch.cat((x,next_x),1)
            extended=dec(inputs_embeds=next_x,attention_mask=torch.ones(1,503,dtype=torch.long),
                past_key_values=result.past_key_values,use_cache=True)
            reference=copy.copy(dec);reference.__class__=training.RecurrentDecoder
            reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
            expected=reference(inputs_embeds=whole,attention_mask=torch.ones(1,503,dtype=torch.long),use_cache=False)
            torch.testing.assert_close(extended.last_hidden_state,expected.last_hidden_state[:,-2:],rtol=1e-4,atol=1e-4)
            with self.assertRaisesRegex(ValueError,'mask'):dec(inputs_embeds=x,attention_mask=mask[:,:-1],use_cache=True)
            padding=mask.clone();padding[0,2]=0
            with self.assertRaisesRegex(ValueError,'mask'):dec(inputs_embeds=x,attention_mask=padding,use_cache=True)
            with self.assertRaisesRegex(ValueError,'RoPE'):dec(inputs_embeds=x,attention_mask=mask,position_ids=torch.arange(1,502)[None],use_cache=True)
            dec.config.max_position_embeddings=500
            with self.assertRaisesRegex(ValueError,'context'):dec(inputs_embeds=x,attention_mask=mask,use_cache=True)
            dec.config.max_position_embeddings=2048
            cache=result.past_key_values
            cache.layers[28].keys=cache.layers[13].keys
            with self.assertRaisesRegex(ValueError,'alias'):cache.audit(503)
            wrong=recurrent.FullSequenceCache();wrong.layers.pop()
            with self.assertRaisesRegex(ValueError,'equal lengths'):wrong.audit(0)
            slot=recurrent.CacheSlot(recurrent.FullSequenceCache(),0,13)
            k=torch.randn(1,1,1,8)
            with self.assertRaises(ValueError):slot.update(k,k,14)
            slot.update(k,k,13)
            with self.assertRaises(ValueError):slot.update(k,k,13)
            foreign=recurrent.DynamicCache();foreign.update(k,k,0)
            with self.assertRaisesRegex(ValueError,'dedicated'):dec(inputs_embeds=x[:,:1],
                attention_mask=torch.ones(1,2,dtype=torch.long),past_key_values=foreign,use_cache=True)

    def test_causal_future_cannot_change_cached_prefix_states_or_KV(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend);dec=obj.model.text_model.model.model
            x=torch.randn(1,55,16);future=torch.randn(1,4,16)
            with torch.inference_mode():
                prefix=dec(inputs_embeds=x,attention_mask=torch.ones(1,55,dtype=torch.long),use_cache=True)
                full=dec(inputs_embeds=torch.cat((x,future),1),attention_mask=torch.ones(1,59,dtype=torch.long),use_cache=True)
                torch.testing.assert_close(prefix.last_hidden_state,full.last_hidden_state[:,:55],rtol=1e-4,atol=1e-4)
                for i in range(62):
                    torch.testing.assert_close(prefix.past_key_values.layers[i].keys,
                        full.past_key_values.layers[i].keys[:,:,:55],rtol=1e-4,atol=1e-4)

    def test_learned_SEP_changes_native_prefix_while_prompt_and_audio_processing_stay_equal(self):
        import soundfile as sf
        obj=instance();lm=obj.model.text_model.model
        with torch.no_grad():lm.lm_head.weight.zero_()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'clip.wav';sf.write(path,torch.sin(torch.arange(1600)/9).numpy(),16000)
            before=runtime.generate(obj,[path],'Which sound? a) rain b) wind')
            with torch.no_grad():obj.model.sep_token.add_(torch.linspace(-.3,.4,16))
            after=runtime.generate(obj,[path],'Which sound? a) rain b) wind')
        self.assertNotEqual(before['prefix'],after['prefix'])
        self.assertEqual(before['prompt_token_ids'],after['prompt_token_ids'])
        self.assertEqual(before['audio'],after['audio'])
        self.assertEqual(before['generated_token_ids'],[0]);self.assertEqual(after['generated_token_ids'],[0])

    def test_pass3_exception_cleans_banks_and_next_question_uses_fresh_history(self):
        obj=instance();dec=obj.model.text_model.model.model
        x=torch.randn(1,55,16);original=dec.layers[15].forward
        def failing(*a,**kw):
            if dec.layers[15].self_attn.q_proj.active_bank=='pass3':raise RuntimeError('injected pass3 failure')
            return original(*a,**kw)
        with torch.inference_mode():
            with patch.object(dec.layers[15],'forward',side_effect=failing):
                with self.assertRaisesRegex(RuntimeError,'pass3'):dec(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True)
            adapters.audit(dec)
            first=dec(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True)
            second=dec(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True)
            self.assertEqual(first.past_key_values.get_seq_length(),55)
            self.assertIsNot(first.past_key_values,second.past_key_values)
            torch.testing.assert_close(first.last_hidden_state,second.last_hidden_state,rtol=0,atol=0)
            self.assertEqual(dec.last_reentry_trace,(('pass2',28,13),('pass3',43,13)))
            expected=([(i,None) for i in range(13)]+
                [(i,b) for b in (None,'pass2','pass3') for i in range(13,28)]+[(i,None) for i in range(28,32)])
            self.assertEqual(dec.last_adapter_trace,tuple(expected))

    def test_learned_delta_eager_sdpa_six_increments_and_chunks_vs_original_training(self):
        for backend in ('eager','sdpa'):
            obj=instance(backend,cached=False);lm=obj.model.text_model.model
            reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
            parameters={n:id(p) for n,p in lm.named_parameters()};state={n:v.clone() for n,v in lm.state_dict().items()}
            recurrent.enable(lm)
            for length in (3,55,107):
                prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);past=None
                with torch.inference_mode():
                    for step in range(6):
                        out=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                        past=out.past_key_values
                        expected=reference(inputs_embeds=whole,attention_mask=mask,use_cache=False)
                        torch.testing.assert_close(out.last_hidden_state,expected.last_hidden_state[:,-out.last_hidden_state.shape[1]:],rtol=1e-4,atol=1e-4)
                        got=lm.lm_head(out.last_hidden_state[:,-1]);want=lm.lm_head(expected.last_hidden_state[:,-1])
                        torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(got.argmax(-1),want.argmax(-1)))
                        self.assertEqual(lm.model.last_layer_trace,contract.SCHEDULE);self.assertEqual(lm.model.last_gate_trace,(2,3))
                        self.assertEqual(lm.model.last_final_norm_calls,1)
                        self.assertEqual([past.get_seq_length(i) for i in range(62)],[whole.shape[1]]*62)
                        embed=torch.randn(1,2 if step==3 else 1,16);whole=torch.cat((whole,embed),1)
                        mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                self.assertNotEqual(past.layers[13].keys.data_ptr(),past.layers[28].keys.data_ptr())
                self.assertFalse(torch.equal(past.layers[13].keys,past.layers[28].keys))
            self.assertEqual(parameters,{n:id(p) for n,p in lm.named_parameters()})
            self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
            self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(32)))
            with self.assertRaises(ValueError):recurrent.enable(lm)

    def test_both_reentries_exact_previous_U_Y_and_order_on_all_current_positions(self):
        obj=instance();decoder=obj.model.text_model.model.model
        x=torch.randn(1,55,16);calls=[];original=decoder.reentry.enter
        def enter(u,y,bank,**kw):
            delta=y-u
            projected=torch.nn.functional.linear(delta,decoder.reentry.projection.weight)
            norm=projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+1e-5)*decoder.reentry.norm.weight
            want=u+torch.sigmoid(decoder.reentry.beta_logits[bank])*norm+decoder.reentry.step_biases[bank]
            got=original(u,y,bank,**kw)
            torch.testing.assert_close(got,want,rtol=1e-5,atol=1e-6)
            calls.append((u.clone(),y.clone(),got.clone(),bank))
            return got
        with torch.inference_mode(),patch.object(decoder.reentry,'enter',side_effect=enter):
            decoder(inputs_embeds=x,attention_mask=torch.ones(1,55,dtype=torch.long),use_cache=True)
        self.assertEqual([v[3] for v in calls],['pass2','pass3'])
        torch.testing.assert_close(calls[1][0],calls[0][2],rtol=0,atol=0)
        self.assertEqual(calls[0][0].shape,(1,55,16))
        self.assertFalse(torch.equal(calls[0][0],calls[0][1]))
        self.assertFalse(hasattr(decoder,'shared_gate'))

    def test_public_api_eos100_and_observation_cleanup_without_parameter_changes(self):
        import soundfile as sf
        for eos in (True,False):
            obj=instance();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            state={n:v.clone() for n,v in obj.model.state_dict().items()}
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'audio.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[p],'WHAT? a) one b) two',verify_cache=True)
                plain=runtime.generate(obj,[p],'WHAT? a) one b) two',observers=False)
                with patch.object(lm,'forward',side_effect=RuntimeError('explicit generation failure')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[p],'question')
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            for k in ('generated_token_ids','generated_text','prefix','prompt_token_ids'):self.assertEqual(observed[k],plain[k])
            self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(observed['checked_forwards'],len(observed['generated_token_ids']))
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,observed['prompt_token_ids'])
            self.assertNotIn('generate',lm.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in state.items()))

    def test_complete_official_tokenizer_native_generation_real_head_and_cache_reference(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);obj=complete_tokenizer_instance(folder)
            p=folder/'audio.wav';sf.write(p,torch.ones(1600).numpy()*.3,16000,subtype='PCM_16')
            got=runtime.generate(obj,[p],'Which sound? a) rain b) wind',verify_cache=True)
            plain=runtime.generate(obj,[p],'Which sound? a) rain b) wind',observers=False)
            for key in ('generated_token_ids','generated_text','prefix','prompt_token_ids'):self.assertEqual(got[key],plain[key])
            self.assertEqual(got['cache_reference']['status'],'PASS');self.assertEqual(got['cache_reference']['steps'],3)
            self.assertTrue(all(0<=i<34111 for i in got['generated_token_ids']))

    def test_wrong_cache_lengths_positions_precision_and_layer_inventory_rejected(self):
        obj=instance();lm=obj.model.text_model.model;x=torch.randn(1,3,16)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError,'positions'):lm.model(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True,cache_position=torch.arange(1,4))
            with self.assertRaisesRegex(ValueError,'FP32'):lm.model(inputs_embeds=x.bfloat16(),attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True)
            with self.assertRaisesRegex(ValueError,'no-cache'):lm.model(inputs_embeds=x,use_cache=False)
            out=lm.model(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long),use_cache=True)
            out.past_key_values.layers[1].keys=out.past_key_values.layers[1].keys[:,:,:-1]
            with self.assertRaisesRegex(ValueError,'equal lengths'):lm.model(inputs_embeds=x[:,:1],past_key_values=out.past_key_values,use_cache=True)
        wrong=native_instance(layers=30).model.text_model.model
        with self.assertRaisesRegex(ValueError,'32-layer'):recurrent.enable(wrong)

    def test_production960_reentry15_5_gqa_shapes_and4996800_added_parameters(self):
        from transformers import AutoConfig,LlamaForCausalLM
        cfg=AutoConfig.from_pretrained(native_arguments.PACKAGE/'assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
        with torch.device('meta'):lm=LlamaForCausalLM(cfg)
        self.assertEqual(len(lm.model.layers),32)
        self.assertEqual(lm.model.layers[13].self_attn.k_proj.out_features,320)
        shapes=[(960,960),(960,320),(960,320),(960,960),(960,2560),(960,2560),(2560,960)]
        banks=[adapters.LoRABank(a,b,'meta') for a,b in shapes]
        reentry=adapters.DeltaReentry(960)
        count=30*sum(p.numel() for b in banks for p in b.parameters())
        self.assertEqual(count,4070400)
        self.assertEqual(sum(p.numel() for p in reentry.parameters()),926400)
        self.assertEqual(count+sum(p.numel() for p in reentry.parameters()),4996800)
        with torch.no_grad():
            reentry.projection.weight.add_(torch.randn(960,960)*.003)
            reentry.norm.weight.uniform_(.7,1.2)
            reentry.beta_logits['pass2'].uniform_(-1.5,-.5)
            reentry.step_biases['pass2'].normal_(0,.01)
        u,y=torch.randn(1,3,960),torch.randn(1,3,960)
        p=torch.nn.functional.linear(y-u,reentry.projection.weight)
        want=u+torch.sigmoid(reentry.beta_logits['pass2'])*(p*torch.rsqrt(p.square().mean(-1,keepdim=True)+1e-5)*reentry.norm.weight)+reentry.step_biases['pass2']
        torch.testing.assert_close(reentry.enter(u,y,'pass2'),want,rtol=1e-5,atol=1e-6)

    def test_actual_schema103_three_exit_T3_equals_cached_raw_logits_no_loss_projection(self):
        from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import loss
        obj=instance(cached=False);lm=obj.model.text_model.model
        reference=copy.copy(lm.model);reference.config=copy.deepcopy(reference.config)
        reference.config.use_cache=False
        recurrent.enable(lm)
        x=torch.randn(1,57,16);mask=torch.ones(1,57,dtype=torch.long)
        blocks=[];gates=[];norms=[]
        hooks=[l.register_forward_pre_hook(lambda m,v,i=i:blocks.append(i)) for i,l in enumerate(reference.layers)]
        hooks += [reference.reentry.projection.register_forward_hook(lambda *_:gates.append(1)),
                  reference.norm.register_forward_hook(lambda *_:norms.append(1))]
        try:
            with torch.inference_mode(),patch.object(loss,'project',side_effect=AssertionError('eval entered LogitNorm loss')):
                t3=reference.three_exits(x,mask)[2]
                self.assertEqual(len(blocks),70);self.assertEqual(len(gates),2);self.assertEqual(len(norms),3)
                blocks.clear();gates.clear();norms.clear()
                cached=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True)
                self.assertEqual(len(blocks),62);self.assertEqual(len(gates),2);self.assertEqual(len(norms),1)
                torch.testing.assert_close(lm.lm_head(cached.last_hidden_state),lm.lm_head(t3),rtol=1e-4,atol=1e-4)
                out=runtime.cache_reference(obj,x,mask)
                self.assertTrue(out['argmax_equal'])
        finally:
            for h in hooks:h.remove()

    def test_native_prompt_context8192_no_training500_cap_no_question_EOS(self):
        with tempfile.TemporaryDirectory() as temp:
            obj=complete_tokenizer_instance(Path(temp));obj.model.text_model.model.config.max_position_embeddings=8192
            row=dict(id='long',row_index=0,prompt='long question '*450+'a) one b) two')
            got=runtime.audit_inputs(obj,None,[row])
            self.assertGreater(got['prompt_width_max'],500);self.assertEqual(got['context_limit'],8192)
            obj.model.text_model.model.config.max_position_embeddings=got['prompt_width_max']+99
            with self.assertRaises(data.adqa_data.AdmissionError):runtime.audit_inputs(obj,None,[row])


class Restoration(unittest.TestCase):
    def fixture(self,step):
        obj=native_instance();wrapped=model.TrainingModel(obj.model)
        learned_adapters(obj.model.text_model.model.model)
        saved=actual_payload(wrapped,step=step)
        saved['state_dict']={n:v.clone()+(.03 if model.trainable_name(n) else 0) for n,v in saved['state_dict'].items()}
        return obj,saved

    def test_actual_schema103_snapshot_model_only_strict_restore_and_original3epoch_recipe(self):
        for step,cursor in ((12789,[3,0]),):
            obj,saved=self.fixture(step)
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'snapshot.ckpt';torch.save(saved,path)
                loaded=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                audit=runtime.checkpoint_contract(loaded,MODEL,step)
                result=runtime.restore_state(obj.model,loaded,MODEL)
            self.assertEqual(audit['step'],step);self.assertEqual(audit['cursor'],cursor)
            self.assertEqual(audit['geometry']['total_steps'],12789);self.assertEqual(audit['geometry']['epochs'],3)
            self.assertFalse(audit['optimizer_restored']);self.assertFalse(audit['rng_restored'])
            self.assertTrue(result['trained_reentry_loaded']);self.assertFalse(result['optimizer_created'])
            self.assertTrue(result['trained_sep_loaded'])
            self.assertTrue(model.trainable_name('audio_lm.sep_token'))
            self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))

    def test_schema_route_step_cursor_recipe_and_adapter_contract_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        for step in registry.STEPS:
            _,saved=self.fixture(step);bad_values=[]
            for key,value in (('total_step',8526 if step==12789 else 12789),('cursor',[3,0] if step==8526 else [2,0]),
                ('epochs',2),('schema_version',2),('schema_version',101),('schema_version',102),('route','wrong'),('autocast',True),
                ('precision','bfloat16'),('contract_sha256','wrong')):
                bad_values.append({**saved,key:value})
            for change in ('epochs','radius','smoke','geometry','initialization','rank','alpha','beta','bias_placement','clip','sep'):
                bad={**saved,'contract':copy.deepcopy(saved['contract'])};c=bad['contract']
                if change=='epochs':c['recipe']['epochs']=2
                elif change=='radius':c['recipe']['loss']['radius']=2.3463
                elif change=='smoke':c['execution']=dict(kind='smoke',smoke_updates=2)
                elif change=='geometry':c['geometry']['total_steps']=8526
                elif change=='initialization':c['initialization']['sha256']='wrong'
                elif change=='rank':c['recipe']['adapters']['rank']=4
                elif change=='alpha':c['recipe']['adapters']['alpha']=32.0
                elif change=='beta':c['recipe']['adapters']['reentry']['gate_logits_init']=[0.,-2.]
                elif change=='clip':c['recipe']['gradient_clipping']['max_grad_norm']=2.0
                elif change=='sep':c['recipe']['sep_trainable']=False
                else:c['recipe']['adapters']['reentry']['formula']='wrong_residual_Y'
                bad['contract_sha256']=digest(c);bad_values.append(bad)
            for bad in bad_values:
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,MODEL,step)

    def test_invalid_tensor_frozen_alias_and_inventory_rejected(self):
        gate='audio_lm.text_model.model.model.reentry.projection.weight'
        for step in registry.STEPS:
            obj,saved=self.fixture(step)
            for kind in ('missing','extra','shape','dtype','nan','frozen','alias','digest','inventory'):
                bad={**saved,'state_dict':dict(saved['state_dict'])}
                if kind=='missing':bad['state_dict'].pop(gate)
                elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.ones(1)
                elif kind=='shape':bad['state_dict'][gate]=torch.ones(1)
                elif kind=='dtype':bad['state_dict'][gate]=bad['state_dict'][gate].bfloat16()
                elif kind=='nan':bad['state_dict'][gate]=torch.full_like(bad['state_dict'][gate],float('nan'))
                elif kind=='frozen':
                    key=next(n for n in bad['state_dict'] if n.startswith('audio_lm.audio_encoder.') and bad['state_dict'][n].is_floating_point())
                    bad['state_dict'][key]=bad['state_dict'][key]+.1
                elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
                elif kind=='inventory':bad['optimizer_inventory']=[]
                else:bad['frozen_sha256']='bad'
                with self.assertRaises(ValueError,msg=f'{step}/{kind}'):runtime.restore_state(obj.model,bad,MODEL)

    def test_construct_never_creates_optimizer_keeps_all_learned_state_then_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);initial=root/'initial';initial.write_bytes(b'released constructor interface fixture')
            for step in registry.STEPS:
                _,saved=self.fixture(step);path=root/f'{step}.ckpt';torch.save(saved,path)
                args=job_args(step,'adqa','--checkpoint',str(path),'--initial-checkpoint',str(initial))
                fresh=native_instance()
                with patch.object(runtime.native,'construct',return_value=(fresh,{**original_tests.MODEL,'checkpoint_sha256':contract.RELEASED_SHA256})), \
                     patch('torch.optim.AdamW',side_effect=AssertionError('model eval must not construct optimizer')):
                    obj,audit=runtime.construct(args)
                self.assertEqual(audit['s2_restore']['step'],step)
                self.assertEqual(audit['execution']['checkpoint_step'],step)
                self.assertEqual(type(obj.model.text_model.model.model),recurrent.CachedDecoder)
                self.assertEqual(audit['execution']['reentry_after_logical_blocks'],[28,43])
                self.assertEqual(audit['execution']['reentry_before_logical_blocks'],[29,44])
                self.assertTrue(audit['s2_restore']['trained_lora_loaded'])
                self.assertTrue(audit['s2_restore']['trained_step_biases_loaded'])
                self.assertTrue(audit['s2_restore']['trained_sep_loaded'])
                self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in obj.model.parameters()))
                self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
                x=torch.randn(1,7,16);mask=torch.ones(1,7,dtype=torch.long)
                self.assertEqual(runtime.cache_reference(obj,x,mask)['status'],'PASS')

    def test_missing_or_corrupted_lora_bank_and_step_bias_rejected(self):
        obj,saved=self.fixture(12789)
        root='audio_lm.text_model.model.model.'
        for key in (root+'layers.13.self_attn.q_proj.lora_banks.pass2.A',
                    root+'layers.27.mlp.down_proj.lora_banks.pass3.B',
                    root+'reentry.step_biases.pass2',root+'reentry.step_biases.pass3',
                    root+'reentry.projection.weight',root+'reentry.norm.weight',
                    root+'reentry.beta_logits.pass2',root+'reentry.beta_logits.pass3'):
            for kind in ('missing','shape','dtype','nan'):
                bad={**saved,'state_dict':dict(saved['state_dict'])}
                if kind=='missing':bad['state_dict'].pop(key)
                elif kind=='shape':bad['state_dict'][key]=torch.zeros(1)
                elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].half()
                else:bad['state_dict'][key]=torch.full_like(bad['state_dict'][key],float('nan'))
                with self.assertRaises(ValueError,msg=f'{key}/{kind}'):runtime.restore_state(obj.model,bad,MODEL)


class Pipeline(unittest.TestCase):
    def fixture(self,folder,step,task):
        if task=='adqa':
            records=adqa_tests.fixture(folder)
            return job_args(step,task,'--dataset-dir',str(folder),'--output-dir',str(folder.parent/'out')),records
        a,records=original_tests.FullEvaluation().fixtures(folder,task)
        values=['--dataset-dir',str(folder),'--metadata-json',str(a.metadata_json),'--audio-root',str(a.audio_root),
            '--evaluation-script',str(a.evaluation_script),'--output-dir',str(folder.parent/'out'),
            '--reference-root',str(folder.parent/'reference')]
        if task=='mmau':values+=['--parquet',str(a.parquet)]
        return job_args(step,task,*values),records

    @contextlib.contextmanager
    def admitted(self,a,generator):
        stack=contextlib.ExitStack()
        if a.benchmark!='adqa':
            from samsone_stage1.dataset import helpers
            mmau,mmar=helpers()
            stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
                'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
        stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**original_tests.MODEL,'checkpoint_sha256':str(a.checkpoint),'s2_restore':{'step':a.step,'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack:yield

    def test_three_full5000_original_scorers_ADQA_v3_empty_denominators_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for target,(step,task) in registry.TARGETS.items():
                a,records=self.fixture(Path(temp)/target/'data',step,task);calls=[]
                def generate(_m,_p,prompt,**kw):
                    calls.append(prompt)
                    out=adqa_tests.raw_generation(prompt) if task=='adqa' else original_tests.generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admitted(a,generate):
                    if task!='adqa':parent_tests.reference_artifacts(a,a.reference_dir)
                    report=benchmark.run(a)
                count=registry.ROWS[task]
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(report['rows_completed'],count)
                self.assertEqual(len(calls),count+1);self.assertEqual(report['checkpoint_step'],step)
                if task=='adqa':
                    self.assertEqual(report['scoring']['policy'],adqa_scoring.POLICY)
                    self.assertEqual(report['scoring']['total'],3000);self.assertEqual(report['scoring']['accuracy_percent'],60.)
                    self.assertEqual(report['empty_answers'],600);self.assertFalse(report['official_script'])
                else:
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['empty_answers'],250)
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *x,**kw:self.fail('completed rows regenerated')):resumed=benchmark.run(a)
                self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],count)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_ADQA13_partial_tail_resume2987_and_checkpoint_output_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data',12789,'adqa');count=0
            def generate(_m,_p,prompt,**kw):
                nonlocal count
                if kw.get('observers',True):
                    count+=1
                    if count==14:raise RuntimeError('interruption fixture')
                out=adqa_tests.raw_generation(prompt)
                if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                return out
            with self.admitted(a,generate):first=benchmark.run(a)
            self.assertEqual(first['rows_completed'],13,first)
            with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
            calls=[]
            def finish(_m,_p,prompt,**kw):calls.append(prompt);return adqa_tests.raw_generation(prompt)
            with self.admitted(a,finish):last=benchmark.run(a)
            self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),2987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
            b=copy.copy(a);b.checkpoint=a.checkpoint.with_name('different.ckpt')
            with self.admitted(b,lambda *x,**kw:self.fail('cross-checkpoint output reused')):bad=benchmark.run(b)
            self.assertEqual(bad['status'],'FAILED');self.assertEqual(bad['failed_phase'],'claim_output')

    def test_bindings_reference_and_unmodified_ADQA_parser_edgecases(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data',12789,'mmar')
            with self.admitted(a,None):parent_tests.reference_artifacts(a,a.reference_dir)
            for key in arguments.BINDINGS:
                bad=copy.copy(a);setattr(bad,'expected_'+key+'_sha256','changed')
                with self.admitted(bad,lambda *x,**kw:self.fail('mismatched binding generated')):result=benchmark.run(bad)
                self.assertEqual(result['status'],'FAILED');self.assertIn('changed since CPU',result['error'])
            catalog=json.loads((a.reference_dir/'input_catalog.json').read_text());catalog[0]['audio_source_sha256']='changed'
            common.write_json(a.reference_dir/'input_catalog.json',catalog)
            with self.admitted(a,None):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'validate_complete_dataset')
        self.assertEqual(adqa_scoring.parse('D',['G','D','E','A#'])['choice_indices'],[1])
        self.assertEqual(adqa_scoring.parse('d)',['G','D','E','A#'])['choice_indices'],[3])
        self.assertEqual(adqa_scoring.parse('a)',['','Entered','Did not enter'])['reason'],'empty_choice_slot')
        self.assertEqual(adqa_scoring.parse('none',['None','None','Music'])['choice_indices'],[0,1])


class Entries(unittest.TestCase):
    def test_three_exact_targets_paths_protocols_single3090_and_argument_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.step,j.benchmark) for j in jobs],list(registry.TARGETS.values()))
        self.assertEqual(len({j.output_dir for j in jobs}),3)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.step).absolute())
            self.assertIn(registry.RUN,str(j.checkpoint));self.assertIn(f'step-{j.step}',str(j.output_dir))
            self.assertEqual(arguments.protocol(j.benchmark),adqa_arguments.protocol() if j.benchmark=='adqa' else native_arguments.protocol())
            cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.step,j.step);self.assertEqual(back.checkpoint,j.checkpoint)
        for argv in (['all','--checkpoint','wrong'],['all','--output-dir','bad'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):job_args(8526,'mmau')

    def test_one_CPU_load_release_and_independent_dataset_or_submission_failures(self):
        for scenario in ('pass','cpu_only','model_fail','mmar_fail','vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                loads=[];datasets=[];calls=[];models=[]
                class Shell:pass
                def load(j):
                    self.assertTrue(all(ref() is None for ref in models),'previous model still retained')
                    loads.append(j.step)
                    if scenario=='model_fail':raise ValueError('bad model fixture')
                    obj=Shell();obj.step=j.step;models.append(weakref.ref(obj))
                    return obj,dict(model=dict(checkpoint_sha256=str(j.step)))
                def prepare(j):
                    datasets.append(j.benchmark)
                    if scenario=='mmar_fail' and j.benchmark=='mmar':raise ValueError('MMAR fixture failed')
                    assets=data.assets(j)
                    return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[{}]
                def text(obj,j,catalog):
                    return dict(native_prompt_sha256='tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in models),'vc before model release')
                    calls.append(cmd)
                    return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(eval_preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',side_effect=lambda j:{'fixture':j.benchmark}),patch.object(runtime,'audit_inputs',new=text), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,[12789])
                self.assertEqual(datasets.count('adqa'),0 if scenario=='model_fail' else 1)
                expected={'pass':3,'cpu_only':0,'model_fail':0,'mmar_fail':2,'vc_fail':3}[scenario]
                self.assertEqual(len(calls),expected)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                for cmd in calls:
                    back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.expected_checkpoint_sha256,str(back.step))

    def test_preview_without_ML_and_real_bash_chain_and_no_ML_CPU_rescore(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','soundfile','torchaudio'):raise RuntimeError('unexpected ML import')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone356m_l14_28_delta_logitnorm_eval.submit',run_name='__main__')
'''
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
        child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh'),'all','--check-args'],
                env={**env,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'},capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),3)
            a,_=Pipeline().fixture(folder/'data',12789,'adqa')
            with contextlib.redirect_stdout(io.StringIO()):records,audit,catalog=data.prepare(a)
            a.output_dir.mkdir()
            common.write_json(a.output_dir/'input_catalog.json',catalog)
            common.write_json(a.output_dir/'run_config.json',dict(benchmark='adqa',input_catalog_sha256=common.sha(catalog),scoring_policy=adqa_scoring.POLICY))
            rows=adqa_tests.rows_for(catalog)
            (a.output_dir/'raw_generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            script=script[:script.index("sys.argv=['submit'")]+f"sys.argv=['score','--source-output-dir',{str(a.output_dir)!r}]\nrunpy.run_module('samsone356m_l14_28_delta_logitnorm_eval.score',run_name='__main__')\n"
            child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual(json.loads(child.stdout)['total'],3000)

    def test_old_sources_and_entire_RM_preserved(self):
        parents=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for name,sha in parents.items():self.assertEqual(common.file_sha(ROOT/name),sha,name)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])



def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()

class MountAliasTests(unittest.TestCase):
    def roots(self, temp, task):
        fixture=Pipeline()
        left,_=fixture.fixture(Path(temp)/'login'/'data',12789,task)
        left.dataset_dir=Path(temp)/'login'/'data'
        # Exercise MMAU's real official-ID-file branch together with embedded
        # byte fallbacks. MMAR already resolves every file to an absolute path.
        if task=='mmau':
            shutil.copyfile(left.audio_root/'shared.wav',left.audio_root/'id-0.wav')
        right_root=Path(temp)/'compute'/'data'
        shutil.copytree(left.dataset_dir,right_root)
        right=copy.copy(left)
        for key in ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script'):
            value=getattr(left,key)
            if value is not None:
                setattr(right,key,right_root/value.relative_to(left.dataset_dir))
        return left,right

    @contextlib.contextmanager
    def official_admission(self, task):
        mmau,mmar=common_dataset_helpers()
        with patch.object(mmau if task=='mmau' else mmar,
            'audit_mmau_v051525' if task=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS'}):
            yield

    def reference(self,a,catalog,folder):
        from samsone356m_eval.arguments import protocol
        a.reference_root=folder;a.reference_dir=folder/a.benchmark;a.reference_dir.mkdir(parents=True)
        key=data.official_score.prediction_key(a.evaluation_script)
        config=dict(benchmark=a.benchmark,protocol=protocol(),metadata_sha256=common.file_sha(a.metadata_json),
            scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
        for name,value in [('run_config.json',config),('input_catalog.json',catalog),('evaluation_report.json',
            dict(status='PASS',rows_completed=1000,official_evaluation={'status':'PASS','reported_rows':1000}))]:
            common.write_json(a.reference_dir/name,value)

    def test_real_readers_two_roots_same_hash_reference_pass_and_transient_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                left,right=self.roots(Path(temp)/task,task)
                with self.official_admission(task):
                    _,_,old=data.official_data.prepare(left)
                    self.reference(left,old,Path(temp)/task/'reference')
                    right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                    # This was the exact defect: the old reference compares
                    # content/metadata and passes, but raw absolute catalogs vary.
                    _,_,old_right=data.official_data.prepare(right)
                    self.assertNotEqual(common.sha(old),common.sha(old_right))
                    key=data.official_score.prediction_key(right.evaluation_script)
                    self.assertEqual(data.comparison.check(right,old_right,key)['status'],'PASS')
                    _,la,lc=data.prepare(left);_,ra,rc=data.prepare(right)
                    self.assertEqual(lc,rc);self.assertEqual(la['catalog_sha256'],ra['catalog_sha256'])
                    self.assertEqual(la['assets_sha256'],ra['assets_sha256'])
                    self.assertNotEqual(la['legacy_absolute_catalog_sha256'],ra['legacy_absolute_catalog_sha256'])
                    self.assertEqual(la['catalog_path_policy'],data.CATALOG_PATH_POLICY)
                    ls=next(data.iterate(left,data.official_data.official(left)[0]))
                    rs=next(data.iterate(right,data.official_data.official(right)[0]))
                    self.assertNotEqual(ls['audio']['path'],rs['audio']['path'])
                    self.assertEqual(data.describe(left,ls),data.describe(right,rs))
                    self.assertEqual(data.describe(left,ls),lc[0])
                    self.assertEqual(lc[0]['audio_path_scope'],'audio_root')

    def test_actual_mmar_cross_root_binding_generation_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left)
                self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                _,audit,catalog=data.prepare(left)
            for a in (left,right):
                a.output_dir=Path(temp)/'same_output'
                a.expected_catalog_sha256=audit['catalog_sha256']
                a.expected_assets_sha256=audit['assets_sha256']
                a.expected_native_prompt_sha256='tokens'
                a.expected_checkpoint_sha256=str(a.checkpoint)
                a.expected_source_sha256=arguments.source_identity()
            calls=[]
            def generate(_m,_paths,prompt,**kw):
                calls.append(_paths[0]);result=original_tests.generation(prompt)
                if kw.get('verify_cache'):result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with Pipeline().admitted(right,generate):result=benchmark.run(right)
            self.assertEqual(result['status'],'PASS',result)
            self.assertEqual(len(calls),1001);self.assertTrue(all(Path(p).is_relative_to(right.audio_root) for p in calls))
            raw=(right.output_dir/'raw_generations.jsonl').read_bytes()
            with Pipeline().admitted(left,lambda *x,**kw:self.fail('regenerated on alternate mount')):
                resumed=benchmark.run(left)
            self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
            self.assertEqual(raw,(left.output_dir/'raw_generations.jsonl').read_bytes())

    def test_changed_audio_or_metadata_still_fails_original_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left);self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                audio=right.audio_root/'shared.wav';before=audio.read_bytes();audio.write_bytes(before+b'changed')
                with self.assertRaisesRegex(ValueError,'audio_source_sha256'):data.prepare(right)
                audio.write_bytes(before)
                rows=json.loads(right.metadata_json.read_text());rows[0]['question']+='changed'
                right.metadata_json.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError,'metadata_sha256'):data.prepare(right)

    def test_full_relative_path_source_kind_and_external_identity_are_preserved(self):
        a=types.SimpleNamespace(benchmark='mmar',audio_root=Path('one/audio').absolute(),dataset_dir=Path('one').absolute())
        record=dict(audio_source_kind='file',audio_path=str(a.audio_root/'nested'/'clip.wav'),audio_source_sha256='same')
        normalized=data.portable_record(a,record)
        self.assertEqual(normalized['audio_path'],'nested/clip.wav');self.assertEqual(normalized['audio_path_scope'],'audio_root')
        other=data.portable_record(a,{**record,'audio_path':str(a.audio_root/'other'/'clip.wav')})
        self.assertNotEqual(common.sha(normalized),common.sha(other))
        changed={**normalized,'audio_source_kind':'embedded_encoded_bytes'}
        self.assertNotEqual(common.sha(normalized),common.sha(changed))
        # Sharing a basename or a string prefix is never enough for containment.
        outside={**record,'audio_path':str(a.audio_root.parent/'audio_other'/'clip.wav')}
        outside=data.portable_record(a,outside)
        self.assertEqual(outside['audio_path_scope'],'dataset_dir')
        absolute=data.portable_record(a,{**record,'audio_path':str(a.dataset_dir.parent/'external'/'clip.wav')})
        self.assertEqual(absolute['audio_path_scope'],'external_absolute')
        self.assertTrue(Path(absolute['audio_path']).is_absolute())
        embedded={'audio_source_kind':'embedded_encoded_bytes','audio_source_sha256':'same'}
        self.assertEqual(data.portable_record(a,embedded),embedded)

    def test_binding_failure_reports_expected_and_actual_without_ignoring_changes(self):
        a=types.SimpleNamespace(expected_catalog_sha256='before')
        with self.assertRaisesRegex(ValueError,'expected=before, actual=after'):
            benchmark.binding_check(a,'catalog','after')


