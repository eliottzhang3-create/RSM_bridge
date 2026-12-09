"""Schema8 restore/cache numerics and full5000 reader/scorer/resume controls."""
import contextlib
import copy
import hashlib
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
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_layer_attn2_eval import arguments, benchmark, data, decoder, preflight, registry, runtime, submit
from samsone356m_s2_layer_attn2_suffix_kv_gate_m2 import adapters, checkpoint, contract, model as training
from samsone356m_s2_layer_attn2_suffix_kv_gate_m2.recurrent import LayerAttentionDecoder
from samsone356m_adqa_eval import scoring as adqa_score
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone356m_suffix_kv_eval as suffix_tests
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone_eval as old_tests

ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = ROOT/'.attn2_eval_test_runtime'
TEMP_ROOT.mkdir(exist_ok=True)


def temporary():
    return tempfile.TemporaryDirectory(prefix='run_', dir=TEMP_ROOT)


def native(backend='sdpa'):
    from transformers import LlamaForCausalLM
    obj = native_tests.instance(backend)
    cfg = copy.deepcopy(obj.model.text_model.model.config); cfg.vocab_size=34111; cfg.max_position_embeddings=8192
    obj.model.text_model.model = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
    obj.model.text_model.embedding_layer = obj.model.text_model.model.get_input_embeddings()
    tokenizer, reverse, _ = suffix_tests.real_tokens(); tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    obj.model.text_model.tokenizer = tokenizer
    obj.model.text_model.tokens_map = {v:k for k,v in reverse.items()}
    obj._original_to_pruned_token_id = reverse
    return obj


def learned(obj):
    wrapped = training.TrainingModel(obj.model).eval()
    with torch.no_grad():
        for name,p in wrapped.named_parameters():
            if '.attention_gate_logits.' in name:
                p.add_(torch.randn_like(p)*.7)
            if name.endswith('.lora_b'):
                p.normal_(0,.025)
            if name.startswith('audio_lm.projector.'):
                p.add_(torch.randn_like(p)*.002)
    return wrapped


def payload(wrapped):
    c = dict(recipe=copy.deepcopy(contract.RECIPE), geometry=contract.geometry(272824),
        code='historical_not_a_gate', dataset_seal='not_read', initialization={'sha256':'original'})
    from samsone356m_s2_layer_attn2_suffix_kv_gate_m2.preflight import build_optimizer
    opt = build_optimizer(wrapped,c['geometry'])
    return checkpoint.payload(wrapped,opt,c,8526,[],training.frozen_digest(wrapped))


def generation(text='red'):
    return dict(generated_text=text, generated_token_ids=[3,0], prompt_token_ids=[7,8],
        prefix={'fixture':True}, stop_reason='eos_token')


def literal_reference(decoder, inputs, attention):
    """Independent full32 effective matrices, explicit RoPE/softmax and gates."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    positions = (attention.long().cumsum(-1)-1).clamp_min(0)
    width, batch = inputs.shape[1], inputs.shape[0]
    cos, sin = decoder.rotary_emb(inputs, positions)
    visible = torch.tensor([[[bool(attention[b, k]) and k <= q if bool(attention[b, q]) else k == q
        for k in range(width)] for q in range(width)] for b in range(batch)], device=inputs.device)

    def norm(module, x):
        return x * (x.square().mean(-1, keepdim=True)+module.variance_epsilon).rsqrt() * module.weight

    def project(module, x, bank='primary'):
        weights = module.banks[bank]
        return F.linear(x, module.base.weight, module.base.bias) + F.linear(
            F.linear(x, weights.lora_a), weights.lora_b)*weights.scale

    def attention_output(layer, x, bank, start, prefix=None):
        att, length = layer.self_attn, x.shape[1]
        d = att.head_dim
        q = project(att.q_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        k = project(att.k_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        v = project(att.v_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos[:, start:start+length], sin[:, start:start+length])
        original_kv = k, v
        if prefix is not None:
            k, v = torch.cat((prefix[0], k), -2), torch.cat((prefix[1], v), -2)
        k = k.repeat_interleave(q.shape[1]//k.shape[1], dim=1)
        v = v.repeat_interleave(q.shape[1]//v.shape[1], dim=1)
        probability = ((q @ k.transpose(-1, -2))*d**-.5).masked_fill(
            ~visible[:, None, start:start+length], float('-inf')).softmax(-1)
        output = project(att.o_proj, (probability @ v).transpose(1, 2).reshape_as(x), bank)
        return output, original_kv

    h = inputs * attention[:, :, None]
    # Fixed selection independently spelled out instead of importing schedule.
    selected = {9, 12, 13, 14, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}
    p = 53
    for i, layer in enumerate(decoder.layers):
        first_attention, (k, v) = attention_output(layer, norm(layer.input_layernorm, h), 'primary', 0)
        z = (h + first_attention) * attention[:, :, None]
        if i in selected:
            extra, _ = attention_output(layer, norm(layer.input_layernorm, z[:, p:]), 'attn_t2', p,
                                       (k[:, :, :p], v[:, :, :p]))
            suffix = (z[:, p:] + torch.sigmoid(decoder.attention_gate_logits[str(i)])*extra) * attention[:, p:, None]
            z = torch.cat((z[:, :p], suffix), 1)
        u = norm(layer.post_attention_layernorm, z)
        mlp = layer.mlp
        h = (z + project(mlp.down_proj, F.silu(project(mlp.gate_proj, u))*project(mlp.up_proj, u))) * attention[:, :, None]
    return norm(decoder.norm, h) * attention[:, :, None]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schema8_complete_restore_keeps_all_learned_banks_gates_and_projector(self):
        obj=native();wrapped=learned(obj);saved=payload(wrapped)
        with temporary() as temp:
            path=Path(temp)/'schema8.ckpt';torch.save(saved,path)
            a=arguments.parse(['--benchmark','mmau','--checkpoint',str(path)])
            with patch.object(runtime.native,'construct',side_effect=lambda *x,**kw:(native(),dict(old_tests.MODEL,checkpoint_sha256='original'))):
                out,audit=runtime.construct(a)
            self.assertEqual(audit['s2_restore']['schema_version'],8)
            self.assertFalse(audit['s2_restore']['optimizer_restored']);self.assertFalse(audit['s2_restore']['rng_restored'])
            self.assertEqual(audit['s2_restore']['cursor'],[2,0]);self.assertEqual(audit['execution']['cache_slots'],49)
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in out.model.state_dict().items()))
            self.assertEqual(sum(isinstance(m,adapters.MultiLoRALinear) for m in out.model.modules()),224)
            self.assertEqual(sum('attn_t2' in m.banks for m in out.model.modules() if isinstance(m,adapters.MultiLoRALinear)),68)
            gates=out.model.text_model.model.model.attention_gate_logits
            self.assertEqual(set(gates),{str(i) for i in registry.SELECTED})
            self.assertTrue(any(not bool((g==-2).all()) for g in gates.values()))
            self.assertIs(out.model.text_model.embedding_layer.weight,out.model.text_model.model.lm_head.weight)
            self.assertTrue(all(not m.training for m in out.model.modules()))
            self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in out.model.parameters()))

    def test_wrong_schema_route_recipe_gate_rank_and_model_inventory_rejected(self):
        saved=payload(learned(native()))
        for field,value in (('schema_version',7),('route','other'),('total_step',4263),('cursor',[1,0]),('precision','bfloat16')):
            with self.assertRaises(ValueError):runtime.checkpoint_contract({**saved,field:value},registry.KEY)
        for mode in ('rank','gate','recipe','geometry','checksum'):
            bad=copy.deepcopy(saved)
            if mode=='rank':bad['adapter_config']['loop_rank']=16
            elif mode=='gate':bad['adapter_config']['gate_logit_init']=0.
            elif mode=='recipe':bad['contract']['recipe']['layer_attention']['selected_zero_based']=[9]
            elif mode=='geometry':bad['contract']['geometry']['rows']=1
            else:bad['contract_sha256']='wrong'
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,registry.KEY)
        for mode in ('missing_t2','extra_loop','gate_shape','missing_gate','nan','dtype','frozen','alias'):
            target=native();training.TrainingModel(target.model).eval();bad=copy.deepcopy(saved);state=bad['state_dict']
            key=next(n for n in state if '.attn_t2.' in n)
            gate=next(n for n in state if '.attention_gate_logits.' in n)
            if mode=='missing_t2':state.pop(key)
            elif mode=='extra_loop':state[key.replace('.attn_t2.','.loop_t3.')]=state[key]
            elif mode=='gate_shape':state[gate]=state[gate].flatten()
            elif mode=='missing_gate':state.pop(gate)
            elif mode=='nan':state[gate][0,0,0]=float('nan')
            elif mode=='dtype':state[key]=state[key].bfloat16()
            elif mode=='frozen':state['audio_lm.sep_token'][0]+=1
            else:state['audio_lm.text_model.model.lm_head.weight']=state['audio_lm.text_model.model.lm_head.weight'].clone()+1
            with self.assertRaises(ValueError,msg=mode):runtime.restore_state(target.model,bad,registry.KEY)

    def test_learned_cache_six_steps_and_chunks_vs_actual_training_eager_sdpa(self):
        for backend in ('eager','sdpa'):
            obj=native(backend);learned(obj);lm=obj.model.text_model.model
            obj._s2_eval_model=registry.KEY
            reference=copy.copy(lm.model);reference.config=copy.deepcopy(lm.config)
            ids={n:id(p) for n,p in lm.named_parameters()};values={n:v.clone() for n,v in lm.state_dict().items()}
            decoder.enable(lm);obj.model.eval().requires_grad_(False)
            self.assertEqual(ids,{n:id(p) for n,p in lm.named_parameters()})
            self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in values.items()))
            for length in (58,71,109):
                whole=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long);past=decoder.AttentionCache(53)
                prefix_values=None
                with torch.inference_mode():
                    for step in range(6):
                        chunk=whole if step==0 else embed
                        out=lm.model(inputs_embeds=chunk,attention_mask=mask,past_key_values=past,use_cache=True)
                        want=reference(inputs_embeds=whole,attention_mask=mask,prefix_length=53).last_hidden_state
                        torch.testing.assert_close(out.last_hidden_state,want[:,-chunk.shape[1]:],rtol=1e-4,atol=1e-4)
                        logits=lm.lm_head(out.last_hidden_state[:,-1]);expected=lm.lm_head(want[:,-1])
                        self.assertTrue(torch.equal(logits.argmax(-1),expected.argmax(-1)))
                        self.assertEqual([past.get_seq_length(i) for i in range(49)],[whole.shape[1]]*49)
                        self.assertEqual(lm.model.last_attention_trace,registry.ATTENTION_SCHEDULE)
                        self.assertEqual(lm.model.last_ffn_trace,tuple(range(32)))
                        self.assertEqual(lm.model.last_gate_trace,registry.SELECTED)
                        if prefix_values is None:
                            prefix_values={i:(k.clone(),v.clone(),id(k),id(v)) for i,(k,v) in past.prefixes.items()}
                        for i,(k,v) in past.prefixes.items():
                            bk,bv,ik,iv=prefix_values[i]
                            self.assertEqual((id(k),id(v)),(ik,iv));self.assertTrue(torch.equal(k,bk) and torch.equal(v,bv))
                        # Include a multi-token increment to test the causal mask.
                        width=2 if step==2 else 1
                        embed=lm.get_input_embeddings()(expected.argmax(-1)[:,None].expand(-1,width))
                        whole=torch.cat((whole,embed),1);mask=torch.cat((mask,torch.ones(1,width,dtype=torch.long)),1)
                    self.assertEqual(runtime.cache_reference(obj,whole,mask,53)['status'],'PASS')

    def test_independent_explicit_formula_with_nonzero_banks_and_channel_gates(self):
        for backend in ('eager','sdpa'):
            obj=native(backend);learned(obj);lm=obj.model.text_model.model
            ref=copy.copy(lm.model);ref.config=copy.deepcopy(lm.config)
            decoder.enable(lm);obj.model.eval().requires_grad_(False)
            with torch.inference_mode():
                x=torch.randn(1,61,16);mask=torch.ones(1,61,dtype=torch.long)
                actual=lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=decoder.AttentionCache(53)).last_hidden_state
                expected=literal_reference(ref,x,mask)
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
                # The added attention must change Suffix; Prefix remains causal.
                before=actual.clone()
                for g in lm.model.attention_gate_logits.values():g.fill_(-1000.)
                off=lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=decoder.AttentionCache(53)).last_hidden_state
                torch.testing.assert_close(before[:,:53],off[:,:53],rtol=0,atol=0)
                self.assertGreater(float((before[:,53:]-off[:,53:]).abs().max()),1e-5)

    def test_prefix_source_is_primary_only_and_secondary_suffix_history_is_separate(self):
        obj=native();learned(obj);lm=obj.model.text_model.model
        ref=copy.copy(lm.model);ref.config=copy.deepcopy(lm.config)
        expected={}
        def observer(kind,parts):
            if kind=='attention_repeat':
                expected[parts['layer']]=tuple(v.clone() for v in parts['prefix'])
        x=torch.randn(1,60,16);mask=torch.ones(1,60,dtype=torch.long)
        with torch.inference_mode():
            ref(inputs_embeds=x,attention_mask=mask,prefix_length=53,observer=observer)
            decoder.enable(lm);obj.model.eval().requires_grad_(False);cache=decoder.AttentionCache(53)
            lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=cache)
            for i,(k,v) in cache.prefixes.items():
                torch.testing.assert_close(k,expected[i][0],rtol=1e-4,atol=1e-4)
                torch.testing.assert_close(v,expected[i][1],rtol=1e-4,atol=1e-4)
            for slot,(i,bank) in enumerate(registry.ATTENTION_SCHEDULE):
                if bank=='attn_t2':
                    self.assertEqual(cache.layers[slot].keys.shape[-2],7)
                    self.assertEqual(cache[slot][0].shape[-2],60)
                    self.assertIs(cache.layers[slot].prefix,cache.prefixes[i])

    def test_invalid_cache_positions_mask_and_exception_bank_cleanup(self):
        obj=native();learned(obj);lm=obj.model.text_model.model;decoder.enable(lm);obj.model.eval().requires_grad_(False)
        x=torch.randn(1,60,16);mask=torch.ones(1,60,dtype=torch.long)
        cases=[dict(past_key_values=None),dict(past_key_values=decoder.AttentionCache(53),position_ids=torch.arange(1,61)[None]),
            dict(past_key_values=decoder.AttentionCache(53),attention_mask=torch.zeros_like(mask)),
            dict(past_key_values=decoder.AttentionCache(53),cache_position=torch.arange(1,61)),
            dict(past_key_values=decoder.AttentionCache(53),use_cache=False)]
        with torch.inference_mode():
            for extra in cases:
                args=dict(inputs_embeds=x,attention_mask=mask);args.update(extra)
                with self.assertRaises(ValueError):lm.model(**args)
            att=lm.model.layers[9].self_attn;original=att.forward
            def fail(*args,**kw):
                if att.q_proj.active_bank=='attn_t2':raise RuntimeError('second attention failure')
                return original(*args,**kw)
            with patch.object(att,'forward',side_effect=fail):
                with self.assertRaises(RuntimeError):lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=decoder.AttentionCache(53))
            self.assertTrue(all(m.active_bank=='primary' for m in lm.modules() if isinstance(m,adapters.MultiLoRALinear)))
            lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=decoder.AttentionCache(53))

    def test_corrupt_prefix_provenance_and_suffix_history_are_rejected(self):
        obj=native();learned(obj);lm=obj.model.text_model.model;decoder.enable(lm);obj.model.eval().requires_grad_(False)
        with torch.inference_mode():
            x=torch.randn(1,60,16);mask=torch.ones(1,60,dtype=torch.long)
            slot=registry.ATTENTION_SCHEDULE.index((9,'attn_t2'))
            for mode in ('prefix','suffix_length'):
                cache=decoder.AttentionCache(53)
                lm.model(inputs_embeds=x,attention_mask=mask,past_key_values=cache)
                if mode=='prefix':cache.layers[slot].prefix=tuple(v.clone() for v in cache.layers[slot].prefix)
                else:cache.layers[slot].keys=cache.layers[slot].keys[:,:,:-1]
                with self.assertRaises(ValueError,msg=mode):cache.audit(60)

    def test_public_hf_eos_max100_observer_parity_audio_once_and_hook_cleanup(self):
        for eos in (True,False):
            obj=native();learned(obj);lm=obj.model.text_model.model;decoder.enable(lm);obj._s2_eval_model=registry.KEY
            obj.model.eval().requires_grad_(False)
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:
                    lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight.fill_(.01)
                    lm.get_input_embeddings().weight[3].fill_(1)
            with temporary() as temp:
                import soundfile as sf
                path=Path(temp)/'audio.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[path],'WHAT? a) red b) blue',question='WHAT?',verify_cache=True)
                plain=runtime.generate(obj,[path],'WHAT? a) red b) blue',question='WHAT?',observers=False)
                self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
                self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertEqual(observed['cache_slots'],49)
                self.assertEqual(observed['logical_layers'],32);self.assertEqual(observed['attention_calls_per_forward'],49)
                self.assertEqual(observed['ffn_calls_per_forward'],32)
                self.assertEqual(observed['audio_encoder_calls'],1)
                for key in benchmark.PARITY_KEYS:self.assertEqual(observed[key],plain[key])
                with patch.object(lm,'forward',side_effect=RuntimeError('failure')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[path],'WHAT? a) red b) blue',question='WHAT?')
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertNotIn('generate',lm.__dict__)

    def test_production_meta_and_actual960_gqa_second_attention_projector(self):
        from transformers import AutoConfig,LlamaForCausalLM
        from samsone356m_s2_layer_attn2_suffix_kv_gate_m2.recurrent import install,repeated_attention_block
        config=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);config.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(config);lm.requires_grad_(False);install(lm)
        primary=sum(p.numel() for n,p in lm.named_parameters() if '.banks.primary.' in n)
        secondary=sum(p.numel() for n,p in lm.named_parameters() if '.banks.attn_t2.' in n)
        self.assertEqual((primary,secondary),(8683520,870400))
        self.assertEqual(sum(p.numel() for p in lm.model.attention_gate_logits.values()),16320)
        decoder.enable(lm)
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        from samsone.models.projectors import NonLinearProjector
        layer=LlamaDecoderLayer(config,9).float().eval().requires_grad_(False)
        for parent,name in adapters.LORA_TARGETS:
            owner=getattr(layer,parent);m=adapters.MultiLoRALinear(getattr(owner,name),adapters.AdapterConfig())
            if parent=='self_attn':m.add_second_attention(adapters.AdapterConfig())
            setattr(owner,name,m)
        layer.eval();projector=NonLinearProjector(384,960).eval()
        with torch.inference_mode():
            for m in layer.modules():
                if isinstance(m,adapters.MultiLoRALinear):
                    for bank in m.banks.values():bank.lora_b.normal_(0,.001)
            x=projector(torch.randn(1,60,384),torch.ones(1,60))[0]
            positions=torch.arange(60);rope=LlamaRotaryEmbedding(config)(x,positions[None]);mask=decoder.causal_mask(positions,60,x.dtype)
            gate=torch.linspace(-3.,0.,960).reshape(1,1,960)
            expected,_=repeated_attention_block(layer,x,gate,53,torch.ones(1,60,dtype=torch.bool),mask,mask[:,:,53:],positions[None],rope)
            cache=decoder.AttentionCache(53)
            slot=registry.ATTENTION_SCHEDULE.index((9,'primary'))
            with adapters.attention_bank(layer.self_attn,'primary'):
                a1,_=layer.self_attn(layer.input_layernorm(x),attention_mask=mask,position_ids=positions[None],
                    past_key_value=decoder.CacheSlot(cache,slot,9,'primary',True),use_cache=True,
                    cache_position=positions,position_embeddings=rope)
            z=x+a1
            with adapters.attention_bank(layer.self_attn,'attn_t2'):
                a2,_=layer.self_attn(layer.input_layernorm(z[:,53:]),attention_mask=mask[:,:,53:],position_ids=positions[None,53:],
                    past_key_value=decoder.CacheSlot(cache,slot+1,9,'attn_t2',True),use_cache=True,
                    cache_position=positions[53:],position_embeddings=tuple(v[:,53:] for v in rope))
            z=torch.cat((z[:,:53],z[:,53:]+gate.sigmoid()*a2),1)
            actual=z+layer.mlp(layer.post_attention_layernorm(z))
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)




class PipelineTests(unittest.TestCase):
    def fixture(self,folder,task):
        if task=='adqa':
            adqa_tests.fixture(folder)
            return arguments.parse(['--benchmark',task,'--dataset-dir',str(folder),'--output-dir',str(folder.parent/'out')])
        a,records=old_tests.FullEvaluation().fixtures(folder,task)
        values=['--benchmark',task,'--dataset-dir',str(folder),'--metadata-json',str(a.metadata_json),
            '--audio-root',str(a.audio_root),'--evaluation-script',str(a.evaluation_script),'--output-dir',str(folder.parent/'out')]
        if task=='mmau':values+=['--parquet',str(a.parquet)]
        return arguments.parse(values)

    @contextlib.contextmanager
    def admission(self,task,generator):
        stack=contextlib.ExitStack()
        if task!='adqa':
            mmau,mmar=common_dataset_helpers()
            stack.enter_context(patch.object(mmau if task=='mmau' else mmar,
                'audit_mmau_v051525' if task=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
            stack.enter_context(patch.object(data.comparison,'check',return_value={'status':'PASS','fixture':True}))
        stack.enter_context(patch.object(benchmark.environment,'check',return_value=old_tests.ENV))
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**old_tests.MODEL,'s2_restore':{'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'status':'PASS','native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack:yield

    def test_all5000_actual_reader_scorer_raw_denominator_completed_resume(self):
        with temporary() as temp:
            for task in registry.ROWS:
                a=self.fixture(Path(temp)/task/'data',task); calls=[]
                def generate(_m,_paths,prompt,**kw):
                    calls.append(prompt)
                    out=adqa_tests.raw_generation(prompt) if task=='adqa' else old_tests.generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admission(task,generate):report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report)
                self.assertEqual(report['rows_completed'],registry.ROWS[task]);self.assertEqual(len(calls),registry.ROWS[task]+1)
                if task=='adqa':
                    self.assertEqual(report['scoring']['accuracy_percent'],60.)
                    self.assertEqual(report['scoring']['total'],3000);self.assertEqual(report['scoring']['policy'],adqa_score.POLICY)
                else:
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admission(task,lambda *x,**kw:self.fail('regenerated completed rows')):
                    resumed=benchmark.run(a)
                self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],registry.ROWS[task])
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                if task!='adqa':
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    records=json.loads(a.metadata_json.read_text())
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])

    def test_interrupted13_partial_backup_resume_all_datasets(self):
        with temporary() as temp:
            for task in registry.ROWS:
                a=self.fixture(Path(temp)/task/'data',task); count=0
                def generate(_m,_p,prompt,**kw):
                    nonlocal count
                    if kw.get('observers',True):
                        count+=1
                        if count==14:raise RuntimeError('interrupted')
                    out=generation('red')
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admission(task,generate):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first);self.assertEqual(first['scoring']['status'],'NOT_RUN')
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(*x,**kw):calls.append(1);return generation('red')
                with self.admission(task,finish):result=benchmark.run(a)
                self.assertEqual(result['status'],'PASS',result);self.assertEqual(len(calls),registry.ROWS[task]-13)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)

    def test_submission_bindings_block_changed_data_tokens_checkpoint_and_source(self):
        with temporary() as temp:
            a=self.fixture(Path(temp)/'data','adqa')
            for key in arguments.BINDINGS:
                b=copy.copy(a);setattr(b,'expected_'+key+'_sha256','wrong')
                with self.admission('adqa',lambda *x,**kw:self.fail('generated mismatched identity')):
                    result=benchmark.run(b)
                self.assertEqual(result['status'],'FAILED')
                self.assertIn('changed since CPU',result['error'])

    def test_actual_successful_reference_and_mismatches_not_bypassed(self):
        from samsone356m_eval.arguments import protocol
        with temporary() as temp:
            a=self.fixture(Path(temp)/'data','mmar')
            a.reference_root=Path(temp)/'reference';a.reference_dir=a.reference_root/'mmar';a.reference_dir.mkdir(parents=True)
            mmau,mmar=common_dataset_helpers()
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}):
                records,_,catalog=data.official_data.prepare(a)
            key=data.official_score.prediction_key(a.evaluation_script)
            c=dict(benchmark='mmar',protocol=protocol(),metadata_sha256=common.file_sha(a.metadata_json),
                scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
            for name,value in [('run_config.json',c),('input_catalog.json',catalog),('evaluation_report.json',
                {'status':'PASS','rows_completed':1000,'official_evaluation':{'status':'PASS','reported_rows':1000}})]:
                common.write_json(a.reference_dir/name,value)
            self.assertEqual(data.comparison.check(a,catalog,key)['status'],'PASS')
            bad=copy.deepcopy(catalog);bad[0]['prompt']+=' changed'
            with self.assertRaises(ValueError):data.comparison.check(a,bad,key)
            (a.reference_dir/'evaluation_report.json').unlink()
            with self.assertRaises(FileNotFoundError):data.comparison.check(a,catalog,key)


def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()


class MountAliasTests(unittest.TestCase):
    def roots(self, temp, task):
        fixture=PipelineTests()
        left=fixture.fixture(Path(temp)/'login'/'data',task)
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
        with temporary() as temp:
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
        with temporary() as temp:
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
                a.expected_checkpoint_sha256=old_tests.MODEL['checkpoint_sha256']
                a.expected_source_sha256=arguments.source_identity()
            calls=[]
            def generate(_m,_paths,prompt,**kw):
                calls.append(_paths[0]);result=old_tests.generation(prompt)
                if kw.get('verify_cache'):result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with PipelineTests().admission('mmar',generate):result=benchmark.run(right)
            self.assertEqual(result['status'],'PASS',result)
            self.assertEqual(len(calls),1001);self.assertTrue(all(Path(p).is_relative_to(right.audio_root) for p in calls))
            raw=(right.output_dir/'raw_generations.jsonl').read_bytes()
            with PipelineTests().admission('mmar',lambda *x,**kw:self.fail('regenerated on alternate mount')):
                resumed=benchmark.run(left)
            self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
            self.assertEqual(raw,(left.output_dir/'raw_generations.jsonl').read_bytes())

    def test_changed_audio_or_metadata_still_fails_original_reference(self):
        with temporary() as temp:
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
        a.benchmark='adqa'
        adqa={**record,'audio_path':'eval_audios/eval_0371.wav'}
        self.assertEqual(data.portable_record(a,adqa),adqa)

    def test_binding_failure_reports_expected_and_actual_without_ignoring_changes(self):
        a=types.SimpleNamespace(expected_catalog_sha256='before')
        with self.assertRaisesRegex(ValueError,'expected=before, actual=after'):
            benchmark.binding_check(a,'catalog','after')


class EntryTests(unittest.TestCase):
    def test_exact_checkpoint_three_jobs_resources_and_protocols_match(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([j.benchmark for j in jobs],list(registry.ROWS))
        for job in jobs:
            self.assertEqual(job.checkpoint,registry.checkpoint().absolute())
            cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.checkpoint,job.checkpoint)
            from samsone356m_eval.arguments import protocol as original
            from samsone356m_adqa_eval.arguments import protocol as adqa
            self.assertEqual(arguments.protocol(job.benchmark),adqa() if job.benchmark=='adqa' else original())
        self.assertEqual(len({j.output_dir for j in jobs}),3)
        self.assertEqual(registry.STEP,8526);self.assertEqual(registry.RUN,'formal_20261208_194635847672569')
        for argv in (['all','--output-dir','/bad'],['all','--dataset-dir','/bad'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_one_cpu_load_independent_admission_vc_failures_and_preflight_only(self):
        for scenario in ('pass','cpu_only','model_fail','mmar_fail','vc_fail'):
            with temporary() as temp:
                calls=[];admitted=[]
                def prepare(job):
                    admitted.append(job.benchmark)
                    if scenario=='mmar_fail' and job.benchmark=='mmar':raise ValueError('bad MMAR')
                    return [],dict(catalog_sha256='catalog',assets_sha256='assets'),[{}]
                def vc(cmd,**kw):
                    calls.append(cmd);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=ValueError('bad model') if scenario=='model_fail' else None,
                    return_value=(object(),{'model':{'checkpoint_sha256':'checkpoint'}})) as load,\
                    patch.object(data,'prepare',side_effect=prepare),\
                    patch.object(runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}),\
                    patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submission.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(load.call_count,1)
                self.assertEqual(admitted,[] if scenario=='model_fail' else list(registry.ROWS))
                self.assertEqual(len(calls),0 if scenario in ('model_fail','cpu_only') else 2 if scenario=='mmar_fail' else 3)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                for cmd in calls:
                    back=arguments.parse(shlex.split(cmd[-1])[3:])
                    self.assertEqual(back.expected_checkpoint_sha256,'checkpoint');self.assertEqual(back.expected_native_prompt_sha256,'tokens')

    def test_fresh_preview_no_ml_assets_and_real_bash_chain(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','soundfile','torchaudio'):raise RuntimeError('preview imported ML/audio')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone356m_layer_attn2_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)
        with temporary() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone356m_layer_attn2_eval_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),3)

    def test_old_sources_and_entire_rm_suffix_preserved(self):
        parent=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for name,sha in parent.items():self.assertEqual(common.file_sha(ROOT/name),sha,name)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])


if __name__=='__main__':
    unittest.main()
