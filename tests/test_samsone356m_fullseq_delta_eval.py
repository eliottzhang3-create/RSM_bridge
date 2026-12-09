"""Schema9 complete-sequence restore/cache numerics and full5000 reader/scorer/resume controls."""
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
from samsone356m_fullseq_delta_eval import arguments, benchmark, data, decoder, preflight, registry, runtime, submit
from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0 import adapters, checkpoint, contract, model as training
from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.recurrent import RecurrentDecoder
from samsone356m_adqa_eval import scoring as adqa_score
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone356m_suffix_kv_eval as suffix_tests
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone_eval as old_tests

ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = ROOT/'.fullseq_eval_test_runtime'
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
            if name.endswith('.lora_b'):
                p.normal_(0,.025)
            if name.startswith('audio_lm.projector.'):
                p.add_(torch.randn_like(p)*.002)
        a=wrapped.audio_lm.text_model.model.model.adapters
        a.reentry.weight.add_(torch.randn_like(a.reentry.weight)*.01)
        a.norm.weight.uniform_(.8,1.2)
        a.beta_logits.normal_(.1,.4)
        a.step_embeddings.normal_(0,.015)
    return wrapped


def payload(wrapped):
    c = dict(recipe=copy.deepcopy(contract.RECIPE), geometry=contract.geometry(272824),
        code='historical_not_a_gate', dataset_seal='not_read', initialization={'sha256':'original'})
    from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.preflight import build_optimizer
    opt = build_optimizer(wrapped,c['geometry'])
    return checkpoint.payload(wrapped,opt,c,8526,[],training.frozen_digest(wrapped))


def generation(text='red'):
    return dict(generated_text=text, generated_token_ids=[3,0], prompt_token_ids=[7,8],
        prefix={'fixture':True}, stop_reason='eos_token')


def literal_reference(decoder, inputs, attention, p=None):
    """Independent effective matrices/RMSNorm/RoPE/softmax, full-sequence T3."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    position = (attention.long().cumsum(-1)-1).clamp_min(0)
    width, batch = inputs.shape[1], inputs.shape[0]
    cos, sin = decoder.rotary_emb(inputs, position)
    visible = torch.tensor([[[bool(attention[b,key]) and key <= query
        if bool(attention[b,query]) else key == query
        for key in range(width)] for query in range(width)] for b in range(batch)], device=inputs.device)

    def norm(module, x):
        return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+module.variance_epsilon)*module.weight

    def project(module, x, bank):
        a = module.banks[bank]
        return F.linear(x, module.base.weight, module.base.bias)+F.linear(F.linear(x,a.lora_a),a.lora_b)*a.scale

    def block(i, x, bank):
        layer, length = decoder.layers[i], x.shape[1]
        z = norm(layer.input_layernorm, x)
        att, d = layer.self_attn, layer.self_attn.head_dim
        q = project(att.q_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        k = project(att.k_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        v = project(att.v_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        q, k = apply_rotary_pos_emb(q,k,cos,sin)
        k = k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        v = v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        probability = ((q @ k.transpose(-1,-2))*d**-.5).masked_fill(~visible[:,None],float('-inf')).softmax(-1)
        h = x+project(att.o_proj,(probability @ v).transpose(1,2).reshape_as(x),bank)
        z, mlp = norm(layer.post_attention_layernorm,h), layer.mlp
        h = h+project(mlp.down_proj,F.silu(project(mlp.gate_proj,z,bank))*project(mlp.up_proj,z,bank),bank)
        return h*attention[:,:,None]

    h = inputs*attention[:,:,None]
    for i in range(17): h = block(i,h,'primary')
    u = h
    for i in range(17,28): h = block(i,h,'primary')
    a = decoder.adapters
    for t in (2,3):
        projected = F.linear(h-u,a.reentry.weight)
        normalized = projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+1e-5)*a.norm.weight
        u = (u+torch.sigmoid(a.beta_logits[t-2])*normalized+a.step_embeddings[t-2])*attention[:,:,None]
        h = u
        for i in range(17,28): h = block(i,h,f'loop_t{t}')
    for i in range(28,32): h = block(i,h,'primary')
    return norm(decoder.norm,h)*attention[:,:,None]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schema9_complete_restore_preserves_all_banks_reentry_and_projector(self):
        obj=native(); wrapped=learned(obj); saved=payload(wrapped)
        with temporary() as temp:
            path=Path(temp)/'schema9.ckpt'; torch.save(saved,path)
            args=arguments.parse(['--benchmark','mmau','--checkpoint',str(path)])
            with patch.object(runtime.native,'construct',side_effect=lambda *x,**k:(native(),dict(old_tests.MODEL,checkpoint_sha256='original'))):
                out,audit=runtime.construct(args)
        self.assertEqual(audit['s2_restore']['schema_version'],9)
        self.assertEqual(audit['s2_restore']['cursor'],[2,0])
        self.assertFalse(audit['s2_restore']['optimizer_restored']); self.assertFalse(audit['s2_restore']['rng_restored'])
        self.assertEqual(audit['execution']['cache_slots'],54); self.assertFalse(audit['execution']['frozen_prefix_kv'])
        self.assertEqual(audit['execution']['loop_banks'],154); self.assertFalse(audit['execution']['lora_merge'])
        self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in out.model.state_dict().items()))
        self.assertIs(out.model.text_model.embedding_layer.weight,out.model.text_model.model.lm_head.weight)
        self.assertTrue(all(not m.training for m in out.model.modules()))
        self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in out.model.parameters()))
        self.assertEqual(sum(isinstance(m,adapters.MultiLoRALinear) for m in out.model.modules()),224)

    def test_wrong_schema_recipe_banks_reentry_gates_frozen_and_inventory_rejected(self):
        saved=payload(learned(native()))
        for field,value in (('schema_version',6),('schema_version',8),('route','other'),('total_step',4263),('cursor',[1,0]),('precision','bfloat16')):
            with self.assertRaises(ValueError): runtime.checkpoint_contract({**saved,field:value},registry.KEY)
        for mode in ('rank','exit','recipe','geometry','checksum'):
            bad=copy.deepcopy(saved)
            if mode=='rank': bad['adapter_config']['loop_rank']=16
            elif mode=='exit': bad['adapter_config']['exit_mode']='third_suffix_direct'
            elif mode=='recipe': bad['contract']['recipe']['recurrence']['prefix_kv']=True
            elif mode=='geometry': bad['contract']['geometry']['rows']=1
            else: bad['contract_sha256']='wrong'
            with self.assertRaises(ValueError,msg=mode): runtime.checkpoint_contract(bad,registry.KEY)
        for mode in ('missing','extra','bank','nan','dtype','frozen','alias','gate_shape'):
            obj=native(); learned(obj); bad=copy.deepcopy(saved); state=bad['state_dict']
            key=next(n for n in state if '.loop_t2.' in n and n.endswith('.lora_b'))
            if mode=='missing': state.pop(key)
            elif mode=='extra': state['audio_lm.extra.weight']=torch.zeros(1)
            elif mode=='bank': state[key.replace('.loop_t2.','.attn_t2.')]=state.pop(key)
            elif mode=='nan': state[key][0,0]=float('nan')
            elif mode=='dtype': state[key]=state[key].bfloat16()
            elif mode=='frozen': state['audio_lm.sep_token'][0]+=1
            elif mode=='gate_shape':
                gate=next(n for n in state if n.endswith('beta_logits')); state[gate]=state[gate][:1]
            else: state['audio_lm.text_model.model.lm_head.weight']=state['audio_lm.text_model.model.lm_head.weight'].clone()+1
            with self.assertRaises(ValueError,msg=mode): runtime.restore_state(obj.model,bad,registry.KEY)

    def test_learned_full_cache_six_steps_and_chunks_vs_actual_training_eager_sdpa(self):
        for backend in ('eager','sdpa'):
            obj=native(backend); learned(obj); lm=obj.model.text_model.model
            ref=copy.copy(lm.model); ref.config=copy.deepcopy(lm.config)
            before={n:id(p) for n,p in lm.named_parameters()}; state={n:v.clone() for n,v in lm.state_dict().items()}
            decoder.enable(lm); lm.eval().requires_grad_(False)
            self.assertEqual(before,{n:id(p) for n,p in lm.named_parameters()})
            self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
            with torch.inference_mode():
                for length in (4,17,80):
                    whole=torch.randn(1,length,16); mask=torch.ones(1,length,dtype=torch.long); past=None
                    for step in range(6):
                        out=lm(inputs_embeds=whole if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                        expected=lm.lm_head(ref(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state)
                        torch.testing.assert_close(out.logits,expected if step==0 else expected[:,-1:],rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected[:,-1].argmax(-1)))
                        past=out.past_key_values; past.audit(whole.shape[1])
                        self.assertEqual(lm.model.last_query_lengths,(length if step==0 else 1,)*54)
                        embed=lm.get_input_embeddings()(expected[:,-1].argmax(-1)[:,None])
                        whole=torch.cat((whole,embed),1); mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
                    chunk=torch.randn(1,3,16); whole=torch.cat((whole[:,:-1],chunk),1); mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                    got=lm.model(inputs_embeds=chunk,attention_mask=mask,past_key_values=past,use_cache=True)
                    expected=ref(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state[:,-3:]
                    torch.testing.assert_close(got.last_hidden_state,expected,rtol=1e-4,atol=1e-4)
                self.assertEqual(runtime.cache_reference(obj,whole,mask)['status'],'PASS')

    def test_independent_literal_formula_and_each_bank_two_gates_affect_logits(self):
        obj=native('sdpa'); learned(obj); lm=obj.model.text_model.model; decoder.enable(lm); lm.eval()
        x=torch.randn(1,19,16); mask=torch.ones(1,19,dtype=torch.long)
        with torch.inference_mode():
            actual=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
            expected=literal_reference(lm.model,x,mask)
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            for bank in ('primary','loop_t2','loop_t3'):
                saved=[]
                for m in lm.modules():
                    if isinstance(m,adapters.MultiLoRALinear) and bank in m.banks:
                        saved.append((m.banks[bank].lora_b,m.banks[bank].lora_b.clone())); m.banks[bank].lora_b.zero_()
                changed=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
                self.assertGreater(float((actual-changed).abs().max()),1e-6)
                for p,v in saved: p.copy_(v)
            for t in (0,1):
                gate=lm.model.adapters.beta_logits[t]; old=gate.clone(); gate.fill_(-100)
                changed=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
                self.assertGreater(float((actual-changed).abs().max()),1e-6); gate.copy_(old)

    def test_all_passes_recompute_audio_question_kv_and_store_independent_full_histories(self):
        obj=native(); learned(obj); lm=obj.model.text_model.model; decoder.enable(lm); lm.eval()
        x=torch.randn(1,71,16); mask=torch.ones(1,71,dtype=torch.long); calls=[]; handles=[]
        for i,layer in enumerate(lm.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(lambda m,v,kw,i=i:calls.append((i,m.q_proj.active_bank,kw['position_ids'].clone(),kw['hidden_states'].shape[1])),with_kwargs=True))
        try:
            with torch.inference_mode(): out=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True)
        finally:
            for h in handles:h.remove()
        self.assertEqual([(i,b) for i,b,_,_ in calls],list(registry.BANK_SCHEDULE))
        self.assertTrue(all(q==71 and torch.equal(p,torch.arange(71)[None]) for _,_,p,q in calls))
        cache=out.past_key_values; cache.audit(71)
        for j in range(11):
            primary=cache.layers[17+j].keys; second=cache.layers[28+j].keys; third=cache.layers[39+j].keys
            self.assertEqual(second.shape[-2],71); self.assertEqual(third.shape[-2],71)
            self.assertGreater(float((primary[:,:,:52]-second[:,:,:52]).abs().max()),1e-5)
            self.assertGreater(float((second[:,:,:52]-third[:,:,:52]).abs().max()),1e-5)
        old=cache.layers[0].keys.clone()
        with torch.inference_mode(): cache.layers[28].keys.add_(1)
        self.assertTrue(torch.equal(old,cache.layers[0].keys))
        self.assertFalse(hasattr(cache,'prefixes')); self.assertFalse(hasattr(lm.model,'_eval_cache'))

    def test_invalid_cache_positions_masks_aliases_and_exception_bank_cleanup(self):
        obj=native(); learned(obj); lm=obj.model.text_model.model; decoder.enable(lm); lm.eval()
        x=torch.randn(1,5,16); mask=torch.ones(1,5,dtype=torch.long)
        for extra in (dict(use_cache=False),dict(past_key_values=object()),dict(prefix_length=2),dict(position_ids=torch.arange(5)[None]+1),dict(cache_position=torch.arange(5)+1),dict(attention_mask=torch.tensor([[1,1,1,1,0]]))):
            with self.assertRaises(ValueError): lm.model(inputs_embeds=x,**({'attention_mask':mask,'use_cache':True}|extra))
        with torch.inference_mode(): cache=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True).past_key_values
        cache.layers[28]=cache.layers[17]
        with self.assertRaises(ValueError): cache.audit(5)
        attention=lm.model.layers[17].self_attn; original=attention.forward
        def fail_on_second(*a,**kw):
            if attention.q_proj.active_bank=='loop_t2': raise RuntimeError('expected')
            return original(*a,**kw)
        with patch.object(attention,'forward',side_effect=fail_on_second):
            with self.assertRaises(RuntimeError): lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True)
        self.assertTrue(all(m.active_bank=='primary' for m in lm.modules() if isinstance(m,adapters.MultiLoRALinear)))

    def test_public_hf_eos_max100_observer_parity_audio_once_and_hook_cleanup(self):
        for eos in (True,False):
            obj=native(); learned(obj); lm=obj.model.text_model.model; decoder.enable(lm); obj.model.eval().requires_grad_(False)
            with torch.no_grad():
                for p in lm.parameters(): p.zero_()
                if not eos:
                    lm.model.norm.weight.fill_(1); lm.get_input_embeddings().weight.fill_(.01); lm.get_input_embeddings().weight[3].fill_(1)
            with temporary() as temp:
                import soundfile as sf
                path=Path(temp)/'audio.wav'; sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                got=runtime.generate(obj,[path],'WHAT? a) red b) blue',question='WHAT?',verify_cache=True)
                raw=runtime.generate(obj,[path],'WHAT? a) red b) blue',question='WHAT?',observers=False)
                self.assertEqual(got['generated_token_ids'],[0] if eos else [3]*100)
                self.assertEqual(got['cache_reference']['status'],'PASS'); self.assertEqual(got['audio_encoder_calls'],1)
                self.assertEqual(got['cache_slots'],54)
                for k in benchmark.PARITY_KEYS: self.assertEqual(got[k],raw[k])
                self.assertEqual(got['prompt_normalized'],'what? a) red b) blue answer: ')
                with patch.object(lm,'forward',side_effect=RuntimeError('explicit failure')):
                    with self.assertRaises(RuntimeError): runtime.generate(obj,[path],'WHAT? a) red b) blue')
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertNotIn('generate',lm.__dict__)

    def test_production_meta_inventory_and_actual960_gqa_three_banks_delta_projector(self):
        from transformers import AutoConfig,LlamaForCausalLM
        config=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True); config.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(config); lm.requires_grad_(False)
            from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.recurrent import install
            install(lm)
        self.assertEqual(sum(p.numel() for n,p in lm.named_parameters() if '.banks.primary.' in n),8683520)
        self.assertEqual(sum(p.numel() for n,p in lm.named_parameters() if '.banks.loop_t' in n),2984960)
        self.assertEqual(sum(p.numel() for p in lm.model.adapters.parameters()),926400)
        decoder.enable(lm); self.assertIs(lm.get_input_embeddings().weight,lm.lm_head.weight)
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        layer=LlamaDecoderLayer(config,17).float().eval().requires_grad_(False)
        for parent,name in adapters.LORA_TARGETS:
            owner=getattr(layer,parent); setattr(owner,name,adapters.MultiLoRALinear(getattr(owner,name),adapters.AdapterConfig(),True))
        a=adapters.FullSequenceAdapters(960,adapters.AdapterConfig()).eval()
        from samsone.models.projectors import NonLinearProjector
        projector=NonLinearProjector(384,960,dropout_p=.5).eval()
        with torch.inference_mode():
            x,_=projector(torch.randn(1,4,384),torch.ones(1,4)); rope=LlamaRotaryEmbedding(config)
            position=torch.arange(4); r=rope(x,position[None]); previous=x
            for t,bank in enumerate(('primary','loop_t2','loop_t3'),1):
                if t>1: x=a.enter(previous,x,t); previous=x
                slot=decoder.CacheSlot(decoder.FullSequenceCache(),0,17)
                with adapters.lora_context(layer,bank):
                    x=layer(x,attention_mask=decoder.causal_mask(position,4,x.dtype),position_ids=position[None],past_key_value=slot,use_cache=True,cache_position=position,position_embeddings=r)
                self.assertEqual(slot.calls,1); self.assertEqual(x.shape,(1,4,960)); self.assertTrue(torch.isfinite(x).all())

    def test_native_text_without_semantic_boundary_context_above500_and_causality(self):
        obj=native(); learned(obj); lm=obj.model.text_model.model; ref=copy.copy(lm.model); ref.config=copy.deepcopy(lm.config)
        decoder.enable(lm); obj.model.eval().requires_grad_(False)
        args=arguments.parse(['--benchmark','adqa']); rows=[dict(id='x',row_index=0,prompt='ordinary prompt without a question split',question='does not occur')]
        audit=runtime.audit_inputs(obj,args,rows)
        self.assertFalse(audit['question_options_split']); self.assertEqual(audit['cached_context_limit'],8192)
        with torch.inference_mode():
            # Inference uses the model context, not the training500 cap.
            out=lm.model(inputs_embeds=torch.randn(1,501,16),attention_mask=torch.ones(1,501),use_cache=True)
            out.past_key_values.audit(501)
            x=torch.randn(1,20,16); changed=x.clone(); changed[:,14:]+=9; mask=torch.ones(1,20)
            original=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
            future=lm.model(inputs_embeds=changed,attention_mask=mask,use_cache=True).last_hidden_state
            torch.testing.assert_close(original[:,:14],future[:,:14],rtol=0,atol=0)
            torch.testing.assert_close(original,ref(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state,rtol=1e-4,atol=1e-4)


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
        self.assertEqual(registry.STEP,8526);self.assertEqual(registry.RUN,'formal_20261208_201900316703989')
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
runpy.run_module('samsone356m_fullseq_delta_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),3)
        with temporary() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone356m_fullseq_delta_eval_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),3)

    def test_old_sources_and_entire_rm_suffix_preserved(self):
        parent=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for name,sha in parent.items():self.assertEqual(common.file_sha(ROOT/name),sha,name)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])


if __name__=='__main__':
    unittest.main()


