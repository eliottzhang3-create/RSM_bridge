"""Real three-route Llama recurrence and common evaluation inputs on CPU."""
import copy
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from torch import nn
from transformers import AutoTokenizer,LlamaConfig
from mizar_s3_residual_gate_eval import registry,sources,runtime,benchmark,eval_audio
from mizar_s3_residual_gate_eval.eval_text import TextEncoder


class Audio(nn.Module):
    def __init__(self):super().__init__();self.map=nn.Linear(1,16);self.calls=0
    def forward(self,wave):
        self.calls+=1
        return {'embedding':self.map(wave[:,:126,None])}


def native(target,attention='sdpa'):
    modules=sources.import_training(target)
    config=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=30,num_attention_heads=4,
        num_key_value_heads=2,vocab_size=64,tie_word_embeddings=True,pad_token_id=17,eos_token_id=0,
        attention_dropout=0.,rope_theta=100000.,use_cache=False)
    config._attn_implementation=attention
    model=modules['model'].MizarCoreTrain(config,audio_encoder=Audio()).float();model.enable_training()
    with torch.no_grad():
        core=model.caption_decoder.lm.model
        for i,gate in enumerate(core.repeat_gates):
            gate.linear.weight.copy_(torch.linspace(-.13,.19,16)[None]*(i+1));gate.linear.bias.fill_(-.8+i*.4)
        core.loop_bias.copy_(torch.arange(32).reshape(2,16)*.002-.02)
    modules['model'].validate_trainability(model,production=False)
    return model,modules


def state_fixture(model,modules):
    c=modules['contract']
    state={n:t.clone()+(.019 if c.parameter_role(n)!='frozen' else 0.) for n,t in model.state_dict().items()}
    digest=modules['training_helpers'].tensor_digest([(n,t) for n,t in model.state_dict().items() if c.parameter_role(n)=='frozen'])
    return dict(state_dict=state,frozen_sha256=digest)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_independent_trained_residual_formula_all_routes_eager_sdpa_and_no_carry(self):
        for target in registry.ROUTES:
            for attention in ('eager','sdpa'):
                model,modules=native(target,attention);model.eval().requires_grad_(False)
                lm=model.caption_decoder.lm;core=lm.model;c=modules['contract'];x=torch.randn(1,383,16)
                audit=runtime.install_forward_audit(lm,target)
                with torch.inference_mode():
                    actual=lm(inputs_embeds=x,use_cache=False).logits
                    lm(inputs_embeds=x+.17,use_cache=False)
                    again=lm(inputs_embeds=x,use_cache=False).logits
                    torch.testing.assert_close(actual,again,rtol=0,atol=0)
                self.assertEqual(audit['checked_forwards'],3)
                self.assertEqual(audit['last_layers'],list(c.SCHEDULE));self.assertEqual(audit['last_final_norm_calls'],1)
                self.assertEqual(audit['last_gated_updates'],[1,2]);self.assertEqual(audit['last_loop_entries'],[0,1,2])
                # Execute a structurally independent prefix / F / gated-F / suffix reference.
                with torch.inference_mode():
                    position=torch.arange(383)[None,:]
                    mask=modules['model']._causal_mask(attention_mask=None,batch_size=1,query_length=383,past_length=0,dtype=x.dtype,device=x.device)
                    rotary=core.rotary_emb(x,position_ids=position)
                    def blocks(h,indices):
                        for i in indices:
                            h=modules['model']._call_decoder_layer(core.layers[i],h,attention_mask=mask,position_ids=position,
                                cache=None,use_cache=False,cache_position=position[0],position_embeddings=rotary,output_attentions=False)[0]
                        return h
                    start=c.CORE_LAYERS[0];end=c.CORE_LAYERS[-1]+1
                    h=blocks(x,range(start));h=blocks(h,range(start,end))
                    for r in range(2):
                        # Bias is applied to the entire sequence BEFORE gate, F, and residual.
                        biased=h+core.loop_bias[r]
                        norm=biased.float()*torch.rsqrt(biased.float().square().mean(-1,keepdim=True)+core.config.rms_norm_eps)
                        gate=torch.sigmoid(torch.nn.functional.linear(norm,core.repeat_gates[r].linear.weight,core.repeat_gates[r].linear.bias))
                        h=biased+gate*(blocks(biased,range(start,end))-biased)
                    expected=lm.lm_head(core.norm(blocks(h,range(end,30))))
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                self.assertEqual(audit['last_layers'].count(registry.ROUTES[target]['successor']-1),1)

    def test_479_training_383_384_first_second_answer_and_future_causality_all_models(self):
        for target in registry.ROUTES:
            model,_=native(target);model.eval().requires_grad_(False);lm=model.caption_decoder.lm
            inputs=dict(audio1=torch.randn(1,320000),audio2=torch.randn(1,320000),
                input={'input_ids':torch.full((1,256),17,dtype=torch.long)},answer={'input_ids':torch.randint(0,64,(1,96))})
            with torch.inference_mode():
                full=model(inputs).logits;prefix,_=model.generate_prefix_inference(inputs)
                self.assertEqual(full.shape,(1,479,64))
                first=lm(inputs_embeds=prefix,use_cache=False).logits[:,-1]
                second=lm(inputs_embeds=torch.cat((prefix,lm.get_input_embeddings()(inputs['answer']['input_ids'][:,:1])),1),use_cache=False).logits[:,-1]
                for expected,actual in ((full[:,382],first),(full[:,383],second)):
                    torch.testing.assert_close(expected,actual,rtol=1e-4,atol=1e-4)
                    self.assertTrue(torch.equal(expected.argmax(-1),actual.argmax(-1)))
                inputs['answer']['input_ids']=(inputs['answer']['input_ids']+1)%64
                torch.testing.assert_close(full[:,:383],model(inputs).logits[:,:383],rtol=0,atol=0)

    def test_strict_trained_layers_two_gates_bias_preserved_bad_state_and_frozen_refused(self):
        for target in registry.ROUTES:
            model,modules=native(target);c=modules['contract'];saved=state_fixture(model,modules)
            runtime.validate_model_state(model,saved,c);model.load_state_dict(saved['state_dict'],strict=True)
            self.assertTrue(all(torch.equal(t,model.state_dict()[n]) for n,t in saved['state_dict'].items()))
            for kind in ('missing','extra','shape','dtype','nan','frozen','digest','tied'):
                bad=copy.deepcopy(saved);name='audio_encoder.map.weight'
                if kind=='missing':bad['state_dict'].pop('caption_decoder.lm.model.repeat_gates.1.linear.bias')
                elif kind=='extra':bad['state_dict']['audio_gate.weight']=torch.zeros(1)
                elif kind=='shape':bad['state_dict']['caption_decoder.lm.model.loop_bias']=torch.zeros(3,16)
                elif kind=='dtype':bad['state_dict'][name]=bad['state_dict'][name].double()
                elif kind=='nan':bad['state_dict'][name].view(-1)[0]=float('nan')
                elif kind=='frozen':bad['state_dict'][name].add_(1)
                elif kind=='digest':bad['frozen_sha256']='bad'
                else:bad['state_dict']['caption_decoder.lm.lm_head.weight'].add_(1)
                with self.assertRaises(ValueError):runtime.validate_model_state(model,bad,c)

    def test_actual_loader_zero_initialized_adapters_overwritten_all_three_no_reset(self):
        import transformers
        for target in registry.ROUTES:
            model,modules=native(target);c=modules['contract'];saved=state_fixture(model,modules)
            with torch.no_grad():
                core=model.caption_decoder.lm.model
                core.loop_bias.zero_()
                for gate in core.repeat_gates:gate.linear.weight.zero_();gate.linear.bias.fill_(-4.595)
            args=types.SimpleNamespace(eval_variant=target,sources_cache=registry.SOURCE_CACHE,source_revision=None,
                model_dir=Path('/fixture').resolve(),route_root=sources.route_root(target))
            saved.update(contract=dict(model_dir=str(args.model_dir),official_bundle={'fixture':True},geometry={'fixture':True},code_sha256='fixture'),
                total_step=4264,route_variant=c.ROUTE,contract_sha256='fixture')
            proxy=types.ModuleType('torch');proxy.__dict__.update(torch.__dict__);proxy.device=lambda *a,**kw:torch.device('cpu')
            proxy.manual_seed=lambda seed:torch.random.default_generator.manual_seed(seed)
            proxy.cuda=types.SimpleNamespace(is_available=lambda:True,manual_seed_all=lambda *a:None,set_device=lambda *a:None,get_device_name=lambda *a:'CPU CUDA fixture')
            validate=modules['model'].validate_trainability
            with patch.dict(sys.modules,{'torch':proxy}),patch.object(runtime,'read_checkpoint',return_value=saved), \
                 patch.object(sources,'import_training',return_value=modules),patch.object(modules['assets'],'audit_bundle',return_value={'fixture':True}), \
                 patch.object(modules['model'],'load_official',return_value=model), \
                 patch.object(modules['model'],'validate_trainability',side_effect=lambda m:validate(m,production=False)), \
                 patch.object(c,'validate_tokenizer_contract',return_value={'fixture':True}), \
                 patch.object(transformers.AutoTokenizer,'from_pretrained',return_value=types.SimpleNamespace(pad_token_id=17,add_special_tokens=lambda *a:0)):
                loaded=runtime.load_runtime(args)
            self.assertTrue(all(torch.equal(t,model.state_dict()[n]) for n,t in saved['state_dict'].items()))
            self.assertTrue(all(not m.training for m in model.modules()));self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            self.assertIs(loaded[4],eval_audio);self.assertIs(loaded[6]['data.fixed20'],eval_audio);self.assertIsInstance(loaded[3],TextEncoder)

    def test_actual_official_tokenizer_common_eos_pad_and_truncation_not_training_policy(self):
        tok=AutoTokenizer.from_pretrained('C:/Xlance/assets/Mizar/Mizar159M/assets/smollm2-135m',local_files_only=True)
        tok.add_special_tokens({'pad_token':'!'});tok.padding_side=tok.truncation_side='right'
        for target in registry.ROUTES:
            modules=sources.import_training(target);modules['contract'].validate_tokenizer_contract(tok,17,49152)
            train=modules['data.audiotext_dataset'].AudioTextDataset.__new__(modules['data.audiotext_dataset'].AudioTextDataset);train.tokenizer=tok
            text=TextEncoder(tok)
            for prompt in ('what is heard? a) car b) train c) bird d) rain','sound '*700):
                actual=text.tokenize(prompt,256)
                expected=tok.encode_plus(text=prompt+' <|endoftext|>',add_special_tokens=True,max_length=256,padding='max_length',truncation=True,return_tensors='pt')
                for key in actual:torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
            self.assertFalse(torch.equal(text.tokenize('what is heard?',256)['input_ids'],train.tokenize('what is heard?',256)['input_ids']))

    def test_long_stereo_center20_common_inputs_all_six_generate_once(self):
        import numpy as np
        import soundfile as sf
        import torchaudio
        ids=torch.full((1,256),17,dtype=torch.long);ids[:,:3]=torch.tensor([3,4,0]);mask=torch.zeros_like(ids);mask[:,:3]=1
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'long_stereo.wav';ramp=np.linspace(-.4,.6,24*16000,dtype='float32')
            samples=np.stack((ramp,ramp*.5),axis=1);sf.write(path,samples,16000,subtype='FLOAT')
            wave=eval_audio.load_mono(path);halves=eval_audio.load_fixed20(path)
            expected=torchaudio.functional.resample(torch.from_numpy(samples.T.copy()).mean(0,keepdim=True),16000,32000)[0][64000:704000]
            torch.testing.assert_close(torch.cat(halves),expected,rtol=0,atol=0)
            self.assertFalse(torch.equal(torch.cat(halves),wave[:640000]))
            fingerprints=[]
            for target in registry.ROUTES:
                model,modules=native(target);model.eval().requires_grad_(False)
                tok=types.SimpleNamespace(eos_token_id=0,pad_token_id=17,encode=lambda *a,**kw:[3,4,0],decode=lambda ids,**kw:str(ids))
                enc=types.SimpleNamespace(tokenize=lambda *a:dict(input_ids=ids.clone(),attention_mask=mask.clone()))
                with torch.inference_mode():
                    prefix,_=model.generate_prefix_inference(dict(audio1=halves[0][None],audio2=halves[1][None],input={'input_ids':ids}))
                    tok.eos_token_id=int(model.caption_decoder.lm(inputs_embeds=prefix,use_cache=False).logits[:,-1].argmax(-1))
                loaded=(model,tok,torch.device('cpu'),enc,eval_audio,{'eval_variant':target},{**modules,'data.fixed20':eval_audio})
                for task,sample in (('mmau',dict(waveform=wave)),('mmar',dict(audio_path_resolved=str(path)))):
                    model.audio_encoder.calls=0
                    result=benchmark.generate(loaded,dict(prompt='Question? a) One b) Two',**sample))
                    self.assertEqual(model.audio_encoder.calls,1);self.assertEqual(result['generated_token_ids'],[tok.eos_token_id])
                    self.assertEqual(result['first_answer_logit_position'],382);fingerprints.append(result['input_fingerprint_sha256'])
            self.assertEqual(len(set(fingerprints)),1)
            padded=eval_audio.fixed_len(torch.arange(8,dtype=torch.float32),640000)
            self.assertTrue(torch.equal(padded[:8],torch.arange(8,dtype=torch.float32)));self.assertEqual(int(padded[8:].count_nonzero()),0)


if __name__=='__main__':unittest.main()
