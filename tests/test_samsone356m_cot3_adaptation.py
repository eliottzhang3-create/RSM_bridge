"""Production356 geometry/assets plus independent shared-weight gradient sum."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from samsone356m_cot3_l14_25x4_lora import contract, model, data, initialization, preflight
from samsone356m_cot3_l14_25x4_lora.recurrent import install
from samsone356m_cot3_training_fixture import tokenizer_files, tiny_bundle


class AdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='cot3-356-adapt-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tokens = self.root/'tokens'
        tokenizer_files(self.tokens)

    def test_strict_complete356_constructor_assets_and_wrong_bpe_rejection(self):
        original = contract.ROOT/'samsone356m_s2_full_finetune'
        self.assertEqual((contract.PACKAGE/'initialization.py').read_bytes(),(original/'initialization.py').read_bytes())
        for path in (original/'assets/smollm2-360m').glob('*.json'):
            self.assertEqual(path.read_bytes(),(contract.PACKAGE/'assets/smollm2-360m'/path.name).read_bytes())
        path = self.tokens/'config.json'
        saved = path.read_bytes()
        cfg = json.loads(saved); cfg['num_hidden_layers'] = 30
        path.write_text(json.dumps(cfg),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'360M config'): data.native_tokenizer(self.tokens)
        path.write_bytes(saved)
        path = self.tokens/'tokenizer.json'
        cfg = json.loads(path.read_text(encoding='utf-8'))
        cfg['model']['merges'][0],cfg['model']['merges'][1] = cfg['model']['merges'][1],cfg['model']['merges'][0]
        path.write_text(json.dumps(cfg),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'BPE'): data.native_tokenizer(self.tokens)

    def test_full356_meta_trainability_unique_groups_exact_inventory(self):
        with torch.device('meta'):
            native, _, _ = tiny_bundle(self.tokens,width=960,wrap=False)
            native.requires_grad_(False)
            native.projector.requires_grad_(True)
            native.text_model.requires_grad_(True)
            native.text_model.embedding_layer.weight.requires_grad_(False)
            native.text_model.model.config.use_cache = False
            from samsone356m_cot3_l14_25x4_lora.recurrent import RecurrentDecoder
            native.text_model.model.set_decoder(RecurrentDecoder(native.text_model.model.model))
            wrapped = model.TrainingModel.__new__(model.TrainingModel)
            torch.nn.Module.__init__(wrapped); wrapped.audio_lm=native; wrapped.train()
        counts=wrapped.audit()
        self.assertEqual({k:counts[k] for k in ('loop','gate','other')},
            {'loop':117987840,'gate':9306560,'other':197939520})
        self.assertEqual(sum(counts[k] for k in ('loop','gate','other')),325233920)
        opt=preflight.build_optimizer(wrapped,contract.geometry(570701))
        self.assertEqual([g['lr_group'] for g in opt.param_groups],['loop','gate','other'])
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in wrapped.parameters() if p.requires_grad})
        decoder=native.text_model.model.model
        self.assertEqual(decoder.layers[13].self_attn.k_proj.out_features,320)
        self.assertEqual(decoder.shared_gate.linear.weight.shape,(960,1920))

    def decoder(self):
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=32,
            num_attention_heads=2,num_key_value_heads=1,vocab_size=31,use_cache=False,tie_word_embeddings=True)
        cfg._attn_implementation='sdpa'
        lm=LlamaForCausalLM(cfg).float().eval()
        parameters=dict(lm.model.named_parameters()); state={k:v.clone() for k,v in lm.state_dict().items()}
        install(lm)
        for name,p in parameters.items(): self.assertIs(dict(lm.model.named_parameters())[name],p)
        for name,v in state.items(): self.assertTrue(torch.equal(v,lm.state_dict()[name]))
        return lm

    def test_independent_unroll_all_base_gate_lora_gradients_sum_across_uses(self):
        lm=self.decoder(); d=lm.model
        with torch.no_grad():
            for n,p in d.named_parameters():
                if n.endswith('.b'): p.normal_(std=.03)
            d.shared_gate.linear.weight.normal_(std=.03)
        prefix=copy.deepcopy(d.layers[:13])
        cores=[copy.deepcopy(d.layers[13:25]) for _ in range(4)]
        gates=[copy.deepcopy(d.shared_gate) for _ in range(4)]
        tails=[copy.deepcopy(d.layers[25:]) for _ in range(4)]
        norms=[copy.deepcopy(d.norm) for _ in range(4)]
        banks=copy.deepcopy(d.loop_loras)
        step_banks=[copy.deepcopy(d.step_loras) for _ in range(3)]
        x=torch.randn(4,5,16,requires_grad=True)
        rx=x.detach().clone().requires_grad_(True)
        mask=torch.ones(4,5,dtype=torch.long);mask[1,-1]=0
        actual=d.forward_joint(x,mask,1)
        h=rx;kw=d.setup(h,mask)
        for layer in prefix:h=layer(h,**kw)
        expected=[]
        def block(layer,hidden,adapters,kw):
            weights={name.replace('__','.')+'.weight':
                dict(layer.named_parameters())[name.replace('__','.')+'.weight']+2*(adapter.b@adapter.a)
                for name,adapter in adapters.items()}
            return torch.func.functional_call(layer,weights,(hidden,),kw)
        for phase in range(4):
            kw=d.setup(h,mask[phase:]);prev=h
            for layer,adapter in zip(cores[phase],banks[phase]):h=block(layer,h,adapter,kw)
            # Independently apply the original concat-gate formula.
            g=torch.sigmoid(torch.nn.functional.linear(torch.cat((h,prev),-1),gates[phase].linear.weight,gates[phase].linear.bias))
            h=g*h+(1-g)*prev
            exit=h[:1];kw=d.setup(exit,mask[phase:phase+1])
            for j,layer in enumerate(tails[phase]):
                exit=block(layer,exit,step_banks[phase][j],kw) if phase<3 else layer(exit,**kw)
            expected.append(norms[phase](exit));h=h[1:]
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        probes=[torch.randn_like(y) for y in actual]
        loss=lambda ys:sum((.01/3 if i<3 else 1)*(y*probes[i]).mean() for i,y in enumerate(ys))
        loss(actual).backward();loss(expected).backward()
        def summed(module, copies):
            for name,p in module.named_parameters():
                want=sum(dict(c.named_parameters())[name].grad for c in copies)
                self.assertIsNotNone(p.grad,name)
                self.assertGreater(float(want.norm()),0,name)
                torch.testing.assert_close(p.grad,want,rtol=5e-4,atol=2e-7,msg=name)
        summed(d.layers[:13],[prefix]);summed(d.layers[13:25],cores)
        summed(d.layers[25:],tails);summed(d.shared_gate,gates);summed(d.norm,norms)
        summed(d.loop_loras,[banks]);summed(d.step_loras,step_banks)
        torch.testing.assert_close(x.grad,rx.grad,rtol=5e-4,atol=2e-7)

    def test_four_exit_traces_answer68_no_tail_lora_and_no_carry(self):
        lm=self.decoder();d=lm.model
        x=torch.randn(4,7,16);mask=torch.ones(4,7,dtype=torch.long)
        outputs=d.forward_joint(x,mask,1)
        self.assertEqual(len(d.last_trace),89)
        self.assertEqual(d.last_final_norm_calls,4)
        for phase in range(4):
            self.assertEqual([i for role,p,i in d.last_trace if role=='loop' and p==phase+1],list(range(13,25)))
            self.assertEqual([i for role,p,i in d.last_trace if role=='tail' and p==phase+1],list(range(25,32)))
        trace=[];gates=[];norm=[]
        hooks=[layer.register_forward_pre_hook(lambda m,a,i=i:trace.append(i)) for i,layer in enumerate(d.layers)]
        hooks += [d.shared_gate.register_forward_hook(lambda *a:gates.append(len(trace))),
            d.norm.register_forward_hook(lambda *a:norm.append(1))]
        try:answer=d(inputs_embeds=x[3:],attention_mask=mask[3:]).last_hidden_state
        finally:
            for hook in hooks:hook.remove()
        self.assertEqual(tuple(trace),contract.SCHEDULE)
        self.assertEqual(gates,[25,37,49,61]);self.assertEqual(norm,[1])
        torch.testing.assert_close(answer,outputs[3],rtol=1e-5,atol=1e-6)
        with torch.no_grad():
            for p in d.step_loras.parameters():p.add_(1)
        torch.testing.assert_close(answer,d(inputs_embeds=x[3:],attention_mask=mask[3:]).last_hidden_state,rtol=0,atol=0)
        d(inputs_embeds=torch.randn_like(x[3:]),attention_mask=mask[3:])
        torch.testing.assert_close(answer,d(inputs_embeds=x[3:],attention_mask=mask[3:]).last_hidden_state,rtol=0,atol=0)
        with self.assertRaises(ValueError):d(inputs_embeds=x[3:],use_cache=True)

    def test_8rank_micro1_GA8_full_and_tail_sample_accounting(self):
        from samsone356m_cot3_l14_25x4_lora.train import update_indices
        geo=contract.geometry(65)
        self.assertEqual((geo['world_size'],geo['microbatch'],geo['accumulation'],geo['global_batch_size']),(8,1,8,64))
        full=[update_indices(list(range(65)),0,r,geo) for r in range(8)]
        self.assertTrue(all([len(x) for x in rank]==[1]*8 for rank in full))
        tail=[update_indices(list(range(65)),1,r,geo) for r in range(8)]
        self.assertEqual(tail,[[[64]]]+[[[]] for _ in range(7)])
        with self.assertRaisesRegex(ValueError,'32'):
            tiny_bundle(self.tokens,layers=30)
