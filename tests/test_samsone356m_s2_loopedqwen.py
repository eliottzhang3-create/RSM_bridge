"""Independent formulas, whole-sequence recurrence, freezing and exact trainer resume."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import torch
from samsone356m_loopedqwen_fixture import tiny_bundle, tokenizer_files
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_s2_l14_25x3_loopedqwen import adapters, checkpoint, contract, data, model, preflight, train, staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


class LoopedQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone-loopqwen-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tokens = self.folder/"tokenizer"
        tokenizer_files(self.tokens)

    def batch(self, attention="sdpa"):
        f = training_fixture(self.folder/"data",2)
        index = data.build_index(f.output,self.tokens,self.folder/"cache")
        records = data.Records(index); self.addCleanup(records.close)
        bundle = tiny_bundle(self.tokens,attention=attention)
        dataset = data.AudioDataset(records,bundle[1])
        return bundle[0], data.collate([dataset[0],dataset[1]],bundle[1].model.text_model.tokenizer)

    @staticmethod
    def perturb(wrapped):
        with torch.no_grad():
            for n,p in wrapped.named_parameters():
                if p.requires_grad:
                    if any(k in n for k in ("g_state","g_mix","gamma","kappa","pass_delta","rem_delta")):
                        p.normal_(std=.03)
                    elif n.endswith(".lora_b"):
                        p.normal_(std=.01)

    @staticmethod
    def plain_lm(wrapped):
        from transformers import LlamaForCausalLM
        lm = wrapped.audio_lm.text_model.model
        plain = LlamaForCausalLM(copy.deepcopy(lm.config)).eval()
        state = {n.replace(".base.", "."):v for n,v in lm.state_dict().items()
                 if not n.startswith("model.adapters.") and not n.endswith((".lora_a", ".lora_b", ".pass_delta", ".rem_delta"))}
        plain.load_state_dict(state,strict=True)
        return plain

    def test_production_meta_inventory_and_unique_optimizer_zero_original(self):
        with torch.device("meta"):
            wrapped,_,_ = tiny_bundle(self.tokens,width=960,production=True)
        counts = wrapped.audit()
        self.assertEqual(counts["new_total"],7807488)
        self.assertEqual(counts["original_trainable"],0)
        self.assertEqual(adapters.expected_parameters(),{"workspace_entry":399360,"mixers12":3306240,
            "core_lora_ab":2580480,"core_lora_scales":16128,"coda_lora_ab":1505280})
        opt = preflight.build_optimizer(wrapped,contract.geometry(272824))
        ids = [id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertFalse(set(ids)&wrapped._original_parameter_ids)
        self.assertEqual(len(wrapped.audio_lm.text_model.model.model.layers),32)
        self.assertEqual([group["weight_decay"] for group in opt.param_groups],[0.,.01])

    def test_entry_mixer_and_conditioned_lora_literal_formulas_and_gradients(self):
        cfg = adapters.AdapterConfig(entry_rank=4,mixer_rank=4,lora_rank=3,coda_lora_rank=3)
        entry = adapters.WorkspaceEntry(8,cfg).double()
        mix = adapters.CrossPassMixer(8,cfg).double()
        base = torch.nn.Linear(8,6,bias=False).double().requires_grad_(False)
        lora = adapters.LoRALinear(base,3,cfg,conditioned=True).double()
        for module in (entry,mix,lora):
            with torch.no_grad():
                for n,p in module.named_parameters():
                    if p.requires_grad: p.normal_(std=.2)
        def norm(x,w):
            return torch.nn.functional.rms_norm(x,(x.shape[-1],),w,1e-5)
        for kind,module in (("entry",entry),("mix",mix),("lora",lora)):
            ref = copy.deepcopy(module)
            x = torch.randn(2,5,8,dtype=torch.float64,requires_grad=True)
            memory = torch.randn_like(x,requires_grad=True)
            xr,mr = x.detach().clone().requires_grad_(),memory.detach().clone().requires_grad_()
            # Out-of-range requests clamp to trained slot1, not unused slot6.
            pi,ri=1,0
            if kind=="entry":
                actual=module(x,memory,6,0)
                ns,na=norm(mr,ref.norm_s.weight),norm(xr,ref.norm_a.weight)
                matched=ns*((xr.square().mean(-1,keepdim=True)+1e-6).sqrt()/(ns.square().mean(-1,keepdim=True)+1e-6).sqrt())
                delta=(torch.cat((ns,na),-1)@ref.entry_a.T)@ref.entry_b.T
                gs=ref.g_state_base+ref.g_state_pass[pi]+ref.g_state_rem[ri]
                gm=ref.g_mix_base+ref.g_mix_pass[pi]+ref.g_mix_rem[ri]
                expected=xr+gs.tanh()*(matched-xr)+gm*delta
            elif kind=="mix":
                actual=module(x,memory,6,0)
                delta=(norm(mr,ref.norm.weight)@ref.mix_a.T)@ref.mix_b.T
                gamma=ref.gamma+ref.gamma_pass[pi]+ref.gamma_rem[ri]
                dk=ref.delta_kappa+ref.dkappa_pass[pi]+ref.dkappa_rem[ri]
                expected=xr+dk*xr+gamma*delta
            else:
                module._context=(True,6,0)
                actual=module(x)
                gate=1+ref.pass_delta[pi]+ref.rem_delta[ri]
                expected=xr@ref.base.weight.T+((xr@ref.lora_a.T)*gate)@ref.lora_b.T*ref.scale
            torch.testing.assert_close(actual,expected,rtol=1e-11,atol=1e-12)
            objective=torch.randn_like(actual)
            (actual*objective).sum().backward();(expected*objective).sum().backward()
            torch.testing.assert_close(x.grad,xr.grad,rtol=1e-10,atol=1e-11)
            if kind!="lora": torch.testing.assert_close(memory.grad,mr.grad,rtol=1e-10,atol=1e-11)
            for n,p in module.named_parameters():
                if p.requires_grad:
                    torch.testing.assert_close(p.grad,dict(ref.named_parameters())[n].grad,rtol=1e-10,atol=1e-11,msg=n)

    def test_zero_init_T123_identity_and_learned_T1_still_stock_eager_sdpa(self):
        for backend in ("eager","sdpa"):
            if backend=="sdpa": self.folder=self.folder/"sdpa"; self.folder.mkdir()
            wrapped,batch=self.batch(backend)
            lm=wrapped.audio_lm.text_model.model
            plain=self.plain_lm(wrapped)
            args=wrapped.prepare_inputs(batch);args.pop("labels")
            with torch.no_grad():
                expected=plain(**args).logits
                for passes in (1,2,3):
                    actual=lm(**args,num_passes=passes).logits
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                self.perturb(wrapped)
                t1=lm(**args,num_passes=1).logits
                t3=lm(**args,num_passes=3).logits
                torch.testing.assert_close(t1,expected,rtol=0,atol=0)
                self.assertGreater(float((t3-expected).abs().max()),1e-5)
            wrapped.audit()

    def test_whole_sequence_entry_mixer_first_pass_off_and_full_gradient(self):
        wrapped,batch=self.batch();self.perturb(wrapped)
        dec=wrapped.audio_lm.text_model.model.model
        finals,entries,mixes,core_contexts,coda_contexts=[],[],[],[],[]
        def final(_m,_a,out):
            if out.requires_grad: out.retain_grad()
            finals.append(out)
        handles=[dec.layers[24].register_forward_hook(final),
            dec.adapters.workspace_entry.register_forward_pre_hook(lambda _m,a:entries.append(a))]
        for mix in dec.adapters.mixers:
            handles.append(mix.register_forward_pre_hook(lambda _m,a:mixes.append(a)))
        core=dec.layers[13].self_attn.q_proj
        coda=dec.layers[25].self_attn.q_proj
        handles += [core.register_forward_pre_hook(lambda m,a:core_contexts.append((m._context,a[0].shape))),
                    coda.register_forward_pre_hook(lambda m,a:coda_contexts.append(m._context))]
        try:
            args=wrapped.prepare_inputs(batch)
            wrapped.audio_lm.text_model.model(**args).loss.backward()
        finally:
            for h in handles:h.remove()
        self.assertEqual(len(finals),3)
        self.assertFalse(finals[0].requires_grad)
        self.assertEqual([a[2:] for a in entries],[(0,1),(1,0)])
        length=args["inputs_embeds"].shape[1]
        self.assertEqual(len(mixes),24)
        for i,(x,m,pi,ri) in enumerate(mixes):
            self.assertEqual(x.shape[1],length)
            self.assertIs(m,finals[i//12])
            self.assertEqual((pi,ri),(i//12,1-i//12))
        for i,(_,previous,_,_) in enumerate(entries):self.assertIs(previous,finals[i])
        self.assertEqual([a[0] for a in core_contexts],[(False,None,None),(True,0,1),(True,1,0)])
        self.assertTrue(all(shape[1]==length for _,shape in core_contexts))
        self.assertEqual(coda_contexts,[(True,None,None)])
        for out in finals[1:]:
            for indexes in (slice(0,1),slice(1,51),slice(51,52),slice(52,None)):
                self.assertGreater(float(out.grad[:,indexes].norm()),0)
        self.assertEqual(dec.last_layer_trace,contract.SCHEDULE)
        wrapped.audit();model.gradient_audit(wrapped)

    def test_native_causality_labels_fp32_eval_diagnostics_and_no_audio_hooks(self):
        wrapped,batch=self.batch();self.perturb(wrapped)
        encoder=wrapped.audio_lm.audio_encoder
        # Reject any attempted intermediate hook registration during frontend.
        with patch.object(torch.nn.Module,"register_forward_hook",side_effect=AssertionError("no intermediate taps")):
            args=wrapped.prepare_inputs(batch)
        self.assertNotIn("whisper_memory",args)
        result=model.source_probe(wrapped,batch)
        self.assertEqual(result["scope"],"entire sequence")
        self.assertEqual(len(result["layer_trace"]),56)
        self.assertIn("entry2",result["diagnostics"])
        self.assertIn("pass3_L25",result["diagnostics"])
        self.assertTrue(all(not m.training for m in encoder.modules()))
        self.assertFalse(wrapped.audio_lm.projector.training)
        wrapped.train();wrapped.audit()

    def test_zero_grad_initialization_then_learning_frozen_exact_and_unused_slots(self):
        wrapped,batch=self.batch();frozen=model.frozen_digest(wrapped)
        opt=preflight.build_optimizer(wrapped,contract.geometry(2))
        observed=[]
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            wrapped(batch).backward();model.gradient_audit(wrapped)
            observed.append({n:float(p.grad.norm()) for n,p in wrapped.named_parameters() if p.requires_grad})
            for n,p in wrapped.named_parameters():
                if p.requires_grad and any(k in n for k in ("_pass","_rem","pass_delta","rem_delta")):
                    self.assertEqual(float(p.grad[2:].abs().sum()),0,n)
            torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            opt.step()
        self.assertEqual(model.frozen_digest(wrapped),frozen)
        first,last=observed[0],observed[-1]
        self.assertTrue(all(v==0 for n,v in first.items() if n.endswith(".lora_a")))
        for part in (".entry_a",".mix_a",".lora_a",".pass_delta",".rem_delta"):
            self.assertTrue(any(v>0 for n,v in last.items() if part in n),part)
        for n,p in wrapped.named_parameters():
            if p.requires_grad:
                if any(k in n for k in ("g_state","g_mix","gamma","kappa","pass_delta","rem_delta",".norm")):
                    self.assertEqual(model.parameter_group(n),"no_decay",n)
            else:self.assertIsNone(p.grad,n)

    def test_context_restored_after_exception_and_runtime_policy_rejected(self):
        wrapped,batch=self.batch();dec=wrapped.audio_lm.text_model.model.model
        args=wrapped.prepare_inputs(batch)
        with patch.object(dec.layers[25].self_attn.q_proj.base,"forward",side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError,"injected"):wrapped.audio_lm.text_model.model(**args)
        self.assertTrue(all(m._context==(False,None,None) for m in dec.modules() if isinstance(m,adapters.LoRALinear)))
        for kwargs in ({"use_cache":True},{"num_passes":4},{"whisper_memory":torch.ones(1)}):
            with self.assertRaises(ValueError):
                wrapped.audio_lm.text_model.model(**{**args,**kwargs})
        wrapped.audio_lm.text_model.model.gradient_checkpointing_enable()
        with self.assertRaises(ValueError):wrapped.audit()

    def test_independent_unrolled_forward_and_sum_of_two_adapted_core_gradients(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        wrapped,batch=self.batch();self.perturb(wrapped)
        lm=wrapped.audio_lm.text_model.model;dec=lm.model
        ref=copy.deepcopy(dec)
        copies=[copy.deepcopy(ref.layers[13:25]) for _ in range(2)]
        args=wrapped.prepare_inputs(batch);x=args["inputs_embeds"]
        pos=torch.arange(x.shape[1]);position_ids=pos[None]
        mask=create_causal_mask(config=ref.config,input_embeds=x,attention_mask=args["attention_mask"],
            cache_position=pos,past_key_values=None,position_ids=position_ids)
        kwargs=dict(attention_mask=mask,position_ids=position_ids,past_key_value=None,
                    cache_position=pos,position_embeddings=ref.rotary_emb(x,position_ids))
        with torch.no_grad():
            anchor=x
            for layer in ref.layers[:13]:anchor=layer(anchor,**kwargs)
            previous=anchor
            for layer in ref.layers[13:25]:previous=layer(previous,**kwargs)
        e=ref.adapters.workspace_entry
        for p in range(2):
            ri=1-p
            ns,na=e.norm_s(previous),e.norm_a(anchor)
            matched=ns*((anchor.square().mean(-1,keepdim=True)+1e-6).sqrt()/(ns.square().mean(-1,keepdim=True)+1e-6).sqrt())
            delta=(torch.cat((ns,na),-1)@e.entry_a.T)@e.entry_b.T
            gs=e.g_state_base+e.g_state_pass[p]+e.g_state_rem[ri]
            gm=e.g_mix_base+e.g_mix_pass[p]+e.g_mix_rem[ri]
            hidden=anchor+gs.tanh()*(matched-anchor)+gm*delta
            for j,layer in enumerate(copies[p]):
                m=ref.adapters.mixers[j]
                gamma=m.gamma+m.gamma_pass[p]+m.gamma_rem[ri]
                dk=m.delta_kappa+m.dkappa_pass[p]+m.dkappa_rem[ri]
                delta=(m.norm(previous)@m.mix_a.T)@m.mix_b.T
                hidden=hidden+dk*hidden+gamma*delta
                for lora in layer.modules():
                    if isinstance(lora,adapters.LoRALinear):lora._context=(True,p,ri)
                hidden=layer(hidden,**kwargs)
            previous=hidden
        for layer in ref.layers[25:]:
            for lora in layer.modules():
                if isinstance(lora,adapters.LoRALinear):lora._context=(True,None,None)
            hidden=layer(hidden,**kwargs)
        expected=torch.nn.functional.linear(ref.norm(hidden),lm.lm_head.weight)
        actual=lm(**args)
        torch.testing.assert_close(actual.logits,expected,rtol=2e-5,atol=2e-6)
        loss=torch.nn.functional.cross_entropy(expected[:,:-1].reshape(-1,34111),args["labels"][:,1:].reshape(-1),ignore_index=-100)
        torch.testing.assert_close(actual.loss,loss,rtol=2e-6,atol=2e-6)
        actual.loss.backward();loss.backward()
        for j,layer in enumerate(dec.layers[13:25]):
            for n,param in layer.named_parameters():
                if param.requires_grad:
                    parts=[dict(layers[j].named_parameters())[n].grad for layers in copies]
                    torch.testing.assert_close(param.grad,sum(parts),rtol=4e-5,atol=3e-8,msg=f"core{j}.{n}")
        for n,param in dec.adapters.named_parameters():
            torch.testing.assert_close(param.grad,dict(ref.adapters.named_parameters())[n].grad,rtol=4e-5,atol=3e-8,msg=n)
        for j,layer in enumerate(dec.layers[25:]):
            for n,param in layer.named_parameters():
                if param.requires_grad:
                    torch.testing.assert_close(param.grad,dict(ref.layers[25+j].named_parameters())[n].grad,rtol=4e-5,atol=3e-8,msg=n)

    def test_real960_gqa_core_coda_lora_and_all_adapter_branches_backward(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import create_causal_mask
        cfg=adapters.AdapterConfig()
        config=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=2,
            num_attention_heads=15,num_key_value_heads=5,vocab_size=31,use_cache=False)
        config._attn_implementation="sdpa"
        lm=LlamaForCausalLM(config).float().eval().requires_grad_(False)
        original=list(lm.parameters());core,coda=lm.model.layers
        for layer,conditioned in ((core,True),(coda,False)):
            for parent,name in adapters.LORA_TARGETS:
                owner=getattr(layer,parent)
                setattr(owner,name,adapters.LoRALinear(getattr(owner,name),16,cfg,conditioned=conditioned))
        added=adapters.LoopAdapters(960,cfg)
        with torch.no_grad():
            for n,p in added.named_parameters():
                if any(k in n for k in ("g_state","g_mix","gamma","kappa")):p.fill_(.1)
            for m in lm.modules():
                if isinstance(m,adapters.LoRALinear):m.lora_b.normal_(std=.001)
        anchor=torch.randn(1,5,960)*.2
        pos=torch.arange(5)
        mask=create_causal_mask(config=config,input_embeds=anchor,attention_mask=torch.ones(1,5,dtype=torch.long),
            cache_position=pos,past_key_values=None,position_ids=pos[None])
        kw=dict(attention_mask=mask,position_ids=pos[None],past_key_value=None,cache_position=pos,
                position_embeddings=lm.model.rotary_emb(anchor,pos[None]))
        with torch.no_grad():previous=core(anchor,**kw)
        for pi,ri in ((0,1),(1,0)):
            hidden=added.workspace_entry(anchor,previous,pi,ri)
            for mix in added.mixers:hidden=mix(hidden,previous,pi,ri)
            with adapters.lora_context(core,active=True,p_idx=pi,rem_idx=ri):hidden=core(hidden,**kw)
            previous=hidden
        with adapters.lora_context(coda,active=True):hidden=coda(previous,**kw)
        (lm.model.norm(hidden)*torch.randn_like(hidden)).mean().backward()
        self.assertEqual(core.self_attn.k_proj.out_features,320)
        for p in original:self.assertIsNone(p.grad)
        for n,p in added.named_parameters():
            self.assertIsNotNone(p.grad,n);self.assertTrue(torch.isfinite(p.grad).all(),n)
        for layer in (core,coda):
            self.assertGreater(float(layer.self_attn.k_proj.lora_b.grad.norm()),0)

    def test_cpu_preflight_sealed_S2_and_no_audio_decode(self):
        from types import SimpleNamespace
        from samsone_stage1 import common
        f=training_fixture(self.folder/"data",2)
        bundle=tiny_bundle(self.tokens)
        init=self.folder/"initial.ckpt";torch.save({"state_dict":bundle[0].state_dict()},init)
        bundle[2]["checkpoint_sha256"]=contract.identity(init)["sha256"]
        args=SimpleNamespace(data_dir=f.output,text_model_dir=str(self.tokens),checkpoint=init,
            whisper_dir=str(common.WHISPER_CONFIG_DIR),index_cache_root=self.folder/"cache",output_root=self.folder/"new",
            config_output=self.folder/"admission.json",resume_checkpoint=None,stage_workers=2,loader_workers=2)
        with patch.object(model,"build",return_value=bundle),patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("no decode")):
            value=preflight.prepare(args)
        self.assertEqual(value["trainability"]["original_trainable"],0)
        self.assertEqual(value["contract"]["recipe"]["recurrence"]["mode"],"gated_workspace")
        self.assertEqual(value["contract"]["geometry"]["global_batch_size"],64)
        from samsone_ac_avqa_training_fixture import training_fixture as merged_fixture
        (self.folder/"merged").mkdir();merged=merged_fixture(self.folder/"merged",2)
        with self.assertRaises(ValueError):data.build_index(merged.output,self.tokens,self.folder/"bad-cache")

    def test_lr_endpoints_all_groups_exact_batches_and_no_original_optimizer(self):
        g=contract.geometry(272824)
        self.assertEqual((g["world_size"],g["microbatch"],g["accumulation"],g["global_batch_size"]),(8,2,4,64))
        self.assertEqual((g["total_steps"],g["warmup_steps"],g["last_update_rows"]),(12789,640,56))
        self.assertEqual([contract.lr_at(i,g) for i in (0,639,12788)],[5e-6,1e-4,5e-6])
        for i in range(g["total_steps"]):self.assertEqual(contract.lr_at(i,g,"other"),contract.lr_at(i,g,"no_decay"))
        for count in (1,7,8,17,56,64,65):
            geo=contract.geometry(count)
            observed=[i for update in range(geo["steps_per_epoch"]) for rank in range(8)
                for micro in train.update_indices(list(range(count)),update,rank,geo) for i in micro]
            self.assertEqual(sorted(observed),list(range(count)))

    def test_checkpoint_full_roundtrip_rejects_old_routes_config_scales_and_frozen_corruption(self):
        wrapped,batch=self.batch();g=contract.geometry(2,1,1,1);c={"geometry":g,"recipe":contract.RECIPE}
        opt=preflight.build_optimizer(wrapped,g)
        wrapped(batch).backward();opt.step()
        for group in opt.param_groups:group["lr"]=contract.lr_at(1,g,group["lr_group"])
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device("cpu"))],model.frozen_digest(wrapped))
        path=self.folder/"roundtrip.ckpt";checkpoint.save(path,saved)
        saved=torch.load(path,weights_only=True)
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        fresh,_,_=tiny_bundle(self.tokens);fresh.load_state_dict(saved["state_dict"],strict=True)
        for n,p in wrapped.state_dict().items():self.assertTrue(torch.equal(p,fresh.state_dict()[n]),n)
        for edit in ({"schema_version":3},{"route":"samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1"},
                     {"adapter_config":{**saved["adapter_config"],"max_passes":3}},{"cursor":[3,0]}):
            with self.assertRaises(ValueError):checkpoint.validate({**saved,**edit},wrapped,opt,c)
        bad=copy.deepcopy(saved);name=next(n for n in bad["state_dict"] if n.endswith(".base.weight"));bad["state_dict"][name].add_(1)
        with self.assertRaisesRegex(ValueError,"frozen initialization"):checkpoint.validate(bad,wrapped,opt,c)
        bad=copy.deepcopy(saved);name=next(n for n in bad["state_dict"] if n.endswith(".pass_delta"));bad["state_dict"][name]=bad["state_dict"][name][:2]
        with self.assertRaisesRegex(ValueError,"invalid model tensor"):checkpoint.validate(bad,wrapped,opt,c)

    def test_staging_raw_bytes_owned_cleanup(self):
        from types import SimpleNamespace
        f=training_fixture(self.folder/"data",2)
        index=data.build_index(f.output,self.tokens,self.folder/"cache")
        records=data.Records(index);self.addCleanup(records.close)
        root=self.folder/"staged"
        with patch.object(staging,"validate_root",lambda x:Path(x)),patch.object(staging,"remaining_memory",return_value=None), \
             patch.object(staging.shutil,"disk_usage",return_value=SimpleNamespace(free=2**50)):
            producer=staging.Stager(records,root,"fixture",2)
            try:
                producer.thread.join(timeout=15)
                self.assertTrue(producer.complete);self.assertIsNone(producer.error)
                for source in (f.avwav,f.mcqwav):
                    self.assertEqual(source.read_bytes(),(root/staging.local_name(str(source.resolve()))).read_bytes())
                with self.assertRaises(ValueError):staging.cleanup(root,"wrong")
            finally:
                producer.close();staging.cleanup(root,"fixture")
        self.assertFalse(root.exists())

    def test_real_two_rank_training_clip_and_continuous_vs_two_resume_positions(self):
        f = training_fixture(self.folder / "data", 9)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        seal = data.verify_index(index)
        # Explicit CPU geometry includes a final window with an empty rank.
        # The production CLI remains fixed at 8 ranks/micro2/GA4/GBS64.
        g = contract.geometry(9, 2, 2, 2)
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["dataset_seal"]}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(f.output),
                  "text_model_dir": str(self.tokens), "output_root": str(self.folder / "continuous"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "stage_workers": 2}
        def launch(value, stop=None):
            path = self.folder / "worker.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0",
                   "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": "2",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, streams = [], []
            try:
                for rank in range(2):
                    log = self.folder / f"worker_{time.time_ns()}_{rank}.log"
                    stream = log.open("wb"); streams.append((stream, log))
                    command = [sys.executable, "-B", str(ROOT / "tests/samsone356m_loopedqwen_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)},
                                                      stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, streams):
                    self.assertEqual(process.wait(timeout=240), 0, log.read_text(encoding="utf-8", errors="replace")[-18000:])
            finally:
                for p in processes:
                    if p.poll() is None: p.kill()
                    p.wait()
                for stream, _ in streams: stream.close()
        def final(value):
            root = Path(value["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["total_training_rows"], 27)
            self.assertEqual(report["optimizer_steps"], 6)
            grads = json.loads((root / "first_gradient_rank0.json").read_text())
            self.assertEqual(grads["clip_max_norm"], 1.)
            self.assertGreater(grads["pre_clip_l2"], 0)
            return torch.load(root / "checkpoints/model--step-6.ckpt", weights_only=True)
        launch(config)
        expected = final(config)
        for stop in (1, 2):
            resumed = dict(config, output_root=str(self.folder / f"resume{stop}"))
            launch(resumed, stop)
            resumed.update(resume_checkpoint=str(Path(resumed["output_root"])/f"formal/checkpoints/model--step-{stop}.ckpt"),
                           resume_step=stop)
            launch(resumed)
            actual = final(resumed)
            stats = {"resume_step": stop, "bitwise_equal": True, "max_abs": {}}
            for field, values, other in (("model", expected["state_dict"], actual["state_dict"]),
                    ("optimizer", {f"{i}.{n}": t for i, s in expected["optimizer"]["state"].items() for n, t in s.items()},
                     {f"{i}.{n}": t for i, s in actual["optimizer"]["state"].items() for n, t in s.items()})):
                for name, tensor in values.items():
                    right = other[name]
                    exact = field == "model" and not model.trainable_name(name) or field == "optimizer" and name.endswith(".step")
                    stats["bitwise_equal"] &= torch.equal(tensor, right)
                    delta = float((tensor.double()-right.double()).abs().max())
                    stats["max_abs"][field] = max(delta, stats["max_abs"].get(field, 0.))
                    if exact:
                        self.assertTrue(torch.equal(tensor, right), name)
                    else:
                        scale = max(float(tensor.abs().max()), float(right.abs().max()))
                        eps = 16 * torch.finfo(torch.float32).eps
                        torch.testing.assert_close(tensor, right, rtol=eps, atol=eps*scale, msg=name)
            self.assertEqual(expected["scheduler"], actual["scheduler"])
            self.assertEqual(expected["cursor"], actual["cursor"])
            LAST_RESUME_COMPARISONS.append(stats)
            print(json.dumps(stats), flush=True)

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 no_autocast", preview.stdout)
        self.assertIn("gpus=8", preview.stdout)
        for setting in ("GBS64 micro2 GA4", "max_lr1e-4 min_lr5e-6", "original_parameters_FROZEN", "samsone_356m_model_bf16.ckpt"):
            self.assertIn(setting, preview.stdout)
        self.assertIn("data/Mizar/s2_samsone_paths_filtered_v2", preview.stdout)
        self.assertIn("samsone356m_s2_", preview.stdout)
        self.assertIn("epochs3", preview.stdout)
        conda = self.folder / "conda with spaces/etc/profile.d/conda.sh"
        conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n', encoding="utf-8", newline="\n")
        binaries = self.folder / "bin"
        binaries.mkdir()
        (binaries / "python").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n', encoding="utf-8", newline="\n")
        (binaries / "vc").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n', encoding="utf-8", newline="\n")
        for path in binaries.iterdir(): path.chmod(0o755)
        cpu, vc = self.folder / "cpu.txt", self.folder / "vc.txt"
        env = {**os.environ, "RSMOL_CONDA_BASE": conda.parents[2].as_posix(),
               "CPU_CAPTURE": cpu.as_posix(), "VC_CAPTURE": vc.as_posix()}
        def call(*options, fail="0"):
            return subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                "test", binaries.as_posix(), wrapper.as_posix(), "--data-dir", "data with spaces",
                "--output-dir", "output with spaces", *options], env={**env, "FAIL_CPU": fail}, capture_output=True, text=True)
        result = call("--preflight-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(vc.exists())
        result = call()
        self.assertEqual(result.returncode, 0, result.stderr)
        submitted = vc.read_text().splitlines()
        self.assertEqual(submitted.count("submit"), 1)
        self.assertEqual(submitted[submitted.index("-g")+1], "8")
        self.assertEqual(submitted[submitted.index("-p")+1], "pdgpu-3090")
        self.assertEqual(submitted[submitted.index("-c")+1], "64")
        self.assertEqual(submitted[submitted.index("-m")+1], "256G")
        self.assertEqual(submitted[submitted.index("-n")+1], "1")
        self.assertIn("data with spaces", cpu.read_text().splitlines())
        self.assertIn("CUDA=", cpu.read_text().splitlines())
        vc.unlink()
        self.assertNotEqual(call(fail="7").returncode, 0)
        self.assertFalse(vc.exists())

    def test_gpu_bash_failure_always_invokes_owned_cleanup(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        binaries = self.folder / "bin"
        binaries.mkdir()
        activate = self.folder / "conda/etc/profile.d/conda.sh"
        activate.parent.mkdir(parents=True)
        activate.write_text('conda() { return 0; }\n', newline="\n")
        (binaries / "python").write_text('#!/usr/bin/env bash\nif [[ "$*" == *"print(load_sealed"* ]]; then printf "%s\\n" "$OUT_ROOT"; fi\nprintf "%s\\n" "$@" >> "$CAPTURE"\n', newline="\n")
        (binaries / "torchrun").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\nexit 7\n', newline="\n")
        (binaries / "flock").write_text('#!/usr/bin/env bash\nexit 0\n', newline="\n")
        for path in binaries.iterdir(): path.chmod(0o755)
        capture = self.folder / "calls"
        env = {**os.environ, "RSMOL_CONDA_BASE": activate.parents[2].as_posix(), "CAPTURE": capture.as_posix(),
               "OUT_ROOT": (self.folder / "outer with spaces").as_posix()}
        result = subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            "test", binaries.as_posix(), (contract.PACKAGE / "run.sh").as_posix(), "config with spaces"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 7, result.stderr)
        calls = capture.read_text().splitlines()
        self.assertIn("--nproc_per_node=8", calls)
        self.assertIn("samsone356m_s2_l14_25x3_loopedqwen.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)

