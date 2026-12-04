"""Frozen inventory, literal cross-attention math, recurrence and checkpoint tests."""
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
from samsone356m_frozen_adapter_direct_4gpu_fixture import tiny_bundle, tokenizer_files
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu import adapters, checkpoint, contract, data, model, preflight, train

ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


class FrozenAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone-frozen-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tokens = self.folder / "tokenizer"
        tokenizer_files(self.tokens)

    def batch(self, attention="sdpa"):
        f = training_fixture(self.folder / "data", 2)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        records = data.Records(index)
        self.addCleanup(records.close)
        bundle = tiny_bundle(self.tokens, attention=attention)
        dataset = data.AudioDataset(records, bundle[1])
        return bundle[0], data.collate([dataset[0], dataset[1]], bundle[1].model.text_model.tokenizer)

    @staticmethod
    def open_gates(wrapped):
        with torch.no_grad():
            for name, p in wrapped.named_parameters():
                if ".g_" in name or name.endswith(".gate"):
                    p.fill_(.15)
                if name.endswith(".lora_b.weight"):
                    p.normal_(std=.01)

    def test_exact_production_meta_inventory_and_no_original_parameters_in_optimizer(self):
        with torch.device("meta"):
            wrapped, _, _ = tiny_bundle(self.tokens, width=960, production=True)
        counts = wrapped.audit()
        self.assertEqual(counts["new_total"], 11561477)
        self.assertEqual(counts["original_trainable"], 0)
        self.assertEqual(counts["lora"], 3256320)
        self.assertEqual(sum(adapters.expected_parameters().values()), 11561477)
        opt = preflight.build_optimizer(wrapped, contract.geometry(272824))
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & wrapped._original_parameter_ids)

    def test_real960_gqa_core_lora_and_every_adapter_branch_backward(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from transformers.models.llama.modeling_llama import create_causal_mask
        cfg = adapters.AdapterConfig()
        config = LlamaConfig(hidden_size=960, intermediate_size=2560, num_hidden_layers=2,
            num_attention_heads=15, num_key_value_heads=5, vocab_size=31, use_cache=False)
        config._attn_implementation = "sdpa"
        lm = LlamaForCausalLM(config).float().eval().requires_grad_(False)
        originals = list(lm.parameters())
        core, coda = lm.model.layers
        for parent, name in adapters.LORA_TARGETS:
            module = getattr(core, parent)
            setattr(module, name, adapters.LoRALinear(getattr(module, name), cfg))
        added = adapters.FrozenAdapters(960, cfg)
        for n, p in added.named_parameters():
            if ".g_" in n or n.endswith(".gate"):
                with torch.no_grad(): p.fill_(.1)
        x = torch.randn(1, 54, 960) * .2
        pos = torch.arange(54)
        mask = create_causal_mask(config=config, input_embeds=x, attention_mask=torch.ones(1,54,dtype=torch.long),
            cache_position=pos, past_key_values=None, position_ids=pos[None])
        kwargs = dict(attention_mask=mask, position_ids=pos[None], past_key_value=None,
                      cache_position=pos, position_embeddings=lm.model.rotary_emb(x, pos[None]))
        kv = added.entry.cross_attention.prepare(added.whisper(torch.randn(1,4,150,384)))
        injected = added.audio_input(x[:, 1:51])
        previous = None
        for i in range(3):
            text = x[:,52:] if i == 0 else added.entry(x[:,52:], previous[:,52:], kv, i-1)
            audio = added.audio(injected, x[:,1:51] if i == 0 else previous[:,1:51], first=i == 0)
            hidden = torch.cat((x[:,:1], audio, x[:,51:52], text), 1)
            if i:
                # Exercise all twelve real-width mixer modules in this compact
                # two-block fixture; the native32 schedule is checked separately.
                for mix in added.mixers:
                    hidden = torch.cat((hidden[:,:52], mix(hidden[:,52:],previous[:,52:],i-1)),1)
            previous = core(hidden, **kwargs)
        result = coda(previous, **kwargs)
        (lm.model.norm(result)*torch.randn_like(result)).mean().backward()
        self.assertEqual(core.self_attn.k_proj.out_features, 320)
        for p in originals: self.assertIsNone(p.grad)
        for n,p in added.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertTrue(torch.isfinite(p.grad).all(), n)
        self.assertGreater(float(added.entry.cross_attention.q_proj.weight.grad.norm()), 0)
        self.assertGreater(float(core.self_attn.k_proj.lora_b.weight.grad.norm()), 0)

    def test_shared_lora_gradients_equal_sum_of_three_independent_core_copies(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        wrapped, batch = self.batch()
        self.open_gates(wrapped)
        lm = wrapped.audio_lm.text_model.model
        dec = lm.model
        ref = copy.deepcopy(dec)
        expanded = [copy.deepcopy(ref.layers[13:25]) for _ in range(3)]
        args = wrapped.prepare_inputs(batch)
        loss = lm(**args).loss
        x, validity, memory = args["inputs_embeds"], args["attention_mask"], args["whisper_memory"]
        pos = torch.arange(x.shape[1])
        mask = create_causal_mask(config=ref.config,input_embeds=x,attention_mask=validity,
            cache_position=pos,past_key_values=None,position_ids=pos[None])
        kw = dict(attention_mask=mask,position_ids=pos[None],past_key_value=None,
                  cache_position=pos,position_embeddings=ref.rotary_emb(x,pos[None]))
        with torch.no_grad():
            h = x
            for layer in ref.layers[:13]: h = layer(h,**kw)
        a = ref.adapters
        kv = a.entry.cross_attention.prepare(a.whisper(memory))
        injected = a.audio_input(x[:,1:51])
        previous = None
        for i in range(3):
            text = h[:,52:] if i == 0 else a.entry(h[:,52:],previous[:,52:],kv,i-1)
            alpha = a.audio_alpha_logit.sigmoid()
            audio = alpha*(h[:,1:51] if i == 0 else a.audio_loop(previous[:,1:51]))+(1-alpha)*injected
            current = torch.cat((h[:,:1],audio,h[:,51:52],text),1)
            for j,layer in enumerate(expanded[i]):
                if i:
                    current = torch.cat((current[:,:52],a.mixers[j](current[:,52:],previous[:,52:],i-1)),1)
                current = layer(current,**kw)
            previous = current
        for layer in ref.layers[25:]: current = layer(current,**kw)
        logits = torch.nn.functional.linear(ref.norm(current),lm.lm_head.weight)
        target = args["labels"][:,1:].reshape(-1)
        independent = torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,34111),target,ignore_index=-100)
        torch.testing.assert_close(loss,independent,rtol=1e-6,atol=1e-6)
        loss.backward(); independent.backward()
        for j,layer in enumerate(dec.layers[13:25]):
            for n,p in layer.named_parameters():
                if p.requires_grad:
                    parts = [dict(copy_[j].named_parameters())[n].grad for copy_ in expanded]
                    torch.testing.assert_close(p.grad,sum(parts),rtol=2e-5,atol=2e-8,msg=f"layer{j}.{n}")
        for n,p in a.named_parameters():
            torch.testing.assert_close(dict(dec.adapters.named_parameters())[n].grad,p.grad,rtol=2e-5,atol=2e-8,msg=n)

    def test_cpu_preflight_sealed_s2_without_audio_decode_and_merged_rejection(self):
        from types import SimpleNamespace
        from samsone_stage1 import common
        f = training_fixture(self.folder/"data",2)
        bundle = tiny_bundle(self.tokens)
        init = self.folder/"initial.ckpt"
        torch.save({"state_dict":bundle[0].state_dict()},init)
        bundle[2]["checkpoint_sha256"] = contract.identity(init)["sha256"]
        args = SimpleNamespace(data_dir=f.output,text_model_dir=str(self.tokens),checkpoint=init,
            whisper_dir=str(common.WHISPER_CONFIG_DIR),index_cache_root=self.folder/"cache",
            output_root=self.folder/"new-output",config_output=self.folder/"admission.json",
            resume_checkpoint=None,loader_workers=2)
        with patch.object(model,"build",return_value=bundle),patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("no decode")):
            result = preflight.prepare(args)
        self.assertEqual(result["trainability"]["original_trainable"],0)
        self.assertEqual(result["contract"]["recipe"]["adamw"]["max_lr"],1e-4)
        from samsone_ac_avqa_training_fixture import training_fixture as merged_fixture
        (self.folder/"merged").mkdir()
        merged = merged_fixture(self.folder/"merged",2)
        with self.assertRaises(ValueError): data.build_index(merged.output,self.tokens,self.folder/"wrong-cache")

    def test_pooling_then_linear_then_norm_and_original_rms_match(self):
        cfg = adapters.AdapterConfig(audio_width=4, memory_tokens=3)
        raw = [torch.arange(2*12*4).reshape(2, 12, 4).float() + i for i in range(4)]
        pooled = adapters.pool_blocks(raw, 3)
        torch.testing.assert_close(pooled[:, 2, 0], raw[2][:, :4].mean(1))
        module = adapters.WhisperMemory(cfg)
        expected = []
        for i in range(4):
            z = torch.nn.functional.linear(pooled[:, i], module.projections[i].weight)
            expected.append(z / torch.sqrt(z.square().mean(-1, keepdim=True)+cfg.norm_eps) * module.norms[i].weight)
        torch.testing.assert_close(module(pooled), torch.stack(expected, 1))
        src, ref = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
        torch.testing.assert_close(adapters.rms_match(src, ref),
            src * ((ref.square().mean(-1, keepdim=True)+1e-6) /
                   (src.square().mean(-1, keepdim=True)+1e-6)).sqrt())

    def test_optimized_attention_matches_literal_query_specific_fusion_outputs_and_all_gradients(self):
        cfg = adapters.AdapterConfig(audio_width=8, attention_width=8, attention_heads=2)
        fast = adapters.AudioCrossAttention(16, cfg).double()
        literal = copy.deepcopy(fast)
        x = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
        z = torch.randn(2, 4, 5, 8, dtype=torch.float64, requires_grad=True)
        xr, zr = x.detach().clone().requires_grad_(), z.detach().clone().requires_grad_()
        actual = fast(x, fast.prepare(z))
        w = torch.sigmoid(literal.depth_selector(xr))
        fused = torch.einsum("bns,bstd->bntd", w, zr)
        q = literal.q_proj(xr).reshape(2, 7, 2, 4).permute(0, 2, 1, 3)
        k = literal.k_proj(fused).reshape(2, 7, 5, 2, 4).permute(0, 3, 1, 2, 4)
        v = literal.v_proj(fused).reshape(2, 7, 5, 2, 4).permute(0, 3, 1, 2, 4)
        prob = ((q.unsqueeze(-2)*k).sum(-1) / 2).softmax(-1)
        expected = literal.o_proj((prob.unsqueeze(-1)*v).sum(-2).permute(0, 2, 1, 3).reshape(2, 7, 8))
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        target = torch.randn_like(actual)
        (actual*target).sum().backward(); (expected*target).sum().backward()
        for a, b in [(x.grad, xr.grad), (z.grad, zr.grad), *[(p.grad, dict(literal.named_parameters())[n].grad)
                for n, p in fast.named_parameters()]]:
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        self.assertFalse(torch.allclose(w.sum(-1), torch.ones_like(w[..., 0])))

    def test_native_eager_sdpa_loss_causality_and_frozen_eval(self):
        reference = None
        for attention in ("eager", "sdpa"):
            # batch() uses a fresh data directory in this test for each backend.
            if attention == "sdpa":
                self.folder = self.folder / "sdpa"; self.folder.mkdir()
            wrapped, batch = self.batch(attention)
            self.open_gates(wrapped)
            wrapped.train()
            probe = model.source_probe(wrapped, batch)
            self.assertEqual(probe["layer_trace"], list(contract.SCHEDULE))
            self.assertEqual(wrapped.audit()["original_trainable"], 0)
            self.assertFalse(wrapped.audio_lm.projector.training)
            loss = wrapped(batch)
            loss.backward()
            model.gradient_audit(wrapped, detailed=True)
            if reference is not None:
                torch.testing.assert_close(loss.detach(), reference, rtol=2e-5, atol=2e-5)
            reference = loss.detach()

    def test_three_audio_entries_sep_isolation_mixers_and_full_bptt(self):
        wrapped, batch = self.batch()
        self.open_gates(wrapped)
        dec = wrapped.audio_lm.text_model.model.model
        a = dec.adapters
        states, entries, projected_inputs, loop_inputs, mixers = [], [], [], [], []
        handles = [dec.layers[12].register_forward_hook(lambda _m, _a, out: states.append(out.detach().clone())),
                   dec.layers[13].register_forward_pre_hook(lambda _m, args: entries.append(args[0].detach().clone())),
                   a.audio_input.register_forward_pre_hook(lambda _m, args: projected_inputs.append(args[0].detach().clone())),
                   a.audio_loop.register_forward_pre_hook(lambda _m, args: loop_inputs.append(args[0].detach().clone()))]
        finals = []
        def save_final(_m, _a, out):
            out.retain_grad(); finals.append(out)
        handles.append(dec.layers[24].register_forward_hook(save_final))
        for mix in a.mixers:
            handles.append(mix.register_forward_pre_hook(lambda _m, args: mixers.append(tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args))))
        try:
            args = wrapped.prepare_inputs(batch)
            loss = wrapped.audio_lm.text_model.model(**args).loss
            loss.backward()
        finally:
            for h in handles: h.remove()
        anchor = states[0]
        self.assertEqual(len(entries), 3)
        self.assertEqual(len(projected_inputs), 1)
        self.assertEqual(len(loop_inputs), 2)
        self.assertEqual(len(mixers), 24)
        torch.testing.assert_close(projected_inputs[0], args["inputs_embeds"][:, 1:51], rtol=0, atol=0)
        alpha = a.audio_alpha_logit.sigmoid()
        injected = a.audio_input(projected_inputs[0])
        for i, entry in enumerate(entries):
            expected_audio = alpha * (anchor[:, 1:51] if i == 0 else a.audio_loop(finals[i-1].detach()[:, 1:51])) + (1-alpha)*injected
            torch.testing.assert_close(entry[:, 1:51], expected_audio)
            torch.testing.assert_close(entry[:, [0, 51]], anchor[:, [0, 51]], rtol=0, atol=0)
            if i:
                torch.testing.assert_close(loop_inputs[i-1], finals[i-1].detach()[:, 1:51], rtol=0, atol=0)
        for index, (text, previous, pass_index) in enumerate(mixers):
            self.assertEqual(text.shape[1], args["inputs_embeds"].shape[1]-52)
            torch.testing.assert_close(previous, finals[index//12].detach()[:, 52:], rtol=0, atol=0)
            self.assertEqual(pass_index, index//12)
        for out in finals:
            self.assertGreater(float(out.grad[:, 1:51].norm()), 0)
            self.assertGreater(float(out.grad[:, 52:].norm()), 0)
        self.assertEqual(dec.last_final_norm_calls, 1)

    def test_zero_init_gradients_then_branches_learn_and_frozen_values_stay_exact(self):
        wrapped, batch = self.batch()
        frozen = model.frozen_digest(wrapped)
        g = contract.geometry(2)
        opt = preflight.build_optimizer(wrapped, g)
        norms = []
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            wrapped(batch).backward()
            norms.append({n: float(p.grad.norm()) for n, p in wrapped.named_parameters() if p.requires_grad})
            model.gradient_audit(wrapped)
            torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            opt.step()
        first, last = norms[0], norms[-1]
        self.assertTrue(all(v == 0 for n, v in first.items() if ".lora_a." in n))
        self.assertTrue(any(v > 0 for n, v in first.items() if ".lora_b." in n))
        self.assertTrue(any(v > 0 for n, v in first.items() if n.endswith(".g_audio")))
        for fragment in (".whisper.projections.", ".cross_attention.q_proj.", ".gate_proj.", ".mixers.", ".lora_a."):
            self.assertTrue(any(v > 0 for n, v in last.items() if fragment in n), fragment)
        self.assertEqual(model.frozen_digest(wrapped), frozen)
        for n, p in wrapped.named_parameters():
            if not model.trainable_name(n): self.assertIsNone(p.grad, n)

    def test_lr_all_steps_decay_groups_and_native_tail_coverage(self):
        g = contract.geometry(272824)
        self.assertEqual((g["world_size"], g["microbatch"], g["accumulation"], g["global_batch_size"]), (4, 2, 8, 64))
        full = [train.update_indices(list(range(64)), 0, rank, g) for rank in range(4)]
        self.assertTrue(all([len(micro) for micro in batches] == [2]*8 for batches in full))
        tail = [train.update_indices(list(range(272824)), 4262, rank, g) for rank in range(4)]
        self.assertTrue(all([len(micro) for micro in batches] == [2]*7 for batches in tail))
        self.assertEqual((g["total_steps"], g["warmup_steps"], g["last_update_rows"]), (12789, 640, 56))
        self.assertEqual(g["checkpoint_steps"], [1066, 2132, 3198, 4263, 5329, 6395,
                                               7461, 8526, 9592, 10658, 11724, 12789])
        self.assertEqual(contract.lr_at(0, g), 5e-6)
        self.assertEqual(contract.lr_at(639, g), 1e-4)
        self.assertEqual(contract.lr_at(12788, g), 5e-6)
        for i in range(g["total_steps"]):
            self.assertEqual(contract.lr_at(i, g, "no_decay"), contract.lr_at(i, g, "other"))
        for count in (1, 7, 8, 17, 56, 64, 65):
            geo = contract.geometry(count)
            observed = [i for u in range(geo["steps_per_epoch"]) for r in range(4)
                        for batch in train.update_indices(list(range(count)), u, r, geo) for i in batch]
            self.assertEqual(sorted(observed), list(range(count)))
        wrapped, _, _ = tiny_bundle(self.tokens)
        opt = preflight.build_optimizer(wrapped, g)
        self.assertEqual([x["weight_decay"] for x in opt.param_groups], [0., .01])
        for name, p in wrapped.named_parameters():
            if p.requires_grad and (p.ndim <= 1 or ".norm" in name or ".g_" in name or name.endswith(".gate")):
                self.assertEqual(model.parameter_group(name), "no_decay", name)

    def test_checkpoint_roundtrip_rejects_old_route_original_change_and_corrupt_optimizer(self):
        wrapped, batch = self.batch()
        g = contract.geometry(2, 1, 1, 1)
        c = {"geometry": g, "recipe": contract.RECIPE}
        opt = preflight.build_optimizer(wrapped, g)
        wrapped(batch).backward(); opt.step()
        for group in opt.param_groups: group["lr"] = contract.lr_at(1, g, group["lr_group"])
        saved = checkpoint.payload(wrapped, opt, c, 1, [checkpoint.rng_state(torch.device("cpu"))], model.frozen_digest(wrapped))
        path = self.folder / "roundtrip.ckpt"
        checkpoint.save(path, saved)
        saved = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint.validate(saved, wrapped, opt, c), 1)
        for change in ({"schema_version": 2}, {"route": "concat_gate"}, {"cursor": [3, 0]}):
            with self.assertRaises(ValueError): checkpoint.validate({**saved, **change}, wrapped, opt, c)
        for change in ({"route": "samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1"},
                       {"audio_read_mode": "shared_then_local"}, {"staging": True}):
            with self.assertRaises(ValueError): checkpoint.validate({**saved, **change}, wrapped, opt, c)
        bad = copy.deepcopy(saved)
        key = next(n for n in bad["state_dict"] if n.endswith(".base.weight"))
        bad["state_dict"][key].add_(1)
        with self.assertRaisesRegex(ValueError, "frozen initialization"):
            checkpoint.validate(bad, wrapped, opt, c)
        bad = copy.deepcopy(saved)
        next(iter(bad["optimizer"]["state"].values()))["exp_avg"].flatten()[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "optimizer moment"):
            checkpoint.validate(bad, wrapped, opt, c)

    def test_whisper_hooks_removed_on_failure_and_unfreeze_is_rejected(self):
        wrapped, batch = self.batch()
        enc = wrapped.audio_lm.audio_encoder.encoder.encoder
        with patch.object(wrapped.audio_lm.projector, "forward", side_effect=RuntimeError("fixture error")):
            with self.assertRaisesRegex(RuntimeError, "fixture error"): wrapped(batch)
        self.assertTrue(all(not layer._forward_hooks for layer in enc.layers))
        wrapped.audio_lm.text_model.model.model.layers[0].input_layernorm.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "trainability"): wrapped.audit()

    def test_direct_reader_uses_original_paths_and_rejects_modified_or_missing_audio(self):
        from samsone_stage1 import audio
        from samsone_s2_data_prepare.audio import AudioAuditor
        f = training_fixture(self.folder / "data", 2)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        records = data.Records(index); self.addCleanup(records.close)
        _, instance, _ = tiny_bundle(self.tokens)
        dataset = data.AudioDataset(records, instance)
        original = audio.load_audio
        seen = []
        def record(path, **kwargs):
            seen.append(Path(path).resolve())
            return original(path, **kwargs)
        with patch.object(audio, "load_audio", side_effect=record):
            for i in range(len(records)): dataset[i]
        self.assertEqual(seen, [Path(records[i]["path"]).resolve() for i in range(len(records))])
        self.assertFalse(hasattr(dataset, "stage_root"))
        self.assertFalse(hasattr(dataset, "local"))
        source = Path(records[0]["path"])
        content = source.read_bytes()
        source.write_bytes(content + b"x")
        with patch.object(audio, "load_audio", side_effect=AssertionError("must reject before decode")):
            with self.assertRaisesRegex(RuntimeError, "sample_key=.*row=0.*path=.*retained audio identity"):
                dataset[0]
        source.unlink()
        with self.assertRaisesRegex(RuntimeError, "sample_key=.*row=0.*path="): dataset[0]

    def test_direct_decode_detects_same_mount_replacement_during_read(self):
        from samsone_s2_data_prepare.audio import AudioAuditor
        f = training_fixture(self.folder / "data", 2)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        records = data.Records(index); self.addCleanup(records.close)
        _, instance, _ = tiny_bundle(self.tokens)
        dataset = data.AudioDataset(records, instance)
        stat = AudioAuditor.stat
        calls = [0]
        def replaced(path):
            resolved, stamp = stat(path)
            calls[0] += 1
            return resolved, dict(stamp, inode=stamp["inode"] + (calls[0] > 1))
        with patch.object(AudioAuditor, "stat", side_effect=replaced):
            with self.assertRaisesRegex(RuntimeError, "changed during direct read"): dataset[0]

    def test_cli_rejects_staging_and_wrong_geometry_before_cuda(self):
        c = {"audio_read_mode": "shared_direct", "contract": {"audio_read_mode": "shared_direct",
             "geometry": contract.geometry(65)}}
        train.validate_read_mode(c)
        for key in ("stage_root", "stage_token", "stage_workers"):
            with self.assertRaisesRegex(ValueError, "no staging"):
                train.validate_read_mode({**c, key: "unused"})
        with self.assertRaises(ValueError): train.validate_read_mode({**c, "audio_read_mode": "local"})
        with patch.object(sys, "argv", ["train", "--config", "fixture"]), \
             patch.object(train, "load_sealed", return_value={**c, "contract": {**c["contract"],
                "geometry": contract.geometry(65, 8, 2, 4)}}), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("must reject before CUDA")):
            with self.assertRaisesRegex(ValueError, "4-GPU/micro2/GA8"): train.main()
        from contextlib import redirect_stderr
        import io
        errors = io.StringIO()
        with redirect_stderr(errors):
            with self.assertRaises(SystemExit):
                preflight.options().parse_args(["--output-root", "out", "--index-cache-root", "cache",
                                               "--config-output", "config", "--stage-workers", "2"])
        self.assertIn("unrecognized arguments: --stage-workers", errors.getvalue())
        package = contract.PACKAGE
        self.assertFalse((package / "staging.py").exists())
        source = (package / "train.py").read_text() + (package / "run.sh").read_text() + (package / "data.py").read_text()
        for forbidden in ("Stager", "/dev/shm", "copyfile", "rmtree", "AUDIO_READ_SWITCH"):
            self.assertNotIn(forbidden, source)

    def test_real_four_rank_production_geometry_direct_read_and_resume(self):
        f = training_fixture(self.folder / "data", 65)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        seal = data.verify_index(index)
        # Explicit CPU geometry includes a final window with an empty rank.
        # Match the production 4 ranks/micro2/GA8/GBS64 including an empty-rank tail.
        g = contract.geometry(65)
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["dataset_seal"], "audio_read_mode": "shared_direct"}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(f.output),
                  "text_model_dir": str(self.tokens), "output_root": str(self.folder / "continuous"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "audio_read_mode": "shared_direct"}
        def launch(value, stop=None):
            path = self.folder / "worker.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0",
                   "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": "4",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, streams = [], []
            try:
                for rank in range(4):
                    log = self.folder / f"worker_{time.time_ns()}_{rank}.log"
                    stream = log.open("wb"); streams.append((stream, log))
                    command = [sys.executable, "-B", str(ROOT / "tests/samsone356m_frozen_adapter_direct_4gpu_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)},
                                                      stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, streams):
                    self.assertEqual(process.wait(timeout=360), 0, log.read_text(encoding="utf-8", errors="replace")[-18000:])
                    self.assertIn("DIRECT_READ_WITHOUT_COPY_PASS", log.read_text(encoding="utf-8", errors="replace"))
            finally:
                for p in processes:
                    if p.poll() is None: p.kill()
                    p.wait()
                for stream, _ in streams: stream.close()
        def final(value):
            root = Path(value["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["total_training_rows"], 195)
            self.assertEqual(report["audio_read_mode"], "shared_direct")
            self.assertIs(report["staging"], False)
            metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["audio_read_mode"] == "shared_direct" and row["staging"] is False for row in metrics))
            self.assertEqual(json.loads((root / "config_audit.json").read_text())["audio_read_mode"], "shared_direct")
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
            self.assertEqual(len(actual["random_state_by_rank"]), 4)
            for left, right in zip(expected["random_state_by_rank"], actual["random_state_by_rank"]):
                self.assertEqual(left["python"], right["python"])
                self.assertTrue(torch.equal(left["torch"], right["torch"]))
                self.assertTrue(torch.equal(left["numpy"][1], right["numpy"][1]))
                self.assertEqual(left["numpy"][:1]+left["numpy"][2:], right["numpy"][:1]+right["numpy"][2:])
            LAST_RESUME_COMPARISONS.append(stats)
            print(json.dumps(stats), flush=True)

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 no_autocast", preview.stdout)
        self.assertIn("gpus=4", preview.stdout)
        self.assertIn("audio_read_mode=shared_direct staging=false", preview.stdout)
        for setting in ("GBS64 micro2 GA8", "max_lr1e-4 min_lr5e-6", "original_parameters_FROZEN", "samsone_356m_model_bf16.ckpt"):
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
        self.assertEqual(submitted[submitted.index("-g")+1], "4")
        self.assertEqual(submitted[submitted.index("-p")+1], "pdgpu-3090")
        self.assertEqual(submitted[submitted.index("-c")+1], "32")
        self.assertEqual(submitted[submitted.index("-m")+1], "128G")
        self.assertEqual(submitted[submitted.index("-n")+1], "1")
        self.assertIn("data with spaces", cpu.read_text().splitlines())
        self.assertIn("CUDA=", cpu.read_text().splitlines())
        vc.unlink()
        self.assertNotEqual(call(fail="7").returncode, 0)
        self.assertFalse(vc.exists())
        self.assertEqual(call("--stage-workers", "2").returncode, 2)
        self.assertFalse(vc.exists())

    def test_gpu_bash_four_ranks_failure_has_no_staging_or_cleanup(self):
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
        self.assertIn("--nproc_per_node=4", calls)
        self.assertIn("samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.train", calls)
        self.assertNotIn("--cleanup", calls)
        self.assertNotIn("--stage-root", calls)
        self.assertNotIn("--stage-token", calls)
        self.assertFalse(any("staging" in line or "/dev/shm" in line for line in calls))

