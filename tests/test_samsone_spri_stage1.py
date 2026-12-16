"""Native30 SPRI, full-v4 supervision, context, staging and real DDP resume."""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout, ExitStack
import builtins
import copy
import io
import json
import math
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code/RSmol"), str(ROOT/"tests")]
from samsone_stage1 import common
common.vendor()
import torch
from torch import nn
from samsone_spri_stage1 import contract, data, model, optimization, checkpoint, initialization, moe, staging, train
from test_samsone_s2_full_finetune import tiny_bundle as dense_bundle, tokenizer_files
from test_samsone_spri_stage1_data_prepare import Fixture, audiomcq
from samsone_spri_stage1_manifest_filter.filter import build as filter_manifest
from samsone_spri_stage1_manifest_merge.merge import build as merge_manifest


def tiny_bundle(text_dir):
    old, instance, audit = dense_bundle(text_dir)
    conversion = moe.replace_ffns(instance.model)
    wrapped = model.TrainingModel(instance.model)
    return wrapped, instance, dict(audit, conversion=conversion)


def fixture(folder, rows=7, full_answer=None, missing_stat=False):
    f = Fixture(folder)
    import numpy as np
    import soundfile as sf
    sf.write(f.audio, np.linspace(-.2, .2, 800, dtype="float32"), 8000, subtype="PCM_16")
    f.rows = [f.rows[i] for i in (0, 1, 3, 4, 6, 8, 5)]
    if full_answer is not None:
        f.rows[5]["answer"] = full_answer
    if missing_stat:
        f.rows[2]["filepath1_original"] = "AudioCapsLarger/train/new-open.wav"
        f.new_audio = f.folder/"new-open.wav"
        with f.audit.open("a", encoding="utf-8") as handle:
            handle.write("filepath1_original\tAudioCapsLarger/train/new-open.wav\texists\t"+str(f.new_audio.resolve())+"\n")
    for i in range(rows-6):
        r = audiomcq(weak=bool(i % 2))
        choice = "a quiet train moving along the railway" if i % 2 else "train"
        r.update(id=f"extra-{i}", input=f"What is heard in recording {i}? a) Car b) {choice} c) bird d) rain",
                 choices=["Car", choice, "bird", "rain"], answer="b) "+choice)
        f.rows.append(r)
    f.save()
    f.run()
    f.v3 = f.folder/"v3"
    f.filtered = f.folder/"v4"
    with redirect_stdout(io.StringIO()):
        filter_manifest(f.output, f.v3, expected_input_rows=rows-2, expected_removed_rows=1)
        merge_manifest(f.output, f.v3, f.filtered, expected_input_rows=rows+1,
                       expected_base_rows=rows-3, expected_excluded_reasonaqa=1)
    return f


class LocalDDP:
    """Explicit single-process wrapper; real reducer is exercised by worker tests."""
    def __init__(self, module): self.module = module
    def __call__(self, *args, **kwargs): return self.module(*args, **kwargs)
    def no_sync(self): return nullcontext()


def collective(_label, fn): return fn()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone-spri-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.text = self.folder/"tokenizer"
        self.tokenizer = tokenizer_files(self.text)
        from transformers import LlamaConfig
        LlamaConfig(max_position_embeddings=2048).save_pretrained(self.text)

    def batch_fixture(self, rows=7):
        f = fixture(self.folder, rows)
        index = data.build_index(f.filtered, self.text, self.folder/"cache")
        records = data.Records(index)
        self.addCleanup(records.close)
        bundle = tiny_bundle(self.text)
        dataset = data.AudioDataset(records, bundle[1])
        return f, index, bundle, dataset

    def test_production_schedule_all_endpoints_and_tail(self):
        g = contract.geometry(1477384)
        self.assertEqual((g["total_steps"], g["warmup_steps"], g["phase_a_updates"], g["last_update_rows"]), (11543, 578, 1154, 8))
        for role, peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0, g, role), 1e-6)
            self.assertAlmostEqual(contract.lr_at(11542, g, role), peak*.1)
            if role != "routed_gate_up": self.assertEqual(contract.lr_at(577, g, role), peak)
        self.assertEqual(contract.lr_at(1154, g, "routed_gate_up"), 1e-6)
        end = contract.global_lr(1354, g, 4e-5)
        self.assertEqual(contract.lr_at(1353, g, "routed_gate_up"), end)
        values = [contract.lr_at(i, g, "routed_gate_up") for i in range(1154, 1354)]
        self.assertTrue(all(abs((b-a)-(values[1]-values[0])) < 1e-16 for a, b in zip(values, values[1:])))
        order = train.epoch_order(1477384, 0)
        self.assertEqual([sum(map(len, train.update_indices(order, 11542, r, g))) for r in range(8)], [1]*8)
        for n in (1,7,8,31,32,33,127,128,129):
            gg = contract.geometry(n)
            plan = [x for u in range(gg["total_steps"]) for r in range(8) for ids in train.update_indices(list(range(n)), u, r, gg) for x in ids]
            self.assertEqual(sorted(plan), list(range(n)))

    def test_svd_residual_exact_dense_copies_and_seed(self):
        from transformers.models.llama.modeling_llama import LlamaMLP
        from transformers import LlamaConfig
        dense = LlamaMLP(LlamaConfig(hidden_size=16, intermediate_size=32))
        converted = moe.SPRIMoE(dense, 5)
        other = moe.SPRIMoE(dense, 5)
        for name, p in dense.state_dict().items():
            self.assertTrue(torch.equal(p, converted.shared_experts.state_dict()[name]))
        for expert in converted.experts:
            self.assertTrue(torch.equal(expert.gate_proj.weight, dense.gate_proj.weight))
            self.assertTrue(torch.equal(expert.up_proj.weight, dense.up_proj.weight))
        for a, b in zip(converted.parameters(), other.parameters()): self.assertTrue(torch.equal(a,b))
        for report in converted.initialization_report:
            self.assertAlmostEqual(report["scaled_residual_fro"], float(dense.down_proj.weight.norm())*.001, places=8)
        self.assertFalse(torch.equal(converted.experts[0].down_proj.weight, converted.experts[1].down_proj.weight))

    def test_router_mask_losses_dispatch_and_unused_expert_gradients(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaMLP
        m = moe.SPRIMoE(LlamaMLP(LlamaConfig(hidden_size=8, intermediate_size=16)), 5)
        with torch.no_grad():
            m.router.weight.copy_(torch.tensor([[1.]*8,[2.]*8,[-1.]*8,[-2.]*8]))
        x = torch.ones(2,5,8, requires_grad=True)
        mask = torch.tensor([[1,1,0,0,0],[1,1,1,0,0]], dtype=torch.bool)
        m.valid_mask = mask
        out = m(x)
        logits = m.router(x[mask]); p = logits.softmax(-1); w, top = p.topk(2, dim=-1, sorted=False); w = w/w.sum(-1,keepdim=True)
        count = torch.bincount(top.flatten(),minlength=4)
        torch.testing.assert_close(m.last["lb"], 4*((count.float()/10)*p.mean(0)).sum())
        torch.testing.assert_close(m.last["z"], logits.logsumexp(-1).square().mean())
        self.assertEqual(m.last["counts"].sum().item(),10)
        expected = m.shared_experts(x).clone()
        for i, pos in enumerate(mask.nonzero()):
            for slot in range(2): expected[pos[0],pos[1]] += m.experts[top[i,slot]](x[pos[0],pos[1]])*w[i,slot]
        torch.testing.assert_close(out, expected)
        (out.sum()+.01*m.last["lb"]+.0001*m.last["z"]).backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))
        self.assertTrue(all(p.grad.count_nonzero() == 0 for expert in m.experts[2:] for p in expert.parameters()))
        m.zero_grad(set_to_none=True); m.valid_mask = torch.zeros_like(mask)
        (m(x).sum()*0).backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))
        self.assertEqual(int(m.last["tokens"]),0)

    def test_native30_zero_residual_matches_dense_and_probes_mask_eos(self):
        _, _, bundle, dataset = self.batch_fixture()
        wrapped, instance, _ = bundle
        batch = data.collate([dataset[0],dataset[1]], self.tokenizer)
        baseline, _, _ = dense_bundle(self.text)
        # Shared copies are original; initial router RNG does not alter backbone.
        with torch.no_grad():
            for m in wrapped.moes:
                for expert in m.experts: expert.down_proj.weight.zero_()
        baseline.eval(); wrapped.eval()
        with torch.no_grad():
            a, _ = baseline.audio_lm(**batch, max_tokens=None)
            b, _ = wrapped.audio_lm(**batch, max_tokens=None)
        torch.testing.assert_close(a.logits,b.logits,rtol=0,atol=0)
        self.assertEqual([i for i,l in enumerate(wrapped.audio_lm.text_model.model.model.layers) if isinstance(l.mlp,moe.SPRIMoE)],list(range(5,25)))
        probe = model.source_probe(wrapped,batch)
        self.assertEqual(probe["native_labels_eos_sep"],"PASS")
        self.assertTrue(all(m.p == 0 for m in wrapped.modules() if isinstance(m,nn.Dropout)))
        wrapped.train(); self.assertFalse(any(m.training for m in wrapped.audio_lm.audio_encoder.modules()))

    def test_fp32_probe_accepts_reported_drift_and_rejects_nonfinite_or_large_error(self):
        expected = torch.tensor([0., -1e-8, 100.], dtype=torch.float32)
        actual = expected+torch.tensor([3.266334533691406e-5, -3e-5, .005])
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        report=model._probe_logits_close(actual, expected, check="reported_fp32_drift")
        self.assertEqual(report["compared_logits"],3)
        self.assertGreater(report["max_absolute_error"],0)
        self.assertLessEqual(report["max_tolerance_fraction"],1)
        with self.assertRaisesRegex(AssertionError,"future_perturbation"):
            model._probe_logits_close(torch.tensor([1e-3]),torch.tensor([0.]),check="future_perturbation")
        for value in (float("nan"),float("inf"),float("-inf")):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,"nonfinite logits"):
                model._probe_logits_close(torch.tensor([value]),torch.tensor([value]),check="nonfinite")

    def test_native_source_probe_accepts_tiny_future_drift_and_rejects_material_change(self):
        _,_,bundle,dataset=self.batch_fixture()
        wrapped=bundle[0];wrapped.eval()
        batch=data.collate([dataset[0]],self.tokenizer)
        lm=wrapped.audio_lm.text_model.model
        for delta in (3.266334533691406e-5,.01):
            with self.subTest(delta=delta):
                calls=[]
                def perturb_future(_m,_args,output):
                    calls.append(1)
                    # First native training forward, whole, prefix, then future.
                    if len(calls)==4:
                        output.logits=output.logits.clone()
                        output.logits[:,0,0]+=delta
                handle=lm.register_forward_hook(perturb_future)
                try:
                    if delta<1e-4:
                        report=model.source_probe(wrapped,batch)
                        comparison=report["logit_comparisons"][0]["future_perturbation"]
                        self.assertEqual(report["prefix_logits_and_future_causality"],"PASS")
                        self.assertGreater(comparison["max_absolute_error"],3e-5)
                        self.assertLessEqual(comparison["max_tolerance_fraction"],1)
                        self.assertEqual(comparison["rtol"],1e-4)
                        self.assertEqual(comparison["atol"],1e-4)
                    else:
                        with self.assertRaisesRegex(AssertionError,"future_perturbation"):
                            model.source_probe(wrapped,batch)
                    self.assertEqual(len(calls),4)
                finally:handle.remove()

    def test_source_probe_still_rejects_first_token_argmax_change_within_tolerance(self):
        _,_,bundle,dataset=self.batch_fixture()
        wrapped=bundle[0];wrapped.eval()
        batch=data.collate([dataset[0]],self.tokenizer)
        calls=[]
        start=52+int((batch["response_mask_batch"][0]==0).sum())
        def swap_near_tie(_m,_args,output):
            calls.append(1)
            if len(calls) in (2,3):
                index=start-1 if len(calls)==2 else -1
                output.logits=output.logits.clone()
                output.logits[:,index,:]=-1.
                output.logits[:,index,:2]=1.
                if len(calls)==3:output.logits[:,index,1]+=5e-5
        handle=wrapped.audio_lm.text_model.model.register_forward_hook(swap_near_tie)
        try:
            with self.assertRaisesRegex(ValueError,"first-token argmax mismatch"):
                model.source_probe(wrapped,batch)
        finally:handle.remove()

    def test_v4_token_index_matches_audit_no_audio_decode_and_tamper(self):
        f = fixture(self.folder)
        with patch("samsone_stage1.audio.load_audio", side_effect=AssertionError("index cannot decode")):
            index = data.build_index(f.filtered,self.text,self.folder/"cache")
            self.assertEqual(data.build_index(f.filtered,self.text,self.folder/"cache"),index)
        seal = data.verify_index(index)
        self.assertEqual(seal["rows"],7)
        self.assertIn("longest_row",seal)
        with (index/"records.jsonl").open("ab") as h: h.write(b"damage")
        with self.assertRaisesRegex(ValueError,"artifact changed"): data.verify_index(index)

    def test_full_cot_open_caption_and_long_native_forward_without_500_cap(self):
        answer = "b) train, because " + "The TRAIN moves across the track with a rhythmic sound. "*65
        f = fixture(self.folder, full_answer=answer)
        index = data.build_index(f.filtered, self.text, self.folder/"cache")
        records = data.Records(index); self.addCleanup(records.close)
        rows = [json.loads(line) for line in (f.filtered/"train.jsonl").read_text().splitlines()]
        self.assertEqual(set(data.verify_index(index)["view_counts"]),set(contract.EXPECTED_VIEWS))
        native_text = data.text_dataset(self.tokenizer)
        for row, item in zip(rows, (records[i] for i in range(len(records)))):
            data.verify_text_audit(row, item)
            expected = data.encode_record(row, native_text)
            self.assertEqual(item["post"], expected["post"])
            self.assertEqual(item["response"], expected["response"])
            self.assertEqual(item["post"][-1],0)
        self.assertEqual(rows[5]["answer"],answer)
        self.assertNotIn("text_audit", rows[5])
        self.assertEqual([row["view"] for row in rows[2:4]],["reasonaqa_open_qa","reasonaqa_caption"])
        self.assertGreater(52+len(records[5]["post"]),500)
        wrapped, instance, _ = tiny_bundle(self.text)
        dataset = data.AudioDataset(records, instance)
        batch = data.collate([dataset[5],dataset[4]], self.tokenizer)
        captured = {}
        def hook(_m, _a, kwargs):
            captured["labels"] = kwargs["labels"].detach().clone()
            captured["mask"] = kwargs["attention_mask"].detach().clone()
        handle = wrapped.audio_lm.text_model.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.no_grad(): parts = wrapped(batch)
        finally: handle.remove()
        self.assertEqual(captured["labels"].shape[1],52+len(records[5]["post"]))
        self.assertEqual(int(parts["answer_tokens"]),sum(records[i]["response"].count(1) for i in (5,4)))
        self.assertTrue(captured["labels"][~captured["mask"].bool()].eq(-100).all())
        self.assertEqual(int(parts["tokens"][0]),sum(52+len(records[i]["post"]) for i in (5,4)))
        train._verify_context(wrapped,{"context_limit":2048},records)
        with self.assertRaisesRegex(ValueError,"context mismatch"):
            train._verify_context(wrapped,{"context_limit":500},records)
        wrapped.context_limit=500
        with self.assertRaisesRegex(ValueError,"truncation forbidden"):wrapped(batch)

    def test_native_context_overflow_fails_with_sample_and_preserves_manifest(self):
        f=fixture(self.folder,full_answer="b) train, because "+"train "*2100)
        before=(f.filtered/"train.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError,"no truncation permitted: s1:audiomcq:5"):
            data.build_index(f.filtered,self.text,self.folder/"cache")
        self.assertEqual(before,(f.filtered/"train.jsonl").read_bytes())
        self.assertFalse(list((self.folder/"cache").glob("*/index.json")))

    def test_v4_standalone_index_no_audio_open_stat_or_parent_dependency(self):
        f=fixture(self.folder,missing_stat=True)
        for p in (f.source,f.audit,f.audio):p.unlink()
        f.output.rename(self.folder/"v2-moved")
        f.v3.rename(self.folder/"v3-moved")
        targets={os.path.normcase(os.path.abspath(p)) for p in (f.audio,f.new_audio)}
        def guard(fn):
            def call(path,*args,**kwargs):
                if not isinstance(path,int) and os.path.normcase(os.path.abspath(path)) in targets:
                    raise AssertionError("CPU index accessed original audio: "+str(path))
                return fn(path,*args,**kwargs)
            return call
        with patch("builtins.open",guard(builtins.open)),patch("io.open",guard(io.open)),patch("os.open",guard(os.open)),patch.object(Path,"stat",guard(Path.stat)):
            index=data.build_index(f.filtered,self.text,self.folder/"cache")
            self.assertEqual(data.build_index(f.filtered,self.text,self.folder/"cache"),index)
        seal=data.verify_index(index)
        self.assertEqual(seal["staging"]["unknown_size_files"],1)
        self.assertIsNone(seal["staging"]["total_audio_bytes"])
        records=data.Records(index);self.addCleanup(records.close)
        self.assertIsNone(records[2]["stat"])

    def test_v4_rejects_resealed_cot_replaced_with_direct_target(self):
        from test_samsone_spri_stage1_manifest_filter import reseal
        f=fixture(self.folder)
        path=f.filtered/"train.jsonl"
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[5]["answer"]="b) train"
        path.write_text("".join(json.dumps(row)+"\n" for row in rows))
        reseal(f.filtered)
        with self.assertRaisesRegex(ValueError,"full original answer"):
            data.build_index(f.filtered,self.text,self.folder/"cache")

    def test_global_token_ce_micro_aux_gradient_ratio_freeze_and_clip(self):
        _, _, bundle, dataset = self.batch_fixture()
        wrapped = bundle[0]
        batches = [data.collate([dataset[0]],self.tokenizer),data.collate([dataset[5],dataset[6]],self.tokenizer)]
        reference = tiny_bundle(self.text)[0]
        a,b = [reference(x) for x in batches]
        ce = (a["ce_sum"]+b["ce_sum"])/(a["answer_tokens"]+b["answer_tokens"])
        aux = .01*(a["lb"]+b["lb"])/2+.0001*(a["z"]+b["z"])/2
        params = [(n,p) for n,p in reference.named_parameters() if model.active_parameter(n,p,False)]
        cg = torch.autograd.grad(ce,[p for n,p in params],retain_graph=True,allow_unused=True)
        ag = torch.autograd.grad(aux,[p for n,p in params],retain_graph=True,allow_unused=True)
        expected_ratios={}
        for group in ("all_active","router"):
            pairs=[(c,a) for (n,p),c,a in zip(params,cg,ag) if group=="all_active" or model.parameter_role(n,p)=="router"]
            cn=math.sqrt(sum(float(c.double().square().sum()) for c,a in pairs if c is not None))
            an=math.sqrt(sum(float(a.double().square().sum()) for c,a in pairs if a is not None))
            expected_ratios[group]=an/(cn+1e-12)
        (ce+aux).backward()
        g=contract.geometry(12800)
        refopt=optimization.build_optimizer(reference,g)
        for n,p in reference.named_parameters():
            if p.requires_grad and model.parameter_role(n,p)=="routed_gate_up": p.grad=None
        norm=float(torch.nn.utils.clip_grad_norm_([p for n,p in reference.named_parameters() if model.active_parameter(n,p,False)],1.))
        refopt.step()
        opt=optimization.build_optimizer(wrapped,g)
        before={n:p.detach().clone() for n,p in wrapped.named_parameters() if p.requires_grad and model.parameter_role(n,p)=="routed_gate_up"}
        with patch.object(optimization.dist,"get_world_size",return_value=1),patch.object(optimization.dist,"get_rank",return_value=0),patch.object(optimization.dist,"all_reduce"):
            metrics,audit=optimization.optimizer_update(LocalDDP(wrapped),batches,[True,True],opt,torch.device("cpu"),g,0,collective,diagnose=True)
            self.assertAlmostEqual(metrics["ce"],float(ce),places=5)
            self.assertEqual(metrics["lb_coefficient"],.01)
            self.assertEqual(metrics["z_coefficient"],.0001)
            self.assertAlmostEqual(metrics["loss"],metrics["ce"]+.01*metrics["lb_mean20"]+.0001*metrics["z_mean20"],places=10)
            self.assertAlmostEqual(audit["l2"],norm,places=4)
            self.assertLessEqual(audit["after_clip_l2"],1.000001)
            for key,value in expected_ratios.items(): self.assertAlmostEqual(audit["gradient_ratio"][key]["aux_over_ce"],value,delta=2e-5)
            for n,p in wrapped.named_parameters():
                if n in before:
                    self.assertTrue(torch.equal(p,before[n])); self.assertNotIn(p,opt.state)
                torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=1e-5,atol=1e-7)
            optimization.set_lrs(opt,g["phase_a_updates"],g)
            optimization.optimizer_update(LocalDDP(wrapped),batches,[True,True],opt,torch.device("cpu"),g,g["phase_a_updates"],collective)
        self.assertTrue(any(not torch.equal(p,before[n]) for n,p in wrapped.named_parameters() if n in before))
        self.assertTrue(all(float(opt.state[p]["step"])==1 for n,p in wrapped.named_parameters() if n in before))

    def test_single_cpu_initialization_artifact_strict_reuse_and_corruption(self):
        from transformers import LlamaConfig
        LlamaConfig().save_pretrained(self.text)
        source=self.folder/"released.ckpt"
        dense,_,_=dense_bundle(self.text)
        torch.save({"state_dict":dense.state_dict()},source)
        args=SimpleNamespace(checkpoint=source,text_model_dir=str(self.text),whisper_dir=str(common.WHISPER_CONFIG_DIR))
        def constructor(_):
            _,instance,audit=dense_bundle(self.text)
            return instance,dict(audit,checkpoint_sha256=contract.identity(source)["sha256"])
        with patch.object(initialization,"_native",side_effect=constructor):
            seal,path=initialization.ensure_artifact(args,self.folder/"initial-cache")
            with patch.object(initialization,"_native",side_effect=AssertionError("no repeated SVD")):
                self.assertEqual(initialization.ensure_artifact(args,self.folder/"initial-cache")[1],path)
            args.moe_initialization=str(path)
            restored,_,_=initialization.load_model(args,torch.device("cpu"))
        self.assertEqual(len(restored.moes),20)
        self.assertEqual(len(seal["conversion"]),20)
        with (path/"model.pt").open("ab") as h: h.write(b"damage")
        with self.assertRaisesRegex(ValueError,"artifact changed"): initialization.verify_artifact(path)

    def test_production576_1536_30layer_meta_inventory(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone.models.projectors import NonLinearProjector
        _,instance,_=dense_bundle(self.text)
        with torch.device("meta"):
            lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,
                num_attention_heads=9,num_key_value_heads=3,vocab_size=34111,tie_word_embeddings=True))
            instance.model.text_model.model=lm
            instance.model.text_model.embedding_layer=lm.get_input_embeddings()
            instance.model.projector=NonLinearProjector(384,576)
            instance.model.sep_token=nn.Parameter(torch.zeros(576))
            moe.replace_ffns(instance.model,initialize=False)
            wrapped=model.TrainingModel(instance.model)
        counts={role:0 for role in contract.PEAKS}
        for name,p in wrapped.named_parameters():
            if p.requires_grad:counts[model.parameter_role(name,p)]+=p.numel()
        self.assertEqual(counts["routed_down"],20*4*576*1536)
        self.assertEqual(counts["routed_gate_up"],20*4*2*576*1536)
        self.assertEqual(counts["router"],20*4*576)
        self.assertEqual(len(wrapped.moes),20)

    def test_checkpoint_rejects_early_gate_update_moments_and_lr_tampering(self):
        _,_,bundle,dataset=self.batch_fixture()
        wrapped=bundle[0];g=contract.geometry(1280);opt=optimization.build_optimizer(wrapped,g)
        batch=data.collate([dataset[0]],self.tokenizer)
        with patch.object(optimization.dist,"get_world_size",return_value=1),patch.object(optimization.dist,"get_rank",return_value=0),patch.object(optimization.dist,"all_reduce"):
            optimization.optimizer_update(LocalDDP(wrapped),[batch],[True],opt,torch.device("cpu"),g,0,collective)
        optimization.set_lrs(opt,1,g)
        c={"geometry":g}
        value=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device("cpu")) for _ in range(8)],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(value,wrapped,opt,c),1)
        def mutate_lr(x):x["optimizer"]["param_groups"][0].update(lr=.1)
        def mutate_early_moment(x):
            gu=next(gr for gr in x["optimizer"]["param_groups"] if gr["role"]=="routed_gate_up")
            x["optimizer"]["state"][gu["params"][0]]={"step":torch.tensor(1.)}
        def mutate_early_weight(x):
            name=next(n for n,p in wrapped.named_parameters() if p.requires_grad and model.parameter_role(n,p)=="routed_gate_up")
            x["state_dict"][name]=x["state_dict"][name].clone()+.01
        for change in (mutate_lr,mutate_early_moment,mutate_early_weight,lambda x:x.update(schema_version=1),lambda x:x.update(schema_version=41),lambda x:x.update(stage="A")):
            broken=copy.deepcopy(value);change(broken)
            with self.assertRaises(ValueError):checkpoint.validate(broken,wrapped,opt,c)

    def test_phase_smoke_restores_state_rng_and_does_not_consume_formal_updates(self):
        from samsone_spri_stage1.smoke import node_smoke
        _,_,bundle,dataset=self.batch_fixture()
        wrapped=bundle[0];g=contract.geometry(40,1,2,2)
        before={n:p.clone() for n,p in wrapped.state_dict().items()}
        rng=checkpoint.rng_state(torch.device("cpu"))
        with patch.object(optimization.dist,"get_world_size",return_value=1),patch.object(optimization.dist,"get_rank",return_value=0),patch.object(optimization.dist,"all_reduce"):
            report=node_smoke(LocalDDP(wrapped),dataset,self.tokenizer,g,torch.device("cpu"),collective)
        self.assertEqual(report["formal_updates_consumed"],0)
        self.assertTrue(all(torch.equal(p,before[n]) for n,p in wrapped.state_dict().items()))
        self.assertTrue(torch.equal(torch.get_rng_state(),rng["torch"]))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters()))

    def test_inherited_staging_raw_copy_capacity_and_owner(self):
        f,index,_,_=self.batch_fixture()
        records=data.Records(index);self.addCleanup(records.close)
        root=self.folder/"stage"
        with patch.object(staging,"validate_root",side_effect=lambda p:Path(p)),patch.object(staging,"remaining_memory",return_value=None),patch.object(staging.shutil,"disk_usage",return_value=SimpleNamespace(free=2**50)):
            stager=staging.Stager(records,root,"owner",2)
            try:
                stager.thread.join();self.assertIsNone(stager.error);self.assertTrue(stager.complete)
                self.assertEqual(f.audio.read_bytes(),(root/staging.local_name(str(f.audio.resolve()))).read_bytes())
                with self.assertRaises(ValueError):staging.cleanup(root,"wrong")
            finally:stager.close()
            staging.cleanup(root,"owner")
            with patch.object(staging,"remaining_memory",return_value=0):
                with self.assertRaisesRegex(RuntimeError,"capacity"):staging.Stager(records,root,"small",2)
                staging.cleanup(root,"small")

    def test_missing_v4_stats_resolved_during_staging_only_and_capacity_guard(self):
        f=fixture(self.folder,missing_stat=True)
        index=data.build_index(f.filtered,self.text,self.folder/"cache")
        self.assertFalse(f.new_audio.exists())
        f.new_audio.write_bytes(f.audio.read_bytes())
        records=data.Records(index);self.addCleanup(records.close)
        root=self.folder/"stage"
        original=staging.AudioAuditor.stat
        calls=[]
        def measure(path):
            calls.append(str(path));return original(path)
        with patch.object(staging,"validate_root",side_effect=lambda p:Path(p)),patch.object(staging,"remaining_memory",return_value=None),patch.object(staging.shutil,"disk_usage",return_value=SimpleNamespace(free=2**50)),patch.object(staging.AudioAuditor,"stat",side_effect=measure):
            stager=staging.Stager(records,root,"owner",2)
            try:
                stager.thread.join();self.assertIsNone(stager.error)
                plan=json.loads((root/"staging_plan.json").read_text())
                self.assertEqual(plan["measured_missing_stats"],1)
                self.assertEqual(plan["unique_audio_files"],2)
                self.assertEqual(plan["audio_bytes"],f.audio.stat().st_size+f.new_audio.stat().st_size)
                self.assertEqual(calls.count(str(f.new_audio.resolve())),3)
                self.assertEqual(f.new_audio.read_bytes(),(root/staging.local_name(str(f.new_audio.resolve()))).read_bytes())
            finally:stager.close()
            staging.cleanup(root,"owner")
            with patch.object(staging,"remaining_memory",return_value=0):
                with self.assertRaisesRegex(RuntimeError,"capacity"):
                    staging.Stager(records,root,"small",2)
                self.assertFalse((root/staging.local_name(str(f.new_audio.resolve()))).exists())
                staging.cleanup(root,"small")

    def test_cpu_preflight_with_real_v4_index_artifact_and_count_guard(self):
        from samsone_spri_stage1 import preflight
        from transformers import LlamaConfig
        f=fixture(self.folder)
        LlamaConfig(max_position_embeddings=2048).save_pretrained(self.text)
        source=self.folder/"released.ckpt";torch.save({"state_dict":dense_bundle(self.text)[0].state_dict()},source)
        args=SimpleNamespace(data_dir=f.filtered,text_model_dir=str(self.text),checkpoint=source,whisper_dir=str(common.WHISPER_CONFIG_DIR),
            output_root=self.folder/"out",index_cache_root=self.folder/"cache",initialization_cache_root=self.folder/"init",
            config_output=self.folder/"admission.json",resume_checkpoint=None,stage_workers=2,loader_workers=2,job_memory_gib=256)
        def constructor(_):
            _,instance,audit=dense_bundle(self.text)
            return instance,dict(audit,checkpoint_sha256=contract.identity(source)["sha256"])
        views=json.loads((f.filtered/"dataset_report.json").read_text())["retained_view_counts"]
        with patch.object(preflight,"EXPECTED_ROWS",7),patch.object(preflight,"EXPECTED_VIEWS",views),patch.object(initialization,"_native",side_effect=constructor),patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("CPU preflight cannot decode")):
            value=preflight.prepare(args)
        self.assertEqual(value["status"],"READY_FOR_GPU")
        self.assertIn("moe_initialization_seal",value["contract"])
        with patch.object(initialization,"ensure_artifact",side_effect=AssertionError("count guard must precede weights")):
            with self.assertRaisesRegex(ValueError,"1477384"):preflight.prepare(args)

    def test_bash_preview_single_submission_and_failed_cpu_zero_submission(self):
        bash="C:/Program Files/Git/bin/bash.exe" if os.name=="nt" else "bash"
        wrapper=ROOT/"code/RSmol/run_samsone_spri_stage1_3090.sh"
        preview=subprocess.run([bash,str(wrapper),"--check-args"],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr);self.assertIn("SPRI4 L6-25",preview.stdout)
        conda=self.folder/"conda with spaces/etc/profile.d/conda.sh";conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n',encoding="utf-8",newline="\n")
        bins=self.folder/"bin";bins.mkdir()
        (bins/"python").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n',encoding="utf-8",newline="\n")
        (bins/"vc").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',encoding="utf-8",newline="\n")
        for p in bins.iterdir():p.chmod(0o755)
        cpu,vc=self.folder/"cpu",self.folder/"vc"
        env={**os.environ,"RSMOL_CONDA_BASE":conda.parents[2].as_posix(),"CPU_CAPTURE":cpu.as_posix(),"VC_CAPTURE":vc.as_posix()}
        def call(*extra,fail="0"):
            return subprocess.run([bash,"-c",'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',"test",bins.as_posix(),wrapper.as_posix(),"--data-dir","data with spaces","--output-dir","output with spaces",*extra],env={**env,"FAIL_CPU":fail},capture_output=True,text=True)
        self.assertEqual(call("--preflight-only").returncode,0);self.assertFalse(vc.exists())
        result=call("--queue","pdgpu-5090","--memory-gib","512");self.assertEqual(result.returncode,0,result.stderr)
        submitted=vc.read_text().splitlines();self.assertEqual(submitted.count("submit"),1)
        self.assertEqual(submitted[submitted.index("-p")+1],"pdgpu-5090")
        self.assertEqual(submitted[submitted.index("-g")+1],"8");self.assertEqual(submitted[submitted.index("-m")+1],"512G")
        before=vc.read_bytes();self.assertNotEqual(call(fail="7").returncode,0);self.assertEqual(vc.read_bytes(),before)

    def test_real_two_rank_ddp_training_tail_diagnostic_and_phase_boundary_resume(self):
        f=fixture(self.folder,45)
        index=data.build_index(f.filtered,self.text,self.folder/"cache")
        seal=data.verify_index(index); g=contract.geometry(45,2,1,2)
        c={"recipe":contract.RECIPE,"code":contract.code_identity(),"geometry":g,
           "index_seal":seal["seal_sha256"],"dataset_seal":seal["binding"]["dataset_seal"],
           "context_limit":seal["binding"]["context_limit"]}
        config={"contract":c,"index_dir":str(index),"data_dir":str(f.filtered),"text_model_dir":str(self.text),
                "output_root":str(self.folder/"full"),"resume_checkpoint":None,"resume_step":0,"loader_workers":2,"stage_workers":2}
        def launch(value,stop=None):
            path=self.folder/"config.json";path.write_text(json.dumps(value))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
            env={**os.environ,"PYTHONPATH":os.pathsep.join(sys.path),"USE_LIBUV":"0","MASTER_ADDR":"127.0.0.1",
                 "MASTER_PORT":str(port),"WORLD_SIZE":"2","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""}
            processes=[];streams=[]
            try:
                for rank in range(2):
                    log=self.folder/f"worker-{time.time_ns()}-{rank}.log";stream=log.open("wb");streams.append((stream,log))
                    command=[sys.executable,"-B",str(ROOT/"tests/samsone_spri_stage1_cpu_worker.py"),str(path)]
                    if stop is not None:command.append(str(stop))
                    processes.append(subprocess.Popen(command,env={**env,"RANK":str(rank),"LOCAL_RANK":str(rank)},stdout=stream,stderr=subprocess.STDOUT))
                for process,(_,log) in zip(processes,streams):
                    code=process.wait(timeout=180)
                    self.assertEqual(code,0,log.read_text(encoding="utf-8",errors="replace")[-22000:])
            finally:
                for process in processes:
                    if process.poll() is None:process.kill()
                    process.wait()
                for stream,_ in streams:stream.close()
        launch(config)
        resumed=dict(config,output_root=str(self.folder/"resumed"))
        launch(resumed,1)
        saved=Path(resumed["output_root"])/"formal/checkpoints/model--step-1.ckpt"
        first=torch.load(saved,weights_only=True)
        for group in first["optimizer"]["param_groups"]:
            if group["role"]=="routed_gate_up":self.assertTrue(all(k not in first["optimizer"]["state"] for k in group["params"]))
        resumed.update(resume_checkpoint=str(saved),resume_step=1)
        launch(resumed)
        final=[]
        for value in (config,resumed):
            run=Path(value["output_root"])/"formal"
            report=json.loads((run/"training_report.json").read_text())
            self.assertEqual(report["total_training_rows"],45)
            final.append(torch.load(run/"checkpoints/model--step-12.ckpt",weights_only=True))
        for name,p in final[0]["state_dict"].items():self.assertTrue(torch.equal(p,final[1]["state_dict"][name]),name)
        for key,state in final[0]["optimizer"]["state"].items():
            for name,p in state.items():self.assertTrue(torch.equal(p,final[1]["optimizer"]["state"][key][name]),name)
        metrics=[json.loads(s) for s in (Path(config["output_root"])/"formal/metrics.jsonl").read_text().splitlines()]
        self.assertEqual(metrics[-1]["effective_global_batch"],1)
        self.assertEqual(metrics[-1]["nonempty_rank_microbatches"],1)
        self.assertIsNotNone(metrics[-1]["gradient_ratio"])
        self.assertEqual(len(metrics[-1]["routing_assignment_share"]),20)

    def test_forced_sparse_ddp_ga_and_empty_rank_against_global_gradient_reference(self):
        output=self.folder/"reference.json"
        config=self.folder/"reference-config.json"
        config.write_text(json.dumps({"text_model_dir":str(self.text),"reference_output":str(output)}))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        env={**os.environ,"PYTHONPATH":os.pathsep.join(sys.path),"USE_LIBUV":"0","MASTER_ADDR":"127.0.0.1",
             "MASTER_PORT":str(port),"WORLD_SIZE":"2","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f"reference-{rank}.log";stream=log.open("wb");streams.append((stream,log))
                command=[sys.executable,"-B",str(ROOT/"tests/samsone_spri_stage1_cpu_worker.py"),str(config),"reference"]
                processes.append(subprocess.Popen(command,env={**env,"RANK":str(rank),"LOCAL_RANK":str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                code=process.wait(timeout=150)
                self.assertEqual(code,0,log.read_text(encoding="utf-8",errors="replace")[-18000:])
        finally:
            for process in processes:
                if process.poll() is None:process.kill()
                process.wait()
            for stream,_ in streams:stream.close()
        report=json.loads(output.read_text());self.assertEqual(report["status"],"PASS")
        self.assertEqual(report["checks"][0]["microbatches"],4)
        self.assertEqual(report["checks"][1]["microbatches"],1)


if __name__ == "__main__": unittest.main(verbosity=2)
