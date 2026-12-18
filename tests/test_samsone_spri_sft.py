"""CE-only continuation: source identity, answer/EOS, gradients, DDP and resume."""
import copy
import hashlib
import importlib
import json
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
sys.path[:0] = [str(ROOT/"code/RSmol"),str(ROOT/"tests")]
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from test_samsone_s2_full_finetune import tokenizer_files, tiny_bundle as dense_bundle
from test_samsone_spri_stage1 import LocalDDP, collective
from samsone_spri_nonloop_gradient_reference import batch, force_routes
from samsone_spri_sft_fixture import modules, tiny_bundle, source_payload, s2_fixture


class LoopSFT(unittest.TestCase):
    arm = "loop"

    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="spri-sft-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.text = self.folder/"text"
        self.tokenizer = tokenizer_files(self.text)
        from transformers import LlamaConfig
        LlamaConfig(max_position_embeddings=2048).save_pretrained(self.text)
        self.m = modules(self.arm)

    def tiny(self, learned=False): return tiny_bundle(self.text,self.arm,learned)

    def test_source_exact_restore_including_learned_adapters_without_svd_or_optimizer(self):
        m = self.m
        trained,_,_ = self.tiny(learned=True)
        released = self.folder/"released.ckpt"; released.write_bytes(b"released constructor fixture")
        saved = source_payload(trained,self.arm,common.file_sha(released))
        source = self.folder/"source23086.ckpt"; torch.save(saved,source)
        fresh = dense_bundle(self.text)[1]
        args = SimpleNamespace(checkpoint=source,initial_checkpoint=released)
        with patch("samsone_stage1.runtime.construct",return_value=(fresh,{"checkpoint_sha256":common.file_sha(released)})), \
             patch.object(m.moe,"residual_weights",side_effect=AssertionError("no SVD")), \
             patch("torch.optim.AdamW",side_effect=AssertionError("model-only restore")):
            restored,instance,audit = m.source_restore.construct(args)
        self.assertFalse(audit["source_restore"]["optimizer_restored"])
        self.assertEqual(audit["source_restore"]["learned_adapters_restored"],self.arm=="loop")
        for name,value in restored.state_dict().items(): self.assertTrue(torch.equal(value,saved["state_dict"][name]),name)
        self.assertFalse(m.optimization.build_optimizer(restored,m.contract.geometry(100)).state)
        for key,value in (("schema_version",42),("stage","NONLOOP" if self.arm=="loop" else "LOOP"),("total_step",11543)):
            corrupt = copy.deepcopy(saved); corrupt[key] = value
            with self.assertRaises(ValueError): m.source_restore.source_contract(corrupt)
        corrupt = copy.deepcopy(saved)
        next(iter(corrupt["state_dict"].values())).view(-1)[0] = float("nan")
        with self.assertRaises(ValueError): m.source_restore.restore_state(restored,corrupt)

    def test_s2_index_original_recording_complete_answer_eos_no_cot_no_decode(self):
        m = self.m; f = s2_fixture(self.folder)
        with patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("no indexing decode")):
            index = m.data.build_index(f.output,self.text,self.folder/"cache")
            self.assertEqual(m.data.build_index(f.output,self.text,self.folder/"cache"),index)
        records = m.data.Records(index); self.addCleanup(records.close)
        self.assertEqual(len(records),9)
        self.assertEqual(records[1]["path"],str(f.avwav.resolve()))
        self.assertEqual(set(records.seal["view_counts"]),{"audiomcq_mcq","avqa_direct"})
        reverse = {int(v):int(k) for k,v in json.loads((common.PACKAGE/"prune_map.json").read_text()).items()}
        expected = [reverse[t] for t in self.tokenizer.encode("a) car<|endoftext|>",add_special_tokens=False)]
        for i in range(9):
            item = records[i]; start = item["response"].index(1)
            self.assertEqual(item["post"][start:],expected)
            self.assertEqual(item["post"].count(0),1)
            self.assertEqual(item["response"],[0]*start+[1]*(len(item["post"])-start))
        bad = dict(f.rows[0],answer="Let us reason step by step. a) Car")
        with self.assertRaises(ValueError): m.data.encode_record(bad,m.data.text_dataset(self.tokenizer))
        model,instance,_ = self.tiny(); dataset = m.data.AudioDataset(records,instance)
        real = m.data.collate([dataset[0],dataset[1]],self.tokenizer)
        report = m.model.source_probe(model,real)
        self.assertEqual(report["native_labels_eos_sep"],"PASS")

    def test_ce_only_global_token_gradient_matches_direct_objective_and_logs(self):
        m = self.m
        wrapped,_,_ = self.tiny(); reference,_,_ = self.tiny()
        a,b = batch([10,20,0]),batch([10,20,30,40,0])
        parts = [reference(a),reference(b)]
        ce = sum(x["ce_sum"] for x in parts)/sum(x["answer_tokens"] for x in parts)
        self.assertFalse(parts[0]["lb"].requires_grad); self.assertFalse(parts[0]["z"].requires_grad)
        ce.backward(); g = m.contract.geometry(1000)
        expected = m.optimization.build_optimizer(reference,g)
        torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.); expected.step()
        opt = m.optimization.build_optimizer(wrapped,g)
        with patch.object(m.optimization.dist,"get_world_size",return_value=1), \
             patch.object(m.optimization.dist,"get_rank",return_value=0),patch.object(m.optimization.dist,"all_reduce"), \
             patch.object(m.optimization.dist,"all_gather_object",side_effect=lambda out,value:out.__setitem__(0,value)):
            metrics,audit = m.optimization.optimizer_update(LocalDDP(wrapped),[a,b],[True,True],opt,
                torch.device("cpu"),g,0,collective,diagnose=True,detailed=True,sources_by_micro=[["AudioCaps"],["AVQA"]])
        self.assertEqual(metrics["loss"],metrics["ce"])
        self.assertAlmostEqual(metrics["ce"],float(ce.detach()),places=5)
        self.assertEqual(metrics["weighted_lb"],0.); self.assertEqual(metrics["weighted_z"],0.)
        self.assertEqual(set(metrics["source_ce_current_update"]),{"AudioCaps","AVQA"})
        self.assertEqual(audit["gradient_ratio"]["router"]["aux_over_ce"],0.)
        self.assertIn("router_logit_span_mean",metrics)
        for name,p in wrapped.named_parameters():
            torch.testing.assert_close(p,dict(reference.named_parameters())[name],rtol=2e-5,atol=2e-7,msg=name)

    def test_sparse_ce_only_and_empty_dummy_all_parameters_have_gradients(self):
        m = self.m; wrapped,_,_ = self.tiny(); force_routes(wrapped,[0])
        p = wrapped(batch([10,20,0])); (p["ce_sum"]/p["answer_tokens"]).backward()
        m.model.gradient_audit(wrapped,detailed=True)
        self.assertTrue(any(x.grad.abs().sum()>0 for n,x in wrapped.named_parameters() if ".router." in n))
        wrapped.zero_grad(set_to_none=True)
        dummy = wrapped(batch([10,20,0]),is_real=False); dummy["ce_sum"].backward()
        self.assertEqual(int(dummy["tokens"].sum()),0)
        self.assertTrue(all(p.grad is not None and not bool(p.grad.any()) for p in wrapped.parameters() if p.requires_grad))

    def test_geometry_learning_rates_and_exact_tail(self):
        c = self.m.contract; g = c.geometry(272824)
        self.assertEqual((g["steps_per_epoch"],g["total_steps"],g["warmup_steps"],g["last_update_rows"]),(2132,4264,214,56))
        self.assertEqual(g["checkpoint_steps"],[1066,2132,3198,4264])
        for role,peak in c.PEAKS.items():
            self.assertEqual(c.lr_at(0,g,role),1e-6)
            self.assertAlmostEqual(c.lr_at(213,g,role),peak)
            self.assertAlmostEqual(c.lr_at(4263,g,role),.1*peak)
        for epoch in range(2):
            order = self.m.train.epoch_order(272824,epoch)
            tail = [i for rank in range(8) for ids in self.m.train.update_indices(order,2131,rank,g) for i in ids]
            self.assertEqual(len(tail),56); self.assertEqual(set(tail),set(order[-56:]))

    def test_sealed_initialization_and_cpu_preflight_with_real_source_restore(self):
        m = self.m; f = s2_fixture(self.folder)
        released = self.folder/"released.ckpt"; released.write_bytes(b"released fixture")
        trained,_,_ = self.tiny(learned=True)
        source = self.folder/"source23086.ckpt"
        torch.save(source_payload(trained,self.arm,common.file_sha(released)),source)
        args = SimpleNamespace(checkpoint=source,initial_checkpoint=released,text_model_dir=str(self.text),
            whisper_dir=str(common.WHISPER_CONFIG_DIR),data_dir=f.output,output_root=self.folder/"out",
            index_cache_root=self.folder/"cache",initialization_cache_root=self.folder/"init",resume_checkpoint=None,
            config_output=self.folder/"admission.json",job_memory_gib=256,stage_workers=2,loader_workers=2)
        def constructor(*a,**kw): return dense_bundle(self.text)[1],{"checkpoint_sha256":common.file_sha(released)}
        with patch("samsone_stage1.runtime.construct",side_effect=constructor), \
             patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("CPU preflight must not decode")):
            config = m.preflight.prepare(args)
            restored,_,_ = m.initialization.load_model(SimpleNamespace(**config),torch.device("cpu"))
        for name,value in trained.state_dict().items(): self.assertTrue(torch.equal(value,restored.state_dict()[name]),name)
        self.assertEqual(config["contract"]["recipe"]["lb_coefficient"],0.)
        with patch.object(m.initialization,"_native",side_effect=AssertionError("sealed cache must reuse")):
            m.initialization.ensure_artifact(args,args.initialization_cache_root)

    def test_smoke_restores_all_model_values_and_rng(self):
        m = self.m; f = s2_fixture(self.folder)
        index = m.data.build_index(f.output,self.text,self.folder/"cache")
        records = m.data.Records(index); self.addCleanup(records.close)
        wrapped,instance,_ = self.tiny(learned=True)
        before = {n:p.clone() for n,p in wrapped.state_dict().items()}
        rng = torch.get_rng_state().clone()
        g = m.contract.geometry(9,1,1,2)
        with patch.object(m.optimization.dist,"get_world_size",return_value=1), \
             patch.object(m.optimization.dist,"get_rank",return_value=0),patch.object(m.optimization.dist,"all_reduce"), \
             patch.object(m.optimization.dist,"all_gather_object",side_effect=lambda out,value:out.__setitem__(0,value)):
            report = m.smoke.node_smoke(LocalDDP(wrapped),m.data.AudioDataset(records,instance),self.tokenizer,g,
                                       torch.device("cpu"),collective)
        self.assertEqual(report["formal_updates_consumed"],0)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        for n,p in wrapped.state_dict().items(): self.assertTrue(torch.equal(p,before[n]),n)

    def launch(self,config,stop=None,reference=False):
        path = self.folder/("worker-"+str(time.time_ns())+".json"); path.write_text(json.dumps(config))
        with socket.socket() as sock: sock.bind(("127.0.0.1",0)); port = sock.getsockname()[1]
        env = {**os.environ,"PYTHONPATH":os.pathsep.join(sys.path),"USE_LIBUV":"0","MASTER_ADDR":"127.0.0.1",
               "MASTER_PORT":str(port),"WORLD_SIZE":"2","OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""}
        processes,streams = [],[]
        try:
            for rank in range(2):
                log = self.folder/("worker-"+str(time.time_ns())+"-"+str(rank)+".log")
                stream = log.open("wb"); streams.append((stream,log))
                command = [sys.executable,"-B",str(ROOT/"tests/samsone_spri_sft_cpu_worker.py"),str(path)]
                if reference: command.append("reference")
                elif stop is not None: command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,"RANK":str(rank),"LOCAL_RANK":str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding="utf-8",errors="replace")[-20000:])
        finally:
            for process in processes:
                if process.poll() is None: process.kill()
                process.wait()
            for stream,_ in streams: stream.close()

    def test_two_rank_forced_sparse_global_ce_reference(self):
        output = self.folder/"reference.json"
        self.launch({"arm":self.arm,"text_model_dir":str(self.text),"reference_output":str(output)},reference=True)
        report = json.loads(output.read_text()); self.assertEqual(report["status"],"PASS")
        self.assertEqual(report["checks"][-1]["nonempty_rank_micros"],1)

    def test_two_epoch_ddp_empty_rank_tail_and_full_state_resume(self):
        m = self.m; f = s2_fixture(self.folder)
        index = m.data.build_index(f.output,self.text,self.folder/"cache"); seal = m.data.verify_index(index)
        g = m.contract.geometry(9,2,1,2)
        c = {"recipe":m.contract.RECIPE,"code":m.contract.code_identity(),"geometry":g,"index_seal":seal["seal_sha256"],
             "dataset_seal":seal["binding"]["dataset_seal"],"context_limit":seal["binding"]["context_limit"]}
        config = {"arm":self.arm,"contract":c,"index_dir":str(index),"data_dir":str(f.output),"text_model_dir":str(self.text),
                  "output_root":str(self.folder/"full"),"resume_checkpoint":None,"resume_step":0,"loader_workers":2,"stage_workers":2}
        self.launch(config)
        final_path = Path(config["output_root"])/"formal/checkpoints/model--step-6.ckpt"
        expected = torch.load(final_path,weights_only=True)
        for cut in (2,3):
            resumed = dict(config,output_root=str(self.folder/("resumed"+str(cut))))
            self.launch(resumed,stop=cut)
            checkpoint = Path(resumed["output_root"])/f"formal/checkpoints/model--step-{cut}.ckpt"
            resumed.update(resume_checkpoint=str(checkpoint),resume_step=cut)
            self.launch(resumed)
            actual = torch.load(Path(resumed["output_root"])/"formal/checkpoints/model--step-6.ckpt",weights_only=True)
            for name,p in expected["state_dict"].items(): torch.testing.assert_close(p,actual["state_dict"][name],rtol=1e-5,atol=1e-8,msg=name)
            for key,state in expected["optimizer"]["state"].items():
                for name,p in state.items(): torch.testing.assert_close(p,actual["optimizer"]["state"][key][name],rtol=1e-5,atol=1e-8)
            for first,second in zip(expected["random_state_by_rank"],actual["random_state_by_rank"]):
                self.assertTrue(torch.equal(first["torch"],second["torch"]))
        metrics = [json.loads(x) for x in (Path(config["output_root"])/"formal/metrics.jsonl").read_text().splitlines()]
        self.assertEqual([x["effective_global_batch"] for x in metrics],[4,4,1]*2)
        self.assertTrue(all(x["loss"]==x["ce"] for x in metrics))
        self.assertEqual(expected["schema_version"],m.contract.SCHEMA)
        report = json.loads((Path(config["output_root"])/"formal/training_report.json").read_text())
        self.assertEqual(report["total_training_rows"],18)

    def test_staging_raw_bytes_capacity_and_separate_owner_namespace(self):
        m = self.m; f = s2_fixture(self.folder)
        index = m.data.build_index(f.output,self.text,self.folder/"cache")
        records = m.data.Records(index); self.addCleanup(records.close)
        root = self.folder/"stage"
        with patch.object(m.staging,"validate_root",side_effect=lambda p:Path(p)), \
             patch.object(m.staging,"remaining_memory",return_value=None), \
             patch.object(m.staging.shutil,"disk_usage",return_value=SimpleNamespace(free=2**50)), \
             patch("samsone_stage1.audio.load_audio",side_effect=AssertionError("raw staging cannot decode")):
            producer = m.staging.Stager(records,root,"owner",2)
            try:
                producer.thread.join(); self.assertIsNone(producer.error); self.assertTrue(producer.complete)
                self.assertEqual(producer.copied,2)
                for path in producer.entries: self.assertEqual(Path(path).read_bytes(),(root/m.staging.local_name(path)).read_bytes())
                with self.assertRaises(ValueError): m.staging.cleanup(root,"wrong-owner")
            finally: producer.close()
            m.staging.cleanup(root,"owner")
        self.assertFalse(root.exists())
        other = "nonloop" if self.arm=="loop" else "loop"
        with self.assertRaises(ValueError): m.staging.validate_root("/dev/shm/samsone_spri_"+other+"_sft_test")

    def test_bash_preview_cpu_failure_and_exactly_one_submit(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name=="nt" else "bash"
        wrapper = ROOT/("code/RSmol/run_samsone_spri_"+self.arm+"_sft_3090.sh")
        preview = subprocess.run([bash,str(wrapper),"--check-args"],text=True,capture_output=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        self.assertIn(self.m.contract.DEFAULT_CHECKPOINT,preview.stdout)
        self.assertIn(self.m.contract.ROUTE,preview.stdout)
        self.assertIn("pure_CE answer_plus_EOS no_CoT",preview.stdout)
        conda = self.folder/"conda"; (conda/"etc/profile.d").mkdir(parents=True)
        (conda/"etc/profile.d/conda.sh").write_text("conda() { :; }\n",newline="\n")
        bins = self.folder/"bins"; bins.mkdir()
        (bins/"python").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n',newline="\n")
        (bins/"vc").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline="\n")
        for x in bins.iterdir(): x.chmod(0o755)
        cpu,vc = self.folder/"cpu.txt",self.folder/"vc.txt"
        env = {**os.environ,"RSMOL_CONDA_BASE":conda.as_posix(),"CPU_CAPTURE":cpu.as_posix(),"VC_CAPTURE":vc.as_posix()}
        def invoke(fail="0",*extra):
            return subprocess.run([bash,"-c",'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                "test",bins.as_posix(),wrapper.as_posix(),"--output-dir",(self.folder/"output with spaces").as_posix(),*extra],
                env={**env,"FAIL_CPU":fail},text=True,capture_output=True)
        result = invoke("7"); self.assertEqual(result.returncode,7,result.stderr); self.assertFalse(vc.exists())
        result = invoke("0","--preflight-only"); self.assertEqual(result.returncode,0,result.stderr); self.assertFalse(vc.exists())
        result = invoke(); self.assertEqual(result.returncode,0,result.stderr)
        submitted = vc.read_text(); self.assertEqual(submitted.splitlines().count("submit"),1)
        self.assertIn("-g\n8\n",submitted)
        self.assertIn("samsone_spri_"+self.arm+"_sft/run.sh",submitted)
        self.assertIn(self.m.contract.DEFAULT_CHECKPOINT,cpu.read_text())

    def test_other_arm_source_rejected_and_common_settings_match(self):
        other = "nonloop" if self.arm=="loop" else "loop"
        m = modules(other); trained,_,_ = tiny_bundle(self.text,other,learned=True)
        saved = source_payload(trained,other,"fixture-release-sha")
        with self.assertRaises(ValueError): self.m.source_restore.source_contract(saved)
        for role in set(m.contract.PEAKS)&set(self.m.contract.PEAKS):
            self.assertEqual(m.contract.PEAKS[role],self.m.contract.PEAKS[role])
        self.assertEqual(self.m.contract.geometry(272824),m.contract.geometry(272824))
        self.assertNotEqual(self.m.contract.ROUTE,m.contract.ROUTE)
        self.assertNotEqual(self.m.contract.SCHEMA,m.contract.SCHEMA)
        for name in ("moe.py","data.py","native_text.py","native_preprocessing.py"):
            self.assertEqual((self.m.contract.PACKAGE/name).read_bytes(),(m.contract.PACKAGE/name).read_bytes())


class NonloopSFT(LoopSFT):
    arm = "nonloop"


if __name__ == "__main__": unittest.main()
