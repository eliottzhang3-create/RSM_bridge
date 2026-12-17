"""Stage2 sealed targets, completed Stage1 model transfer and three-epoch DDP."""
from __future__ import annotations

import copy
from contextlib import redirect_stdout
import hashlib
import io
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
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from samsone_stage1 import common
common.vendor()
import numpy as np
import soundfile as sf
import torch
from aural_data_prepare import prepare as assets, text_view
from samsone356m_speech_stage2_cot import contract, data, model, staging, preflight, checkpoint, train, stage1_source
from test_aural_data_prepare import fixture as asset_fixture, row as raw_row
from test_samsone356m_speech_stage1_audio_last2 import tiny_bundle as parent_bundle


def tiny_bundle(text_dir):
    _, instance, audit = parent_bundle(text_dir)
    return model.TrainingModel(instance.model), instance, audit


def flac(amplitude=.1, seconds=1):
    stream = io.BytesIO()
    x = np.arange(int(seconds * 16000), dtype=np.float32) / 16000
    sf.write(stream, amplitude * np.sin(2 * np.pi * 220 * x), 16000, format="FLAC", subtype="PCM_16")
    return stream.getvalue()


class Stage2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        parent = ROOT / "audit_reports/.speech356m_stage2_test_tmp"
        parent.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name).resolve()
        self.text = contract.PACKAGE / "assets/smollm2-360m"

    def fixture(self, rows=9, records=None):
        if records is None:
            records = {name: [] for name in contract.TASKS}
            for i in range(rows):
                name = contract.TASKS[i % 3]
                r = raw_row(f"id{i}", flac(.1 + .005 * i))
                r.update(instruction="What is the speaker feeling?" if name == "EmotionCOT" else "",
                         reasoning=f"The tone sounds warm. We should acknowledge feeling {i}.", response=f"That sounds difficult. I am here {i}.")
                records[name].append(r)
            # Repeated audio is valid even for different supervision rows.
            records["EmotionCOT"][1]["audio"] = copy.deepcopy(records["EmotionCOT"][0]["audio"])
            records["HumanSpeech_en"].append(raw_row("japanese", flac(.7), response="確かに。"))
        source, output, expected, originals = asset_fixture(self.folder, records=records)
        view = self.folder / "view"
        with redirect_stdout(io.StringIO()):
            assets.prepare(source, output, expected=expected, progress_every=0)
            text_view.build_view(output, view, progress_every=0)
            index = data.build_index(view, output, self.text, self.folder / "cache")
        return view, output, index

    def test_production_geometry_two_lrs_and_three_deterministic_permutations(self):
        g = contract.geometry(165395)
        self.assertEqual((g["global_batch_size"], g["steps_per_epoch"], g["total_steps"], g["warmup_steps"]), (128, 1293, 3879, 194))
        self.assertEqual(g["last_update_rows"], 19)
        self.assertEqual(contract.cursor(3879, g), (3, 0))
        self.assertEqual(contract.lrs_at(0, g), {"main": 1e-6, "audio_last2": 1e-7})
        self.assertEqual(contract.lrs_at(193, g), {"main": 2e-5, "audio_last2": 2e-6})
        self.assertEqual(contract.lrs_at(3878, g), {"main": 2e-6, "audio_last2": 2e-7})
        for epoch in range(3):
            order = train.epoch_order(165395, epoch)
            self.assertEqual(sorted(order), list(range(165395)))
            self.assertEqual(order, train.epoch_order(165395, epoch))
            tail = [train.update_indices(order, 1292, rank, g) for rank in range(8)]
            self.assertEqual([sum(map(len, micro)) for micro in tail], [3, 3, 3, 2, 2, 2, 2, 2])
        self.assertNotEqual(train.epoch_order(30, 0), train.epoch_order(30, 1))
        self.assertTrue({1293, 2586, 3879}.issubset(g["checkpoint_steps"]))
        self.assertIn("formal_20261217_144141338917589", contract.DEFAULT_CHECKPOINT)

    def test_index_fixed_prompt_exact_targets_masks_offsets_and_dedup(self):
        view, audio, index = self.fixture()
        originals = list(assets.read_jsonl(view / "train.jsonl"))
        records = data.Records(index)
        self.addCleanup(records.close)
        self.assertEqual(len(records), 9)
        self.assertEqual(records.seal["staging_files"], 8)
        self.assertEqual(data.prompt_tokens(), [13656, 120, 3048, 30, 2576, 42, 87])
        for i, original in enumerate(originals):
            actual = records[i]
            self.assertEqual(actual["post"][7:], original["post_audio_tokens"][original["prompt_tokens"]:])
            self.assertEqual(actual["response"], [0] * 7 + [1] * original["target_tokens"])
            self.assertEqual(actual["prompt"], "think and respond. answer: ")
            self.assertEqual(actual["target"], original["target"])
            self.assertEqual(actual["target"].count("<think>"), 1)
            self.assertEqual(actual["target"].count("</answer>"), 1)
            self.assertEqual(actual["total_tokens"], 52 + len(actual["post"]))
            self.assertNotIn("What is", actual["prompt"])
        files = list(assets.read_jsonl(index / "staging_files.jsonl"))
        self.assertEqual(sum(x["bytes"] for x in files), records.seal["staging_total_bytes"])
        self.assertEqual(sum(x["reference_rows"] for x in files), 9)
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in index.iterdir()}
        with redirect_stdout(io.StringIO()):
            self.assertEqual(data.build_index(view, audio, self.text, self.folder / "cache"), index)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})

    def test_old_target_errors_and_1024_boundary_preserve_full_target(self):
        view, _, _ = self.fixture()
        row = next(assets.read_jsonl(view / "train.jsonl"))
        for field, value in (("target", "wrong"), ("prompt", "wrong"), ("response_mask", [1] * len(row["response_mask"])), ("pre_audio_tokens", [1])):
            with self.assertRaises(ValueError): data.encode_record(dict(row, **{field: value}), data.prompt_tokens())
        encoder = text_view.Encoder()
        boundaries = {}
        raw = dict(row["original"], instruction="think and respond.", response="yes")
        for n in range(900, 1030):
            raw["reasoning"] = "word " * n
            encoded = encoder.encode(raw)
            if encoded["total_tokens"] in (1024, 1025):
                candidate = {**row, **encoded}
                out = data.encode_record(candidate, data.prompt_tokens())
                self.assertEqual(out["total_tokens"], encoded["total_tokens"])
                self.assertEqual(out["post"][7:], encoded["post_audio_tokens"][7:])
                boundaries[out["total_tokens"]] = out
        self.assertEqual(set(boundaries), {1024, 1025})
        self.assertTrue(boundaries[1025]["target"].endswith("</answer>"))

    def test_over30_metadata_blocks_instead_of_silently_cropping(self):
        records = {name: [raw_row(name, flac(.1, seconds=31 if name == "LIME" else 1))] for name in contract.TASKS}
        with self.assertRaisesRegex(ValueError, "audio_over30s"):
            self.fixture(records=records)
        report = next((self.folder / "cache").glob("*.building-*/admission_report.json"))
        value = json.loads(report.read_text())
        self.assertEqual(value["blocking_admission"], {"audio_over30s": 1})
        self.assertFalse(value["audio_content_read"])

    def test_native_full_cot_loss_and_gradients_and_real_flac_frontend(self):
        _, _, index = self.fixture()
        records = data.Records(index); self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.text)
        dataset = data.AudioDataset(records, instance)
        batch = data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)
        output = wrapped(batch)
        stats = output["task_stats"]
        torch.testing.assert_close((stats[:, 0].sum() / stats[:, 1].sum()).float(), output["loss"].detach(), rtol=1e-5, atol=1e-6)
        output["loss"].backward()
        gradients = model.gradient_audit(wrapped, detailed=True)
        self.assertGreater(gradients["roles"]["audio_layer2"], 0.)
        self.assertGreater(gradients["roles"]["audio_layer3"], 0.)
        wrapped.eval(); model.source_probe(wrapped, batch)
        from samsone.data.preprocessing.audio import WhisperFeatureExtractor
        instance.feature_extractor = WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR), sample_rate=16000)
        _, features = dataset[0]
        self.assertEqual(tuple(features["input_features"].shape), (1, 80, 3000))

    def source_payload(self, wrapped):
        g = stage1_source.parent_geometry(400000)
        c = {"recipe": stage1_source.PARENT_RECIPE, "geometry": g, "code": "synthetic-parent-history",
             "initialization": {"sha256": contract.PUBLISHED_CHECKPOINT_SHA256}}
        names = {id(p): n for n, p in wrapped.named_parameters()}
        inventory = [[{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)} for p in group["params"]]
                     for group in model.optimizer_groups(wrapped)]
        saved = {"schema_version": 202, "route": stage1_source.PARENT_ROUTE, "contract": c, "contract_sha256": contract.digest(c),
                 "total_step": 3125, "cursor": [1, 0], "epochs": 1, "precision": "float32", "autocast": False, "grad_scaler": None,
                 "scheduler": {"completed_updates": 3125, "next_lrs": stage1_source.parent_lrs(3125, g)},
                 "state_dict": copy.deepcopy(wrapped.state_dict()), "optimizer_inventory": inventory,
                 "frozen_sha256": model.frozen_digest(wrapped),
                 "optimizer": {"must_not_restore": True}, "random_state_by_rank": ["must_not_restore"] * 8}
        # Simulate trained values for every trainable role, keeping release
        # values for all frozen tensors and the tied embedding aliases.
        for n, value in saved["state_dict"].items():
            if model.trainable_name(n): value.add_(.02)
        return saved

    def test_stage1_transfer_exact_all_weights_and_new_stage2_optimizer(self):
        wrapped, _, _ = tiny_bundle(self.text)
        saved = self.source_payload(wrapped)
        path = self.folder / "stage1.ckpt"; torch.save(saved, path)
        rng = checkpoint.rng_state(torch.device("cpu"))
        with patch.object(torch.optim, "AdamW", side_effect=AssertionError("source transfer must not create optimizer")):
            report = stage1_source.restore_stage1(wrapped, path)
        self.assertFalse(report["optimizer_loaded"])
        self.assertTrue(torch.equal(rng["torch"], torch.get_rng_state()))
        for name, value in wrapped.state_dict().items(): self.assertTrue(torch.equal(value, saved["state_dict"][name]), name)
        optimizer = preflight.build_optimizer(wrapped, contract.geometry(165395))
        self.assertFalse(optimizer.state)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-6, 1e-7])

    def test_stage1_transfer_wrong_schema_partial_frozen_tie_and_inventory_rejected(self):
        wrapped, _, _ = tiny_bundle(self.text)
        saved = self.source_payload(wrapped)
        for mutation in ("schema", "step", "route", "frozen", "inventory", "ties", "recipe"):
            value = copy.deepcopy(saved)
            if mutation == "schema": value["schema_version"] = 201
            elif mutation == "step": value["total_step"] = 3000
            elif mutation == "route": value["route"] = "wrong"
            elif mutation == "frozen": value["state_dict"]["audio_lm.sep_token"][0] += 1
            elif mutation == "inventory": value["optimizer_inventory"].reverse()
            elif mutation == "recipe": value["contract"]["recipe"] = {}
            else: value["state_dict"]["audio_lm.text_model.model.lm_head.weight"][0, 0] += 1
            path = self.folder / f"bad_{mutation}.ckpt"; torch.save(value, path)
            with self.assertRaises(ValueError, msg=mutation): stage1_source.restore_stage1(wrapped, path)

    def test_build_uses_release_to_validate_then_keeps_learned_stage1_parameters(self):
        from samsone356m_speech_stage2_cot import initialization
        wrapped, instance, _ = tiny_bundle(self.text)
        saved = self.source_payload(wrapped)
        path = self.folder / "stage1.ckpt"; torch.save(saved, path)
        options = SimpleNamespace(base_checkpoint="release.ckpt", checkpoint=path)
        with patch.object(initialization, "construct", return_value=(instance, {"checkpoint_sha256": contract.PUBLISHED_CHECKPOINT_SHA256})) as construct, \
             patch.object(contract, "identity", return_value={"sha256": contract.PUBLISHED_CHECKPOINT_SHA256}):
            actual, _, audit = model.build(options, torch.device("cpu"))
        self.assertEqual(construct.call_args.args[0].checkpoint, "release.ckpt")
        self.assertTrue(audit["stage1_transfer"]["all_values_exact"])
        for name, value in actual.state_dict().items(): self.assertTrue(torch.equal(value, saved["state_dict"][name]), name)

    def test_generation_uses_only_fixed_prefix_and_reports_marker_closure(self):
        wrapped, instance, _ = tiny_bundle(self.text); wrapped.eval()
        _, _, index = self.fixture()
        records = data.Records(index); self.addCleanup(records.close)
        dataset = data.AudioDataset(records, instance)
        batch = data.collate([dataset[0]], instance.model.text_model.tokenizer)
        row = records[0]
        scripted = torch.tensor([row["post"][7:]], dtype=torch.long)
        with patch.object(wrapped.audio_lm.text_model.model, "generate", return_value=scripted) as generate:
            result = model.generation_probe(wrapped, batch, instance.model.text_model.tokenizer, max_new_tokens=256)
        self.assertEqual(generate.call_args.kwargs["inputs_embeds"].shape[1], 59)
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 256)
        self.assertNotIn("labels", generate.call_args.kwargs)
        self.assertTrue(result["markers_complete"])
        self.assertEqual(result["parsed_reply"], row["reply"])
        self.assertTrue(result["eos_generated"])
        self.assertFalse(result["reference_target_used_as_input"])
        with patch.object(wrapped.audio_lm.text_model.model, "generate", return_value=torch.tensor([[44, 0]])):
            result = model.generation_probe(wrapped, batch, instance.model.text_model.tokenizer)
        self.assertFalse(result["markers_complete"])
        self.assertIsNone(result["parsed_reply"])

    def test_stage2_checkpoint_rejects_stage1_and_wrong_group_lr_or_frozen_values(self):
        wrapped, _, _ = tiny_bundle(self.text)
        g = contract.geometry(165395)
        optimizer = preflight.build_optimizer(wrapped, g)
        for parameter in wrapped.parameters():
            if parameter.requires_grad: parameter.grad = torch.ones_like(parameter) * .001
        optimizer.step(); contract.set_optimizer_lrs(optimizer, 1, g)
        c = {"geometry": g, "recipe": contract.RECIPE}
        saved = checkpoint.payload(wrapped, optimizer, c, 1,
            [checkpoint.rng_state(torch.device("cpu")) for _ in range(8)], model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved, wrapped, optimizer, c), 1)
        for mutation in ("schema", "group", "lr", "frozen", "scheduler"):
            value = copy.deepcopy(saved)
            if mutation == "schema": value["schema_version"] = 202
            elif mutation == "group": value["optimizer"]["param_groups"].reverse()
            elif mutation == "lr": value["optimizer"]["param_groups"][1]["lr"] *= 10
            elif mutation == "frozen": value["state_dict"]["audio_lm.sep_token"][0] += 1
            else: value["scheduler"]["next_lrs"]["audio_last2"] *= 10
            with self.assertRaises(ValueError, msg=mutation): checkpoint.validate(value, wrapped, optimizer, c)

    def test_staging_and_metadata_change_detection(self):
        view, audio, index = self.fixture()
        target = self.folder / "samsone_speech356m_stage2_cot_test"
        with redirect_stdout(io.StringIO()): result = staging.stage(index, target, "test", 2)
        self.assertEqual(result["files"], 8)
        with self.assertRaisesRegex(ValueError, "ownership"): staging.cleanup(target, "wrong")
        staging.cleanup(target, "test")
        with (view / "train.jsonl").open("ab") as stream: stream.write(b"{}\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"): data.source_manifests(view, audio)

    def test_preflight_wrong_dataset_counts_block_before_loading_weights(self):
        with patch.object(data, "build_index", return_value=self.folder), patch.object(data, "verify_index", return_value={"source_counts": {}, "rows": 0}), \
             patch.object(model, "build", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError, "Stage2 requires"):
                preflight.prepare(SimpleNamespace(stage_workers=2, loader_workers=2, data_dir=self.folder,
                    audio_dir=self.folder, text_model_dir=self.text, index_cache_root=self.folder))

    def test_two_gloo_ranks_three_epochs_tail_and_within_and_boundary_resume(self):
        view, audio, index = self.fixture(rows=33)
        seal = data.verify_index(index); g = contract.geometry(33, 2, 2, 8)
        g["checkpoint_steps"] = list(range(1, g["total_steps"] + 1))
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["text_view_manifest"],
             "audio_seal": seal["binding"]["audio_manifest"]}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(view), "audio_dir": str(audio),
                  "text_model_dir": str(self.text), "output_root": str(self.folder / "continuous"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "stage_workers": 2}
        def launch(value, stop=None):
            path = self.folder / "worker.json"; path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock: sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                   "WORLD_SIZE": "2", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, logs = [], []
            try:
                for rank in range(2):
                    log = self.folder / f"gloo_{time.time_ns()}_{rank}.log"; stream = log.open("wb"); logs.append((stream, log))
                    command = [sys.executable, "-B", str(ROOT / "tests/samsone356m_speech_stage2_cot_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)}, stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, logs):
                    self.assertEqual(process.wait(timeout=240), 0, log.read_text(encoding="utf-8", errors="replace")[-22000:])
                    if value.get("resume_checkpoint"):
                        contents = log.read_text(encoding="utf-8", errors="replace")
                        self.assertIn("EXACT_MODEL_ADAMW_RESTORE_PASS", contents); self.assertIn("EXACT_RNG_RESTORE_PASS", contents)
            finally:
                for process in processes:
                    if process.poll() is None: process.kill()
                    process.wait()
                for stream, _ in logs: stream.close()
        launch(config)
        expected = torch.load(Path(config["output_root"]) / "formal/checkpoints/model--step-6.ckpt", weights_only=True)
        for stop in (1, 2):
            resumed = dict(config, output_root=str(self.folder / f"resumed{stop}"))
            launch(resumed, stop=stop)
            resumed.update(resume_checkpoint=str(Path(resumed["output_root"]) / f"formal/checkpoints/model--step-{stop}.ckpt"), resume_step=stop)
            launch(resumed)
            root = Path(resumed["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["total_training_rows"], 99); self.assertEqual(report["epochs"], 3)
            saved = torch.load(root / "checkpoints/model--step-6.ckpt", weights_only=True)
            self.assertEqual(saved["schema_version"], 203)
            for name, value in expected["state_dict"].items(): torch.testing.assert_close(saved["state_dict"][name], value, rtol=1e-5, atol=1e-8)
            for key, state in expected["optimizer"]["state"].items():
                for name, value in state.items(): torch.testing.assert_close(saved["optimizer"]["state"][key][name], value, rtol=1e-5, atol=1e-8)
            metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([m["effective_global_batch"] for m in metrics], [32, 1] * 3)
            self.assertEqual(sum(sum(t["rows"] for t in m["task_metrics"].values()) for m in metrics), 99)
            self.assertTrue(all(m["gradient_l2_after_clip"] <= 1.00001 for m in metrics))
        self.assertEqual(expected["cursor"], [3, 0])

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 no_autocast", preview.stdout)
        self.assertIn("gpus=8", preview.stdout)
        for setting in ("GBS128 micro2 GA8", "warmup1e-6_max2e-5_min2e-6", "projector_LM32_Whisper_blocks2_3", "samsone_356m_model_bf16.ckpt"):
            self.assertIn(setting, preview.stdout)
        self.assertIn("data/AURAL_prepared/samsone356m_cot_text_1024_v1", preview.stdout)
        self.assertIn("samsone356m_speech_", preview.stdout)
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
        self.assertIn("samsone356m_speech_stage2_cot.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


if __name__ == "__main__": unittest.main()
