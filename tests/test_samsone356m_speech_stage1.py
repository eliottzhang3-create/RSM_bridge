"""Native 32-layer training, exact prepared tokens, unique staging and resume."""
from __future__ import annotations

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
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
from samsone356m_speech_stage1 import contract, data, model, staging, preflight, checkpoint, train
from samsone_speech_stage1_prepare import prepare
from samsone_speech_stage1_audio import materialize
from test_samsone_speech_stage1_prepare import setup_fixture
from test_samsone356m_s2_full_finetune import tiny_bundle as old_tiny_bundle


def tiny_bundle(text_dir):
    native, instance, audit = old_tiny_bundle(text_dir, wrap=False)
    return model.TrainingModel(native), instance, audit


class SpeechTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        parent = ROOT / "audit_reports/.speech356m_stage1_test_tmp"
        parent.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name).resolve()
        self.text = contract.PACKAGE / "assets/smollm2-360m"

    def fixture(self, daily_quota=13):
        args = setup_fixture(self.folder)
        args.daily_quota = daily_quota
        # Write actual encoded MP3 so native SoundFile decoding is tested too.
        t = np.arange(9 * 16000, dtype=np.float32) / 16000
        for path in args.emilia_root.rglob("*.mp3"):
            sf.write(path, .1 * np.sin(2 * np.pi * 220 * t), 16000, format="MP3")
        out = self.folder / "audio"
        with redirect_stdout(io.StringIO()):
            audited = prepare.audit(args)
            self.assertTrue(audited["summary"]["ready_for_manifest"], audited["summary"])
            prepare.build(args.output_dir)
            materialize.materialize(args.output_dir, out, workers=2)
            index = data.build_index(args.output_dir, out, self.text, self.folder / "cache")
        return args, out, index

    def test_recipe_horizon_lr_and_exact_production_shards(self):
        g = contract.geometry(400000)
        self.assertEqual((g["global_batch_size"], g["total_steps"], g["warmup_steps"]), (128, 3125, 157))
        self.assertEqual((g["world_size"], g["microbatch"], g["accumulation"]), (8, 2, 8))
        self.assertEqual(g["checkpoint_steps"], [500, 1000, 1500, 2000, 2500, 3000, 3125])
        self.assertEqual(contract.lr_at(0, g), 1e-6)
        self.assertEqual(contract.lr_at(156, g), 6e-5)
        self.assertEqual(contract.lr_at(3124, g), 6e-6)
        self.assertEqual(contract.cursor(3125, g), (1, 0))
        self.assertEqual(train.epoch_order(400000, 0), list(range(400000)))
        full = [train.update_indices(list(range(128)), 0, rank, g) for rank in range(8)]
        self.assertTrue(all([len(m) for m in rank] == [2] * 8 for rank in full))
        self.assertEqual(sorted(i for rank in full for micro in rank for i in micro), list(range(128)))
        self.assertEqual(contract.RECIPE["dropout"], 0.)

    def test_join_preserves_every_saved_token_mask_order_and_unique_bytes(self):
        args, out, index = self.fixture()
        seal = data.verify_index(index)
        self.assertEqual(seal["rows"], 18)
        self.assertEqual(seal["staging_files"], 9)
        records = data.Records(index)
        self.addCleanup(records.close)
        for row, original in zip((records[i] for i in range(len(records))), materialize.read_jsonl(args.output_dir / "train.jsonl")):
            self.assertEqual(row["post"], original["post_audio_tokens"])
            self.assertEqual(row["response"], original["response_mask"])
            self.assertEqual(row["sample_key"], original["draw_id"])
            self.assertEqual(row["task"], original["task"])
            if row["task"] == "swbd":
                self.assertIn(out, Path(row["path"]).parents)
        self.assertEqual(seal["staging_total_bytes"], materialize.load_json(out / "summary.json")["summary"]["staging_total_bytes"])
        self.assertEqual(len(seal["probe_rows"]), 6)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(data.build_index(args.output_dir, out, self.text, self.folder / "cache"), index)

    def test_invalid_lowercase_mask_eos_and_1024_rejected_without_truncation(self):
        args, _, _ = self.fixture()
        row = next(materialize.read_jsonl(args.output_dir / "train.jsonl"))
        for field, value in (("target", "UPPERCASE"), ("prompt", "Respond. answer: "),
                             ("pre_audio_tokens", [1]), ("response_mask", [1] * len(row["response_mask"])),
                             ("post_audio_tokens", row["post_audio_tokens"] + [0])):
            bad = dict(row, **{field: value})
            with self.assertRaises(ValueError):
                data.validate_tokens(bad)
        boundary = dict(row, post_audio_tokens=[1] * 971 + [0], response_mask=[0] * 971 + [1], total_tokens=1024, target_tokens=1)
        data.validate_tokens(boundary)
        boundary.update(post_audio_tokens=[1] * 972 + [0], response_mask=[0] * 972 + [1], total_tokens=1025)
        with self.assertRaisesRegex(ValueError, "1024"):
            data.validate_tokens(boundary)

    def test_native_32_layer_forward_loss_mask_gradients_and_dropout(self):
        _, _, index = self.fixture()
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.text)
        dataset = data.AudioDataset(records, instance)
        batch = data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)
        before = model.frozen_digest(wrapped)
        result = wrapped(batch)
        self.assertEqual(result["loss"].dtype, torch.float32)
        self.assertEqual(int(result["task_stats"][:, 2].sum()), 2)
        stats = result["task_stats"]
        torch.testing.assert_close((stats[:, 0].sum() / stats[:, 1].sum()).float(), result["loss"].detach(), rtol=1e-5, atol=1e-6)
        result["loss"].backward()
        self.assertTrue(all(v > 0 for v in model.gradient_audit(wrapped, detailed=True)["roles"].values()))
        self.assertTrue(all(m.p == 0 for m in wrapped.modules() if isinstance(m, torch.nn.Dropout)))
        self.assertEqual(model.frozen_digest(wrapped), before)
        wrapped.eval()
        probe = model.source_probe(wrapped, batch)
        self.assertEqual(probe["layer_trace"], list(range(32)))
        wrapped.train()
        self.assertTrue(all(not m.training for m in wrapped.audio_lm.audio_encoder.modules()))
        opt = preflight.build_optimizer(wrapped, contract.geometry(400000))
        self.assertEqual(opt.param_groups[0]["betas"], (.9, .95))

    def test_actual_wav_mp3_decode_resample_and_whisper_features(self):
        _, _, index = self.fixture()
        records = data.Records(index)
        self.addCleanup(records.close)
        _, instance, _ = tiny_bundle(self.text)
        from samsone.data.preprocessing.audio import WhisperFeatureExtractor
        instance.feature_extractor = WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR), sample_rate=16000)
        dataset = data.AudioDataset(records, instance)
        observed = set()
        for i in range(len(records)):
            if records[i]["task"] not in observed:
                row, features = dataset[i]
                self.assertEqual(tuple(features["input_features"].shape), (1, 80, 3000))
                self.assertTrue(torch.isfinite(features["input_features"]).all())
                observed.add(row["task"])
        self.assertEqual(observed, set(contract.TASKS))

    def test_staging_unique_sha_and_owned_cleanup(self):
        _, _, index = self.fixture()
        root = self.folder / "samsone_speech356m_stage"
        with redirect_stdout(io.StringIO()):
            report = staging.stage(index, root, "token", 2)
        self.assertEqual(report["files"], 9)
        for row in materialize.read_jsonl(index / "staging_files.jsonl"):
            path = root / row["staging_relative_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])
        with self.assertRaisesRegex(ValueError, "ownership"):
            staging.cleanup(root, "wrong")
        self.assertTrue(root.exists())
        staging.cleanup(root, "token")
        self.assertFalse(root.exists())

    def test_staging_detects_same_stat_content_change_and_space_shortage(self):
        _, _, index = self.fixture()
        row = next(materialize.read_jsonl(index / "staging_files.jsonl"))
        path = Path(row["path"])
        original, before = path.read_bytes(), path.stat()
        altered = bytearray(original); altered[-1] ^= 1
        path.write_bytes(altered)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        root = self.folder / "samsone_speech356m_bad"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "content changed"):
            staging.stage(index, root, "bad", 1)
        self.assertFalse((root / ".complete.json").exists())
        staging.cleanup(root, "bad")
        self.assertEqual(path.read_bytes(), altered)
        root = self.folder / "samsone_speech356m_space"
        with patch.object(staging.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(RuntimeError, "space"):
                staging.stage(index, root, "space")
        staging.cleanup(root, "space")

    def test_mapping_index_and_initialization_copy_protection(self):
        _, _, index = self.fixture()
        path = index / "records.jsonl"
        with path.open("ab") as handle:
            handle.write(b"{}\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            data.verify_index(index)
        self.assertEqual((contract.PACKAGE / "initialization.py").read_bytes(),
                         (contract.PACKAGE.parent / "samsone356m_s2_full_finetune/initialization.py").read_bytes())
        protected = json.loads((contract.PACKAGE / "parent_sources.json").read_text())["protected_sha256"]
        self.assertTrue(all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha for p, sha in protected.items()))

    def test_two_real_gloo_ranks_ga8_clipping_staging_and_full_resume(self):
        args, out, index = self.fixture(daily_quota=28)  # 33 draws; GBS32 + one real row.
        seal = data.verify_index(index)
        g = contract.geometry(33, 2, 2, 8)
        g["checkpoint_steps"] = [1, 2]  # Test-only short full-state save horizon.
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["training_manifest"],
             "audio_seal": seal["binding"]["audio_manifest"]}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(args.output_dir), "audio_dir": str(out),
                  "text_model_dir": str(self.text), "output_root": str(self.folder / "continuous"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "stage_workers": 2}
        def launch(value, stop=None):
            path = self.folder / "worker.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0",
                   "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": "2",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, logs = [], []
            try:
                for rank in range(2):
                    log = self.folder / f"gloo_{time.time_ns()}_{rank}.log"
                    stream = log.open("wb"); logs.append((stream, log))
                    command = [sys.executable, "-B", str(ROOT / "tests/samsone356m_speech_stage1_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)}, stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, logs):
                    self.assertEqual(process.wait(timeout=180), 0, log.read_text(encoding="utf-8", errors="replace")[-18000:])
                    if value.get("resume_checkpoint"):
                        contents = log.read_text(encoding="utf-8", errors="replace")
                        self.assertIn("EXACT_MODEL_ADAMW_RESTORE_PASS", contents)
                        self.assertIn("EXACT_RNG_RESTORE_PASS", contents)
            finally:
                for process in processes:
                    if process.poll() is None: process.kill()
                    process.wait()
                for stream, _ in logs: stream.close()
        launch(config)
        resumed = dict(config, output_root=str(self.folder / "resumed"))
        launch(resumed, stop=1)
        resumed.update(resume_checkpoint=str(Path(resumed["output_root"]) / "formal/checkpoints/model--step-1.ckpt"), resume_step=1)
        launch(resumed)
        saved = []
        for value in (config, resumed):
            root = Path(value["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["total_training_rows"], 33)
            self.assertEqual(report["epochs"], 1)
            metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["effective_global_batch"] for row in metrics], [32, 1])
            for row in metrics:
                self.assertLessEqual(row["gradient_l2_after_clip"], 1.00001)
                self.assertEqual(sum(m["rows"] for m in row["task_metrics"].values()), row["effective_global_batch"])
                self.assertEqual(row["audio_read_mode"], "local")
            saved.append(torch.load(root / "checkpoints/model--step-2.ckpt", weights_only=True))
        for name, expected in saved[0]["state_dict"].items():
            torch.testing.assert_close(saved[1]["state_dict"][name], expected, rtol=1e-5, atol=1e-8)
        for key, states in saved[0]["optimizer"]["state"].items():
            for name, expected in states.items():
                torch.testing.assert_close(saved[1]["optimizer"]["state"][key][name], expected, rtol=1e-5, atol=1e-8)

    def test_bash_preview_correct_new_route_and_parameters(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_speech_stage1_3090.sh"
        result = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for word in ("GBS128 micro2 GA8", "gpus=8", "dropout0 clip1", "stage1_400k_v3", "stage1_audio_v1"):
            self.assertIn(word, result.stdout)
        self.assertNotIn("s2_samsone_paths", result.stdout)

    def test_preflight_rejects_wrong_task_quotas_before_loading_weights(self):
        fake_index = {"source_counts": {"swbd": 1, "paraspeechcaps": 1, "dailytalk": 1}, "rows": 3}
        with patch.object(data, "build_index", return_value=self.folder / "index"), \
             patch.object(data, "verify_index", return_value=fake_index), \
             patch.object(model, "build", side_effect=AssertionError("weights must not be loaded")):
            with self.assertRaisesRegex(ValueError, "exactly SWBD240000"):
                preflight.prepare(SimpleNamespace(stage_workers=2, loader_workers=2,
                    data_dir=self.folder, audio_dir=self.folder, text_model_dir=self.text, index_cache_root=self.folder))

    def test_main_rejects_other_geometry_and_reports_original_failure(self):
        from contextlib import ExitStack, redirect_stderr
        config = {"output_root": str(self.folder / "error"),
                  "contract": {"geometry": contract.geometry(400000), "recipe": contract.RECIPE}}
        original_error = ValueError("original admission failure")
        captured = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["train", "--config", "fixture.json", "--stage-root", "/dev/shm/samsone_speech356m_fixture", "--stage-token", "fixture"]))
            stack.enter_context(patch.object(os, "environ", {**os.environ, "LOCAL_RANK": "0", "WORLD_SIZE": "8"}))
            stack.enter_context(patch.object(train, "load_sealed", return_value=config))
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
            stack.enter_context(patch.object(torch.cuda, "set_device"))
            stack.enter_context(patch.object(train.dist, "init_process_group"))
            stack.enter_context(patch.object(train.dist, "get_rank", return_value=0))
            destroyed = stack.enter_context(patch.object(train.dist, "destroy_process_group"))
            stack.enter_context(patch.object(train, "execute", side_effect=original_error))
            stack.enter_context(patch.object(train, "write_json", side_effect=OSError("output unavailable")))
            stack.enter_context(redirect_stderr(captured))
            bad = {**config, "contract": {**config["contract"], "geometry": contract.geometry(400000, 8, 2, 4)}}
            with patch.object(train, "load_sealed", return_value=bad):
                with self.assertRaisesRegex(ValueError, "GA8"):
                    train.main()
            with self.assertRaises(ValueError) as error:
                train.main()
            self.assertIs(error.exception, original_error)
            destroyed.assert_called_once()
        self.assertIn("output unavailable", captured.getvalue())

    def test_checkpoint_scheduler_inventory_and_frozen_mutations_refused(self):
        wrapped, _, _ = tiny_bundle(self.text)
        g = contract.geometry(400000)
        optimizer = preflight.build_optimizer(wrapped, g)
        for parameter in wrapped.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.ones_like(parameter) * .001
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = contract.lr_at(1, g)
        c = {"geometry": g, "recipe": contract.RECIPE}
        states = [checkpoint.rng_state(torch.device("cpu")) for _ in range(8)]
        value = checkpoint.payload(wrapped, optimizer, c, 1, states, model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(value, wrapped, optimizer, c), 1)
        for field, replacement in (("schema_version", 1), ("route", "old-s2"), ("cursor", [0, 2]),
                                   ("scheduler", {"completed_updates": 1, "next_lr": 1e-2})):
            changed = dict(value, **{field: replacement})
            with self.assertRaises(ValueError):
                checkpoint.validate(changed, wrapped, optimizer, c)
        changed = copy.deepcopy(value)
        changed["state_dict"]["audio_lm.sep_token"][0] += 1
        with self.assertRaisesRegex(ValueError, "frozen"):
            checkpoint.validate(changed, wrapped, optimizer, c)

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_speech_stage1_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 no_autocast", preview.stdout)
        self.assertIn("gpus=8", preview.stdout)
        for setting in ("GBS128 micro2 GA8", "warmup1e-6_max6e-5_min6e-6", "projector_and_LM32", "samsone_356m_model_bf16.ckpt"):
            self.assertIn(setting, preview.stdout)
        self.assertIn("data/SamsoneSpeech/stage1_400k_v3", preview.stdout)
        self.assertIn("samsone356m_speech_", preview.stdout)
        self.assertIn("epoch1", preview.stdout)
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
        self.assertIn("samsone356m_speech_stage1.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


if __name__ == "__main__":
    unittest.main()
