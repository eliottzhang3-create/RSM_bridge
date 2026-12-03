"""Real native FP32 forward/backward, sealed data, full trainer and Gloo resume."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from samsone_stage1 import common
common.vendor()
import torch
from samsone356m_s2_full_finetune import checkpoint, contract, data, model, preflight, staging, train
from samsone_s2_data_prepare.audio import AudioAuditor
import test_samsone_stage1 as stage_tests
import test_samsone_s2_data_prepare as prepare_tests
from samsone356m_s2_training_fixture import training_fixture


def tokenizer_files(folder):
    import shutil
    source = contract.PACKAGE / "assets/smollm2-360m"
    folder.mkdir()
    for file in source.glob("*.json"):
        shutil.copyfile(file, folder / file.name)
    return data.native_tokenizer(folder)


def tiny_bundle(text_dir, width=16, layers=32, attention="sdpa", wrap=True):
    from transformers import LlamaConfig, LlamaForCausalLM
    from samsone.models.multimodal.audio_lm import AudioLM
    from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
    from samsone.models.projectors import NonLinearProjector
    from samsone.data.preprocessing.audio.augmentation.wav_augmentations import ToMono, CropOrPad
    torch.manual_seed(1234)
    config = LlamaConfig(hidden_size=width, intermediate_size=2560 if width == 960 else 32,
        num_hidden_layers=layers, vocab_size=34111,
        num_attention_heads=15 if width == 960 else 2, num_key_value_heads=5 if width == 960 else 1,
        bos_token_id=0, eos_token_id=0, pad_token_id=0,
        tie_word_embeddings=True, use_cache=True)
    config._attn_implementation = attention
    lm = LlamaForCausalLM(config)
    text = HuggingFaceLM.__new__(HuggingFaceLM)
    torch.nn.Module.__init__(text)
    text.model, text.embedding_layer = lm, lm.get_input_embeddings()
    text.tokenizer, text.generation_config = data.native_tokenizer(text_dir), GenerationConfig()
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(384))
        def forward(self, features):
            x = features["input_features"] * self.weight
            return x, torch.ones(x.shape[:2], device=x.device)
    class Features:
        def __call__(self, wave, mask):
            # Explicit small feature/encoder fixture; real SoundFile/resample/
            # mono/crop and the entire native projector+32-block LM execute.
            return {"input_features": wave.mean().expand(1, 50, 384).clone() + .1}
    native = AudioLM(Encoder(), NonLinearProjector(384, width), text)
    wrapped = model.TrainingModel(native) if wrap else native
    instance = SimpleNamespace(model=native, to_mono=ToMono(), crop_or_pad=CropOrPad(480000),
                               feature_extractor=Features())
    return wrapped, instance, {"fixture": "width16 native32 LM, tiny encoder/features; full real tokenizer"}


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone-ft-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.token_dir = self.folder / "tokenizer"
        self.tokenizer = tokenizer_files(self.token_dir)

    def fixture(self, rows=9):
        f = training_fixture(self.folder, rows)
        index = data.build_index(f.output, self.token_dir, self.folder / "cache")
        return f, index

    def batch(self):
        f, index = self.fixture(2)
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.token_dir)
        dataset = data.AudioDataset(records, instance)
        return wrapped, data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)

    def test_native_text_source_copy_only_changes_namespace(self):
        manifest = json.loads((contract.PACKAGE / "native_sources.json").read_text())
        source = Path(json.loads((common.PACKAGE / "upstream_manifest.json").read_text())["local_reference"])
        for entry in manifest["files"]:
            raw, current = (source / entry["source"]).read_bytes(), (contract.PACKAGE / entry["target"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["source_sha256"])
            expected = raw.replace(b"from samsone.data.preprocessing.text import TextPreprocessor",
                                   b"from .native_preprocessing import TextPreprocessor")
            self.assertEqual(current, expected)

    def test_lr_endpoints_three_epochs_and_exact_production_shards(self):
        g = contract.geometry(272824)
        self.assertEqual(g["total_steps"], 12789)
        self.assertEqual((g["world_size"], g["microbatch"], g["accumulation"], g["global_batch_size"]), (4, 2, 8, 64))
        self.assertEqual((g["steps_per_epoch"], g["warmup_steps"], g["last_update_rows"]), (4263, 640, 56))
        self.assertEqual(g["checkpoint_steps"], [2132, 4263, 6395, 8526, 10658, 12789])
        full = [train.update_indices(list(range(64)), 0, r, g) for r in range(4)]
        self.assertTrue(all([len(x) for x in rank] == [2] * 8 for rank in full))
        tail = [train.update_indices(list(range(272824)), 4262, r, g) for r in range(4)]
        self.assertTrue(all([len(x) for x in rank] == [2] * 7 for rank in tail))
        self.assertEqual(contract.cursor(12789, g), (3, 0))
        self.assertEqual(contract.lr_at(0, g), 1e-6)
        self.assertEqual(contract.lr_at(g["warmup_steps"]-1, g), 1e-5)
        self.assertEqual(contract.lr_at(g["total_steps"]-1, g), 1e-6)
        self.assertEqual(contract.cursor(g["steps_per_epoch"], g), (1, 0))
        for count in (1, 7, 8, 15, 16, 17, 55, 56, 63, 64, 65, 272824):
            g = contract.geometry(count)
            order = train.epoch_order(count, 0)
            rows = [x for u in range(g["steps_per_epoch"]) for r in range(4)
                    for ids in train.update_indices(order, u, r, g) for x in ids]
            self.assertEqual(sorted(rows), list(range(count)))
            self.assertEqual(len(rows), len(set(rows)))
        self.assertNotEqual(train.epoch_order(100, 0), train.epoch_order(100, 1))

    def test_native_tokens_answer_eos_and_no_truncation(self):
        text = data.text_dataset(self.tokenizer)
        row = prepare_tests.s2_row("test")
        value = data.encode_record(row, text)
        self.assertFalse(value["pre"])
        self.assertEqual(value["post"][-1], 0)
        self.assertEqual(value["post"].count(0), 1)
        self.assertEqual(sum(value["response"]), len(text.tokenizer("a) car<|endoftext|>")["input_ids"]))
        with self.assertRaisesRegex(ValueError, "no truncation"):
            data.encode_record(dict(row, input="verylong " * 600), text)

    def test_index_is_stat_only_reusable_and_damage_detected(self):
        f, index = self.fixture(2)
        before = {p: p.read_bytes() for p in index.iterdir()}
        with patch("samsone_stage1.audio.load_audio", side_effect=AssertionError("no decode during indexing")):
            self.assertEqual(data.build_index(f.output, self.token_dir, self.folder / "cache"), index)
        self.assertEqual(before, {p: p.read_bytes() for p in index.iterdir()})
        (index / "records.jsonl").write_bytes(before[index / "records.jsonl"] + b"changed")
        with self.assertRaisesRegex(ValueError, "index artifact changed"):
            data.verify_index(index)

    def test_cpu_admission_real_index_and_explicit_tiny_constructor_fixture(self):
        f, _ = self.fixture(2)
        from transformers import LlamaConfig
        init = self.folder / "initial.ckpt"
        bundle = tiny_bundle(self.token_dir)
        torch.save({"state_dict": bundle[0].state_dict()}, init)
        bundle[2]["checkpoint_sha256"] = contract.identity(init)["sha256"]
        args = SimpleNamespace(data_dir=f.output, text_model_dir=str(self.token_dir), checkpoint=init,
            whisper_dir=str(common.WHISPER_CONFIG_DIR), index_cache_root=self.folder / "admission-cache",
            output_root=self.folder / "new-output", config_output=self.folder / "admission.json",
            resume_checkpoint=None, stage_workers=2, loader_workers=2)
        with patch.object(model, "build", return_value=bundle), \
             patch("samsone_stage1.audio.load_audio", side_effect=AssertionError("no admission audio decode")):
            value = preflight.prepare(args)
        self.assertEqual(value["status"], "READY_FOR_GPU")
        self.assertEqual(value["contract"]["geometry"]["rows"], 2)
        self.assertEqual(value["contract"]["recipe"]["dtype"], "float32")
        self.assertEqual(contract.load_sealed(args.config_output)["status"], "READY_FOR_GPU")
        args.output_root.mkdir()
        (args.output_root / "user-file").write_text("preserve")
        with patch.object(model, "build", return_value=bundle):
            with self.assertRaisesRegex(ValueError, "empty output"):
                preflight.prepare(args)

    def test_actual_native_fp32_mask_forward_gradients_and_frozen_state(self):
        wrapped, batch = self.batch()
        initial = model.frozen_digest(wrapped)
        wrapped.eval()
        probe = model.source_probe(wrapped, batch)
        self.assertEqual(probe["native_labels_eos_sep"], "PASS")
        wrapped.train()
        optimizer = preflight.build_optimizer(wrapped, contract.geometry(12800))
        before = {n: p.detach().clone() for n, p in wrapped.named_parameters() if p.requires_grad}
        loss = wrapped(batch)
        loss.backward()
        audit = model.gradient_audit(wrapped, detailed=True)
        self.assertTrue(all(value > 0 for value in audit["roles"].values()))
        embedding = wrapped.audio_lm.text_model.embedding_layer.weight
        self.assertIs(embedding, wrapped.audio_lm.text_model.model.lm_head.weight)
        self.assertFalse(embedding.requires_grad)
        self.assertIsNone(embedding.grad)
        self.assertFalse(any(p is embedding for group in optimizer.param_groups for p in group["params"]))
        optimizer.step()
        self.assertEqual(initial, model.frozen_digest(wrapped))
        self.assertTrue(all(p.dtype == torch.float32 for p in wrapped.parameters()))
        self.assertTrue(all(not m.training for m in wrapped.audio_lm.audio_encoder.modules()))
        self.assertTrue(any(not torch.equal(before[n], p) for n, p in wrapped.named_parameters() if n in before and n.startswith("audio_lm.projector.")))
        self.assertTrue(any(not torch.equal(before[n], p) for n, p in wrapped.named_parameters() if n in before and n.startswith("audio_lm.text_model.")))
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], .01)
        self.assertEqual(len(optimizer.param_groups), 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, "FP32"):
                wrapped(batch)

    def test_native_release_bf16_load_is_exact_fp32_and_new_payload_is_inference_loadable(self):
        wrapped, batch = self.batch()
        from samsone_stage1.runtime import load_checkpoint
        path = self.folder / "init.ckpt"
        torch.save({"state_dict": {k: v.to(torch.bfloat16) for k, v in wrapped.state_dict().items()}}, path)
        original = torch.load(path, weights_only=True)["state_dict"]
        load_checkpoint(wrapped.audio_lm, path)
        for key, value in wrapped.state_dict().items():
            self.assertTrue(torch.equal(value, original[key].float()))
        g = contract.geometry(2, 1, 1, 1)
        c = {"geometry": g}
        optimizer = preflight.build_optimizer(wrapped, g)
        wrapped(batch).backward()
        optimizer.step()
        for group in optimizer.param_groups: group["lr"] = contract.lr_at(1, g)
        value = checkpoint.payload(wrapped, optimizer, c, 1, [checkpoint.rng_state(torch.device("cpu"))], model.frozen_digest(wrapped))
        checkpoint.save(path, value)
        self.assertEqual(checkpoint.validate(torch.load(path, weights_only=True), wrapped, optimizer, c), 1)
        target, _, _ = tiny_bundle(self.token_dir)
        load_checkpoint(target.audio_lm, path)
        self.assertTrue(all(torch.equal(v, target.state_dict()[k]) for k, v in wrapped.state_dict().items()))
        for field, bad in (("precision", "bfloat16"), ("total_step", 0), ("random_state_by_rank", [])):
            broken = dict(value, **{field: bad})
            with self.assertRaises(ValueError): checkpoint.validate(broken, wrapped, optimizer, c)
        broken = copy.deepcopy(value)
        broken["state_dict"]["audio_lm.sep_token"][0] += 1
        with self.assertRaisesRegex(ValueError, "frozen"):
            checkpoint.validate(broken, wrapped, optimizer, c)
        for mutate in (
            lambda x: x["optimizer"]["param_groups"][0].update(weight_decay=0.),
            lambda x: x["optimizer"]["param_groups"][0].update(lr=.1),
            lambda x: x["optimizer"]["state"].pop(next(iter(x["optimizer"]["state"]))),
            lambda x: x["random_state_by_rank"][0].update(numpy=[]),
            lambda x: x["state_dict"]["audio_lm.text_model.model.lm_head.weight"][0].add_(1),
            lambda x: x["state_dict"]["audio_lm.text_model.model.model.embed_tokens.weight"][0].add_(1),
        ):
            broken = copy.deepcopy(value)
            # torch.save preserves tied aliases; clone only the chosen alias to
            # model a corrupted independently stored embedding/head entry.
            broken["state_dict"]["audio_lm.text_model.model.lm_head.weight"] = broken["state_dict"]["audio_lm.text_model.model.lm_head.weight"].clone()
            mutate(broken)
            with self.assertRaises(ValueError): checkpoint.validate(broken, wrapped, optimizer, c)

    def test_bad_audio_reports_sample_identity_and_never_substitutes(self):
        f, index = self.fixture(2)
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.token_dir)
        f.mcqwav.write_bytes(b"nonempty corrupt file")
        with self.assertRaisesRegex(RuntimeError, "sample_key=mcq"):
            data.AudioDataset(records, instance)[0]

    def test_staging_raw_copy_switch_input_and_ownership(self):
        f, index = self.fixture(2)
        records = data.Records(index)
        self.addCleanup(records.close)
        root = self.folder / "owned-stage"
        with patch.object(staging, "validate_root", lambda value: Path(value)), \
             patch.object(staging.shutil, "disk_usage", return_value=SimpleNamespace(free=2**50)), \
             patch.object(staging, "remaining_memory", return_value=None):
            producer = staging.Stager(records, root, "test", 2)
            producer.thread.join()
            self.assertIsNone(producer.error)
            self.assertTrue(producer.complete)
            for source in (f.avwav, f.mcqwav):
                self.assertEqual(source.read_bytes(), (root / staging.local_name(str(source.resolve()))).read_bytes())
            with self.assertRaises(ValueError): staging.cleanup(root, "someone-else")
            producer.close()
            staging.cleanup(root, "test")
            with patch.object(staging, "remaining_memory", return_value=0):
                with self.assertRaisesRegex(RuntimeError, "capacity"):
                    staging.Stager(records, root, "capacity", 2)
                staging.cleanup(root, "capacity")
            f.mcqwav.write_bytes(b"source changed after indexing")
            producer = staging.Stager(records, root, "changed", 2)
            producer.thread.join()
            self.assertIn("stat changed", producer.error)
            self.assertFalse(producer.complete)
            producer.close()
            staging.cleanup(root, "changed")
        for wrong in ("/tmp/any", "/dev/shm", "/dev/shm/other"):
            with self.assertRaises(ValueError): staging.validate_root(wrong)

    def test_staging_accepts_cross_node_ids_but_rejects_replacement_during_copy(self):
        f, index = self.fixture(2)
        records = data.Records(index)
        self.addCleanup(records.close)
        root = self.folder / "other-mount-stage"
        original_stat, original_copy = AudioAuditor.stat, staging.shutil.copyfile
        replaced = [False]
        def mounted(path):
            resolved, stamp = original_stat(path)
            return resolved, dict(stamp, device=stamp["device"] + 17,
                                  inode=stamp["inode"] + 29 + int(replaced[0]))
        with patch.object(staging, "validate_root", lambda value: Path(value)), \
             patch.object(staging.shutil, "disk_usage", return_value=SimpleNamespace(free=2**50)), \
             patch.object(staging, "remaining_memory", return_value=None), \
             patch.object(AudioAuditor, "stat", side_effect=mounted):
            producer = staging.Stager(records, root, "cross-node", 2)
            try:
                producer.thread.join()
                self.assertIsNone(producer.error)
                self.assertTrue(producer.complete)
                for source in (f.avwav, f.mcqwav):
                    self.assertEqual(source.read_bytes(), (root / staging.local_name(str(source.resolve()))).read_bytes())
                def copy_then_replace(*args, **kwargs):
                    result = original_copy(*args, **kwargs)
                    replaced[0] = True
                    return result
                with patch.object(staging.shutil, "copyfile", side_effect=copy_then_replace):
                    item = records[0]
                    with self.assertRaisesRegex(ValueError, "source changed/short raw copy"):
                        producer.copy((item["path"], item["stat"]))
            finally:
                producer.close()
                staging.cleanup(root, "cross-node")

    def test_failure_report_creates_early_directory_and_preserves_original_error(self):
        from contextlib import redirect_stderr
        import traceback
        config = {"output_root": str(self.folder / "not-yet-created")}
        try:
            raise ValueError("retained audio identity changed: original admission failure")
        except ValueError as original:
            failure_trace = traceback.format_exc()
            path = train.report_failure(config, 0, failure_trace)
            self.assertEqual(json.loads(path.read_text())["traceback"], failure_trace)
            self.assertEqual(json.loads(path.read_text())["rank"], 0)
            output = io.StringIO()
            with redirect_stderr(output), patch.object(train, "write_json", side_effect=PermissionError("read-only output")):
                self.assertIsNone(train.report_failure(config, 0, failure_trace))
            self.assertIn("failure report could not be written", output.getvalue())
            self.assertIn("PermissionError", output.getvalue())
            self.assertIs(sys.exc_info()[1], original)

    def test_main_keeps_admission_error_when_failure_report_write_also_fails(self):
        from contextlib import ExitStack, redirect_stderr
        config = {"output_root": str(self.folder / "early-failure"),
                  "contract": {"geometry": contract.geometry(272824)}}
        original = ValueError("original GPU admission file stat mismatch")
        captured = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["train", "--config", "fixture.json",
                "--stage-root", "/dev/shm/samsone_s2_ft_fixture", "--stage-token", "fixture"]))
            # Replace only the Python mapping during this mocked CLI test;
            # clearing/restoring the process environment loses empty Windows
            # Git-injected values and would corrupt unrelated delivery checks.
            stack.enter_context(patch.object(os, "environ", {**os.environ, "LOCAL_RANK": "0", "WORLD_SIZE": "4"}))
            stack.enter_context(patch.object(train, "load_sealed", return_value=config))
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
            stack.enter_context(patch.object(torch.cuda, "set_device"))
            stack.enter_context(patch.object(train.dist, "init_process_group"))
            stack.enter_context(patch.object(train.dist, "get_rank", return_value=0))
            destroy = stack.enter_context(patch.object(train.dist, "destroy_process_group"))
            stack.enter_context(patch.object(train, "execute", side_effect=original))
            stack.enter_context(patch.object(train, "write_json", side_effect=OSError("output unavailable")))
            stack.enter_context(redirect_stderr(captured))
            old = {**config, "contract": {"geometry": contract.geometry(272824, 8, 2, 4)}}
            with patch.object(train, "load_sealed", return_value=old):
                with self.assertRaisesRegex(ValueError, "4-GPU/micro2/GA8"):
                    train.main()
            with patch.object(os, "environ", {**os.environ, "WORLD_SIZE": "8"}):
                with self.assertRaisesRegex(RuntimeError, "4-GPU"):
                    train.main()
            with self.assertRaises(ValueError) as error:
                train.main()
            self.assertIs(error.exception, original)
            destroy.assert_called_once()
        self.assertIn("output unavailable", captured.getvalue())

    def test_metrics_resume_backups_partial_and_rejects_complete_corruption(self):
        path = self.folder / "metrics.jsonl"
        with self.assertRaises(ValueError): checkpoint.recover_metrics(path, 1)
        path.write_bytes(b'{"step":1}\n{"step":2}\n{"unfinished":')
        checkpoint.recover_metrics(path, 1)
        self.assertEqual(path.read_bytes(), b'{"step":1}\n')
        self.assertTrue(list(self.folder.glob("*.bak")))
        path.write_bytes(b'{"step":1}\nBAD\n')
        with self.assertRaises(ValueError): checkpoint.recover_metrics(path, 1)

    def test_four_real_gloo_ranks_full_production_loop_resume_exact(self):
        f, index = self.fixture(65)
        seal = data.verify_index(index)
        g = contract.geometry(65)  # Production four ranks, micro2/GA8; one-row tail with three empty ranks.
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["dataset_seal"]}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(f.output),
                  "text_model_dir": str(self.token_dir), "output_root": str(self.folder / "uninterrupted"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "stage_workers": 2}
        def launch(value, stop=None):
            path = self.folder / "worker_config.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0",
                   "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": str(g["world_size"]),
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, streams = [], []
            try:
                for rank in range(g["world_size"]):
                    log = self.folder / f"worker_{time_id()}_{rank}.log"
                    stream = log.open("wb")
                    streams.append((stream, log))
                    command = [sys.executable, "-B", str(ROOT / "tests/samsone356m_s2_full_finetune_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)}, stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, streams):
                    status = process.wait(timeout=120)
                    self.assertEqual(status, 0, log.read_text(encoding="utf-8", errors="replace")[-16000:])
                    if value.get("resume_checkpoint"):
                        contents = log.read_text(encoding="utf-8", errors="replace")
                        self.assertIn("EXACT_MODEL_ADAMW_RESTORE_PASS", contents)
                        self.assertIn("EXACT_RNG_RESTORE_PASS", contents)
                    if log == streams[0][1]:
                        self.assertIn("MOUNT_LOCAL_STAT_FIXTURE_PASS", log.read_text(encoding="utf-8", errors="replace"))
            finally:
                for process in processes:
                    if process.poll() is None: process.kill()
                    process.wait()
                for stream, _ in streams: stream.close()
        launch(config)
        resumed = dict(config, output_root=str(self.folder / "resumed"))
        launch(resumed, stop=1)
        resumed.update(resume_checkpoint=str(Path(resumed["output_root"]) / "formal/checkpoints/model--step-1.ckpt"), resume_step=1)
        launch(resumed)
        final = []
        for value in (config, resumed):
            root = Path(value["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["total_training_rows"], 195)
            self.assertEqual(report["epochs"], 3)
            self.assertEqual(report["geometry"], g)
            final.append(torch.load(root / "checkpoints/model--step-6.ckpt", weights_only=True))
        self.assertEqual(len(final[0]["random_state_by_rank"]), 4)
        def compare_continuation(expected, actual, label):
            # DDP rebuilds its reduction buckets after its first iteration.
            # Four-rank FP32 sums can round differently after a fresh reducer;
            # the worker separately verifies exact restoration before DDP.
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8,
                                       msg=lambda detail: label + "\n" + detail)
        for name, tensor in final[0]["state_dict"].items():
            compare_continuation(tensor, final[1]["state_dict"][name], name)
        for index, states in final[0]["optimizer"]["state"].items():
            for name, tensor in states.items():
                compare_continuation(tensor, final[1]["optimizer"]["state"][index][name], name)
        boundary = dict(config, output_root=str(self.folder / "resumed-boundary"))
        launch(boundary, stop=2)
        boundary.update(resume_checkpoint=str(Path(boundary["output_root"]) / "formal/checkpoints/model--step-2.ckpt"), resume_step=2)
        launch(boundary)
        last = torch.load(Path(boundary["output_root"]) / "formal/checkpoints/model--step-6.ckpt", weights_only=True)
        for expected, actual in zip(final[0]["random_state_by_rank"], last["random_state_by_rank"]):
            self.assertTrue(torch.equal(expected["torch"], actual["torch"]))
        diagnostics = {name: float((tensor - last["state_dict"][name]).abs().max())
                       for name, tensor in final[0]["state_dict"].items()
                       if not torch.equal(tensor, last["state_dict"][name])}
        print("FOUR_RANK_BOUNDARY_MODEL_MAX_ABS", max(diagnostics.values(), default=0.), flush=True)
        for name, tensor in final[0]["state_dict"].items():
            compare_continuation(tensor, last["state_dict"][name], name)
        moment_max = max(float((tensor - last["optimizer"]["state"][index][name]).abs().max())
                         for index, states in final[0]["optimizer"]["state"].items()
                         for name, tensor in states.items())
        print("FOUR_RANK_BOUNDARY_ADAMW_MAX_ABS", moment_max, flush=True)
        for index, states in final[0]["optimizer"]["state"].items():
            for name, tensor in states.items():
                compare_continuation(tensor, last["optimizer"]["state"][index][name], name)

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_full_finetune_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 no_autocast", preview.stdout)
        self.assertIn("gpus=4", preview.stdout)
        for setting in ("GBS64 micro2 GA8", "max_lr1e-5 min_lr1e-6", "projector_and_LM32", "samsone_356m_model_bf16.ckpt"):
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
        self.assertIn("--nproc_per_node=4", calls)
        self.assertIn("samsone356m_s2_full_finetune.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


def time_id():
    import time
    return time.time_ns()
