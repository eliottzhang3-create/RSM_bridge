"""Real sealed-v2 subset, byte/index integrity, no-audio and no-tokenizer acceptance."""
from __future__ import annotations

import builtins
import contextlib
import copy
import importlib.abc
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from test_samsone_spri_stage1_data_prepare import Fixture, audiomcq
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_spri_stage1_manifest_filter.filter import build, verify_dataset, iter_training_records


def snapshot(folder):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()}


def reseal(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in manifest["files"]:
        p = folder / name
        manifest["files"][name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest.pop("seal_sha256")
    manifest["seal_sha256"] = digest(manifest)
    write_json(folder / "manifest.json", manifest)


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="spri-filter-", dir=os.environ.get("RSMOL_TEST_TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)
        self.cot_audio = self.f.folder / "cot-only.wav"
        self.cot_audio.write_bytes(b"NOT AUDIO, DO NOT OPEN OR STAT DURING THE FILTER")
        cot = dict(audiomcq(), id="cot-only", audio_path="audiocaps_audios/cot-only.wav",
                   stageE_variant="audiomcq_cot", answer="b) train, because this is a train.")
        direct = dict(audiomcq(), id="direct-with-reasoning-words",
                      input="What is heard? Explain your reasoning. a) Car b) Because a train is approaching c) bird d) rain",
                      choices=["Car", "Because a train is approaching", "bird", "rain"],
                      answer="b) Because a train is approaching")
        self.f.rows.extend([cot, direct])
        self.f.save()
        with self.f.audit.open("a", encoding="utf-8", newline="") as handle:
            handle.write("audio_path\taudiocaps_audios/cot-only.wav\texists\t" + str(self.cot_audio.resolve()) + "\n")
        self.parent_seal = self.f.run()
        self.output = self.f.folder / "filtered"
        self.before = snapshot(self.f.output)

    def run_filter(self, **kwargs):
        kwargs.setdefault("expected_input_rows", 8)
        kwargs.setdefault("expected_removed_rows", 2)
        with contextlib.redirect_stdout(io.StringIO()):
            return build(self.f.output, self.output, **kwargs)

    def test_exact_subset_bytes_offsets_maps_and_provenance(self):
        seal = self.run_filter()
        self.assertEqual(seal["rows"], 6)
        parent_lines = (self.f.output / "train.jsonl").read_bytes().splitlines(keepends=True)
        kept = [line for line in parent_lines if json.loads(line)["original_view"] != "audiomcq_cot"]
        self.assertEqual((self.output / "train.jsonl").read_bytes(), b"".join(kept))
        rows = list(iter_training_records(self.output, self.f.output))
        self.assertEqual([r["origin"]["source_row_index"] for r in rows], [0, 1, 2, 6, 7, 10])
        self.assertIn("Explain your reasoning.", rows[-1]["input"])
        self.assertIn("Because", rows[-1]["answer"])
        offsets = struct.unpack("<7Q", (self.output / "train.offsets.u64").read_bytes())
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets[-1], (self.output / "train.jsonl").stat().st_size)
        payload = (self.output / "train.jsonl").read_bytes()
        for i, line in enumerate(kept):
            self.assertEqual(payload[offsets[i]:offsets[i+1]], line)
        events = [json.loads(line) for line in (self.output / "provenance.jsonl").read_text().splitlines()]
        self.assertEqual([r["parent_train_row_index"] for r in events], list(range(8)))
        self.assertEqual([r["source_row_index"] for r in events if r["action"] == "excluded"], [8, 9])
        removed = [json.loads(line) for line in (self.output / "excluded.jsonl").read_text().splitlines()]
        self.assertEqual(len(removed), 2)
        self.assertTrue(all(r["row"]["original_view"] == "audiomcq_cot" for r in removed))
        report = json.loads((self.output / "dataset_report.json").read_text())
        self.assertEqual(report["retained_original_view_counts"], {"reasonaqa_oneaudio": 3, "audiomcq_mcq": 3})
        self.assertEqual(report["input_rows"], 8)
        self.assertEqual(report["excluded_rows"], 2)
        self.assertEqual(report["inherited_parent_excluded_rows"], 3)
        self.assertEqual(report["unique_audio_files"], 1)
        self.assertEqual(report["unique_audio_bytes"], self.f.audio.stat().st_size)
        self.assertEqual(len((self.output / "audio_audit.jsonl").read_bytes().splitlines()), 1)
        self.assertEqual((self.output / "issues.jsonl").read_bytes(), b"")
        self.assertEqual(self.before, snapshot(self.f.output))

    def test_no_audio_open_stat_tokenization_or_ml_during_build_verify_reuse(self):
        audio_paths = {os.path.normcase(os.path.abspath(p)) for p in (self.f.audio, self.cot_audio)}
        def guard(function):
            def call(path, *args, **kwargs):
                if not isinstance(path, int) and os.path.normcase(os.path.abspath(path)) in audio_paths:
                    raise AssertionError("filter accessed an audio file: " + str(path))
                return function(path, *args, **kwargs)
            return call
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"torch", "transformers", "torchaudio", "numpy", "soundfile", "librosa", "tokenizers"}:
                    raise AssertionError("forbidden filter import: " + fullname)
        reject = Reject()
        sys.meta_path.insert(0, reject)
        try:
            with patch("io.open", guard(io.open)), patch("builtins.open", guard(builtins.open)), patch("os.open", guard(os.open)), patch.object(Path, "stat", guard(Path.stat)):
                self.run_filter()
                verify_dataset(self.output, self.f.output)
                output_before = snapshot(self.output)
                self.run_filter()
                self.assertEqual(output_before, snapshot(self.output))
        finally:
            sys.meta_path.remove(reject)

    def test_missing_original_audio_and_historical_inputs_are_not_needed(self):
        self.f.audio.unlink()
        self.cot_audio.unlink()
        self.f.source.unlink()
        self.f.audit.unlink()
        self.assertEqual(self.run_filter()["rows"], 6)
        self.assertEqual(verify_dataset(self.output)["rows"], 6)

    def test_production_count_defaults_reject_other_dataset_and_do_not_publish(self):
        with self.assertRaisesRegex(ValueError, "counts"):
            with contextlib.redirect_stdout(io.StringIO()):
                build(self.f.output, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name(self.output.name + ".filter.lock").exists())
        self.assertTrue(list(self.f.folder.glob("filtered.building-*/failure.json")))

    def test_corrupt_parent_file_rejected(self):
        with (self.f.output / "train.jsonl").open("ab") as handle:
            handle.write(b" ")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.run_filter()
        self.assertFalse(self.output.exists())

    def test_inconsistent_original_cot_marker_rejected_even_with_resealed_parent(self):
        p = self.f.output / "train.jsonl"
        lines = p.read_bytes().splitlines(keepends=True)
        row = json.loads(lines[-2])
        row["cot_target_replaced_with_direct_answer"] = False
        lines[-2] = (json.dumps(row) + "\n").encode()
        p.write_bytes(b"".join(lines))
        reseal(self.f.output)
        with self.assertRaisesRegex(ValueError, "conversion flag"):
            self.run_filter()
        self.assertFalse(self.output.exists())

    def test_child_reordering_rejected_even_after_resealing(self):
        self.run_filter()
        p = self.output / "train.jsonl"
        lines = p.read_bytes().splitlines(keepends=True)
        lines[0], lines[1] = lines[1], lines[0]
        p.write_bytes(b"".join(lines))
        reseal(self.output)
        with self.assertRaisesRegex(ValueError, "exact parent selection"):
            verify_dataset(self.output, self.f.output)

    def test_forged_child_report_rejected_even_after_resealing(self):
        self.run_filter()
        p = self.output / "dataset_report.json"
        report = json.loads(p.read_text())
        report["unique_audio_files"] += 1
        write_json(p, report)
        reseal(self.output)
        with self.assertRaisesRegex(ValueError, "reports/row count"):
            verify_dataset(self.output, self.f.output)

    def test_unknown_output_overlap_and_lock_refuse_overwrite(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            build(self.f.output, self.f.output / "child")
        lock = self.output.with_name(self.output.name + ".filter.lock")
        lock.write_text("another-owner")
        with self.assertRaises(FileExistsError):
            self.run_filter()
        self.assertEqual(lock.read_text(), "another-owner")
        lock.unlink()
        self.output.mkdir()
        marker = self.output / "user-data"
        marker.write_text("keep")
        with self.assertRaises(FileNotFoundError):
            self.run_filter()
        self.assertEqual(marker.read_text(), "keep")

    def test_real_cli_without_ml_or_tokenizer_imports(self):
        guard = self.f.folder / "guarded_cli.py"
        guard.write_text(
            "import importlib.abc, runpy, sys\n"
            "class Reject(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self, fullname, path=None, target=None):\n"
            "  if fullname.split('.')[0] in {'torch','transformers','tokenizers','numpy','soundfile','librosa','torchaudio'}: raise RuntimeError('forbidden import: '+fullname)\n"
            "sys.meta_path.insert(0, Reject())\n"
            "runpy.run_module('samsone_spri_stage1_manifest_filter', run_name='__main__')\n", encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        args = [sys.executable, "-B", str(guard), "--input-dir", str(self.f.output), "--output-dir", str(self.output),
                "--expected-input-rows", "8", "--expected-removed-rows", "2"]
        for extra, event in ((["--check-args"], "SPRI_S1_FILTER_ARGUMENTS"), ([], "SPRI_S1_FILTER_PASS"),
                             (["--verify-only"], "SPRI_S1_FILTER_VERIFIED")):
            result = subprocess.run(args + extra, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(event, result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
