"""Full metadata coverage, original CoT, unchanged choices and no audio/length work."""
from __future__ import annotations

import builtins
from contextlib import redirect_stdout
import copy
import importlib.abc
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from test_samsone_spri_stage1_data_prepare import Fixture, audiomcq
from test_samsone_spri_stage1_manifest_filter import snapshot, reseal
from samsone_spri_stage1_data_prepare.io_utils import write_json
from samsone_spri_stage1_manifest_filter.filter import build as filter_v3
from samsone_spri_stage1_manifest_merge.merge import build, verify_dataset, records, FORMAT


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="spri-merge-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.f = Fixture(self.folder)
        self.new_audio = self.folder / "unavailable-open-recording.wav"
        self.f.rows[3]["filepath1_original"] = "AudioCapsLarger/train/new-open.wav"
        self.f.rows[3]["answer"] = "A Complete OPEN answer with Case. " * 1500
        # These were excluded before tokenization by v2's common two-audio rule.
        audio_dual = dict(audiomcq(), input="Compare the first and second audio. a) Car b) train c) bird d) rain")
        cot_dual = dict(audio_dual, stageE_variant="audiomcq_cot", answer="b) train, because " + "FULL reasoning with Case. " * 1000)
        self.f.rows += [audio_dual, cot_dual, copy.deepcopy(self.f.rows[6])]
        self.f.save()
        with self.f.audit.open("a", encoding="utf-8", newline="") as handle:
            handle.write("filepath1_original\tAudioCapsLarger/train/new-open.wav\texists\t" + str(self.new_audio.resolve()) + "\n")
        self.f.run()
        self.v3 = self.folder / "v3"
        with redirect_stdout(io.StringIO()):
            filter_v3(self.f.output, self.v3, expected_input_rows=7, expected_removed_rows=1)
        self.output = self.folder / "v4"
        self.before2, self.before3 = snapshot(self.f.output), snapshot(self.v3)

    def merge(self, **kwargs):
        kwargs.setdefault("expected_input_rows", 12)
        kwargs.setdefault("expected_base_rows", 6)
        kwargs.setdefault("expected_excluded_reasonaqa", 1)
        with redirect_stdout(io.StringIO()):
            return build(self.f.output, self.v3, self.output, **kwargs)

    def test_complete_original_coverage_full_cot_choices_and_offsets(self):
        seal = self.merge()
        self.assertEqual(seal["rows"], 11)
        lines = (self.output / "train.jsonl").read_bytes().splitlines(keepends=True)
        rows = [json.loads(line) for line in lines]
        indices = [r["origin"]["source_row_index"] for r in rows]
        self.assertEqual(indices, [0,1,2,3,4,6,7,8,9,10,11])
        self.assertEqual(len({r["sample_key"] for r in rows}), 11)
        merged = dict(zip(indices, rows))
        for base, _ in records(self.v3 / "train.jsonl"):
            new = merged[base["origin"]["source_row_index"]]
            for key in ("input", "answer", "choices", "gold_option_index", "gold_letter", "shuffle", "text_audit", "original_metadata"):
                self.assertEqual(new[key], base[key])
        for index in (3,4,8,9,10):
            self.assertEqual(merged[index]["input"], self.f.rows[index]["input"])
            self.assertEqual(merged[index]["answer"], self.f.rows[index]["answer"])
            self.assertNotIn("text_audit", merged[index])
        self.assertEqual(merged[8]["view"], "audiomcq_cot")
        self.assertEqual(merged[10]["view"], "audiomcq_cot")
        self.assertEqual(merged[9]["gold_option_index"], 1)
        self.assertEqual(merged[9]["gold_choice"], "train")
        self.assertEqual(merged[10]["gold_letter"], "b")
        self.assertGreater(len(merged[10]["answer"]), 20000)
        self.assertEqual(merged[3]["view"], "reasonaqa_open_qa")
        self.assertEqual(merged[4]["view"], "reasonaqa_caption")
        self.assertEqual(merged[6]["original_metadata"], merged[11]["original_metadata"])
        self.assertNotEqual(merged[6]["sample_key"], merged[11]["sample_key"])
        offsets = struct.unpack("<12Q", (self.output / "train.offsets.u64").read_bytes())
        payload = b"".join(lines)
        for i, line in enumerate(lines):
            self.assertEqual(payload[offsets[i]:offsets[i+1]], line)
        self.assertEqual(offsets[-1], len(payload))
        events = [r for r, _ in records(self.output / "provenance.jsonl")]
        self.assertEqual([r["source_row_index"] for r in events], list(range(12)))
        self.assertEqual([r["source_row_index"] for r in events if r["action"] == "excluded"], [5])
        report = json.loads((self.output / "dataset_report.json").read_text())
        self.assertEqual(report["merge_operation_counts"], {"kept_v3": 6, "restored_v2_full_cot": 1,
                         "restored_reasonaqa_open_or_caption": 2, "restored_audiomcq_excluded": 2})
        self.assertEqual(report["retained_view_counts"]["audiomcq_cot"], 2)
        self.assertEqual(report["duplicate_merge_rows"], 0)
        self.assertFalse(report["length_filter_applied"])
        self.assertEqual(report["paths_without_size_audit"], 1)
        self.assertIsNone(report["unique_audio_bytes"])
        self.assertEqual(self.before2, snapshot(self.f.output))
        self.assertEqual(self.before3, snapshot(self.v3))

    def test_no_original_audio_open_stat_length_tokenizer_or_ml(self):
        targets = {os.path.normcase(os.path.abspath(p)) for p in (self.f.audio, self.new_audio)}
        def guard(function):
            def call(path, *args, **kwargs):
                if not isinstance(path, int) and os.path.normcase(os.path.abspath(path)) in targets:
                    raise AssertionError("merge accessed original recording: " + str(path))
                return function(path, *args, **kwargs)
            return call
        class Reject(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"torch", "transformers", "torchaudio", "soundfile", "numpy", "tokenizers", "librosa"}:
                    raise AssertionError("forbidden merge import: " + fullname)
        reject = Reject()
        sys.meta_path.insert(0, reject)
        try:
            with patch("io.open", guard(io.open)), patch("builtins.open", guard(builtins.open)), patch("os.open", guard(os.open)), patch.object(Path, "stat", guard(Path.stat)):
                self.merge()
                with redirect_stdout(io.StringIO()): verify_dataset(self.output)
                before = snapshot(self.output)
                self.merge()
                self.assertEqual(before, snapshot(self.output))
        finally:
            sys.meta_path.remove(reject)

    def test_original_source_and_audio_not_needed_metadata_audit_can_relocate(self):
        relocated = self.folder / "relocated.tsv"
        shutil.copyfile(self.f.audit, relocated)
        self.f.audit.unlink()
        self.f.source.unlink()
        self.f.audio.unlink()
        self.assertEqual(self.merge(historical_audit=relocated)["rows"], 11)
        with redirect_stdout(io.StringIO()): self.assertEqual(verify_dataset(self.output)["rows"], 11)

    def test_resealed_duplicate_v3_row_blocked(self):
        p = self.v3 / "train.jsonl"
        lines = p.read_bytes().splitlines(keepends=True)
        lines[-1] = lines[0]
        p.write_bytes(b"".join(lines))
        reseal(self.v3)
        with self.assertRaisesRegex(ValueError, "duplicated/missing/changed"):
            self.merge()
        self.assertFalse(self.output.exists())

    def test_resealed_duplicate_output_row_blocked(self):
        self.merge()
        p = self.output / "train.jsonl"
        lines = p.read_bytes().splitlines(keepends=True)
        lines[-1] = lines[0]
        p.write_bytes(b"".join(lines))
        reseal(self.output)
        with self.assertRaisesRegex(ValueError, "exact source coverage"):
            with redirect_stdout(io.StringIO()): verify_dataset(self.output)

    def test_corrupt_parent_and_changed_audit_blocked(self):
        with self.f.audit.open("a", encoding="utf-8") as handle: handle.write("\n")
        with self.assertRaisesRegex(ValueError, "TSV differs"):
            self.merge()
        self.assertFalse(self.output.exists())
        with (self.f.output / "excluded.jsonl").open("ab") as handle: handle.write(b" ")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.merge()

    def test_forged_report_rejected_after_reseal(self):
        self.merge()
        p = self.output / "dataset_report.json"
        report = json.loads(p.read_text())
        report["duplicate_merge_rows"] = 7
        write_json(p, report)
        reseal(self.output)
        with self.assertRaisesRegex(ValueError, "report differs"):
            with redirect_stdout(io.StringIO()): verify_dataset(self.output)

    def test_missing_mapping_for_restored_row_blocks_instead_of_dropping_it(self):
        folder = self.folder / "missing-map-case"
        folder.mkdir()
        f = Fixture(folder)
        f.rows = copy.deepcopy(self.f.rows)
        f.save()
        # v2 never used the open-QA row, so this omission did not block v2.
        f.run()
        v3 = folder / "v3"
        with redirect_stdout(io.StringIO()):
            filter_v3(f.output, v3, expected_input_rows=7, expected_removed_rows=1)
            with self.assertRaisesRegex(ValueError, "source_row_index=3: missing/conflicting"):
                build(f.output, v3, folder / "v4", expected_input_rows=12,
                      expected_base_rows=6, expected_excluded_reasonaqa=1)
        self.assertFalse((folder / "v4").exists())

    def test_expected_count_failure_lock_and_unknown_output(self):
        with self.assertRaisesRegex(ValueError, "counts differ"):
            with redirect_stdout(io.StringIO()): build(self.f.output, self.v3, self.output)
        self.assertFalse(self.output.exists())
        lock = self.output.with_name(self.output.name + ".merge.lock")
        lock.write_text("other-owner")
        with self.assertRaises(FileExistsError): self.merge()
        self.assertEqual(lock.read_text(), "other-owner")
        lock.unlink()
        self.output.mkdir()
        marker = self.output / "existing-data"
        marker.write_text("keep")
        with self.assertRaises(FileNotFoundError): self.merge()
        self.assertEqual(marker.read_text(), "keep")

    def test_real_cli_without_tokenizer_and_audio_dependencies(self):
        guard = self.folder / "guarded.py"
        guard.write_text(
            "import importlib.abc,runpy,sys\n"
            "class Reject(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self,fullname,path=None,target=None):\n"
            "  if fullname.split('.')[0] in {'torch','transformers','torchaudio','soundfile','numpy','tokenizers','librosa'}: raise RuntimeError('forbidden import: '+fullname)\n"
            "sys.meta_path.insert(0,Reject())\n"
            "runpy.run_module('samsone_spri_stage1_manifest_merge',run_name='__main__')\n", encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        args = [sys.executable, "-B", str(guard), "--v2-dir", str(self.f.output), "--v3-dir", str(self.v3),
                "--output-dir", str(self.output), "--expected-input-rows", "12", "--expected-base-rows", "6",
                "--expected-excluded-reasonaqa", "1"]
        for extra, event in ((["--check-args"], "SPRI_S1_MERGE_ARGUMENTS"), ([], "SPRI_S1_MERGE_PASS"), (["--verify-only"], "SPRI_S1_MERGE_VERIFIED")):
            value = subprocess.run(args + extra, env=env, capture_output=True, text=True)
            self.assertEqual(value.returncode, 0, value.stderr)
            self.assertIn(event, value.stdout)


if __name__ == "__main__": unittest.main(verbosity=2)
