"""Real CPU metadata/tokenizer/stat/CLI tests; audio reads and ML imports forbidden."""
from __future__ import annotations

import builtins
from collections import Counter
import contextlib
import copy
import csv
import importlib.abc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/RSmol"))
from samsone_spri_stage1_data_prepare.audio import AudioAuditor
from samsone_spri_stage1_data_prepare.io_utils import digest, iter_rows, sha256_file, write_json
from samsone_spri_stage1_data_prepare.prepare import prepare, source_identity, diagnose_issues
from samsone_spri_stage1_data_prepare.schema import Excluded, normalize, transform
from samsone_spri_stage1_data_prepare.text import NativeTextAudit
from samsone_spri_stage1_data_prepare.verify import verify_dataset, iter_training_records

FORBIDDEN = {"torch", "transformers", "torchaudio", "soundfile", "numpy", "torchcodec", "librosa"}


class RejectML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            raise AssertionError("CPU manifest imported forbidden module: " + fullname)


def reason(question="What is heard?", choices=None, gold=1, subtype="AudioCaps-MCQ.json"):
    choices = choices or ["Car", "train", "bird", "rain"]
    return {"source": "reasonaqa_oneaudio", "stageE_variant": "reasonaqa_oneaudio", "subtype": subtype,
            "filepath1_original": "AudioCapsLarger/train/original.wav",
            "filepath1": "/nonexistent/processed/chunk1.wav", "filepath2": "/nonexistent/processed/chunk2.wav",
            "caption2": "", "input": question + " " + " ".join(f"{chr(65+i)}) {x}" for i, x in enumerate(choices)),
            "answer": f"{chr(65+gold)}) {choices[gold]}", "opaque": {"original": [True, "Case"]}}


def audiomcq(weak=False):
    return {"source": "audiomcq", "source_dataset": "AudioCaps", "id": "42",
            "stageE_variant": "audiomcq_mcq", "audio_contribution": "weak" if weak else "strong",
            "audio_path": "audiocaps_audios/original.wav", "choices": ["Car", "train", "bird", "rain"],
            "gold_letter": "b", "input": "What is heard? a) Car b) train c) bird d) rain", "answer": "b) train"}


class Fixture:
    def __init__(self, directory):
        self.folder = Path(directory)
        self.audio = self.folder / "nonempty but invalid audio.wav"
        self.audio.write_bytes(b"NOT_AUDIO: stat must not claim decode success")
        self.source, self.audit, self.output = self.folder / "historical.json", self.folder / "audit.tsv", self.folder / "prepared"
        self.text = Path(json.loads((ROOT / "code/RSmol/samsone_stage1/upstream_manifest.json").read_text())["local_reference"]) / "android/app/src/main/assets"
        yesno = dict(reason(), subtype="ClothoAQA.json", input="Is it raining? Answer only using yes or no.", answer="yes")
        openqa = dict(reason(), subtype="AudioCaps-Detail.json", input="Describe the sound.", answer="A car is moving.")
        caption = dict(reason(), subtype="Clotho.json", input="caption first audio", answer="The audio 1 is a car")
        dual = dict(reason(), filepath2_original="another.wav")
        self.rows = [reason(), yesno, reason("Is the engine running?", ["Yes", "No"], 0),
                     openqa, caption, dual, audiomcq(), audiomcq(True),
                     dict(audiomcq(), stageE_variant="audiomcq_cot", answer="Explanation then b) train")]
        self.save()
        with self.audit.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["field", "raw_path", "status", "resolved_path"], delimiter="\t")
            writer.writeheader()
            for field, path in (("filepath1_original", self.rows[0]["filepath1_original"]), ("audio_path", self.rows[6]["audio_path"])):
                writer.writerow({"field": field, "raw_path": path, "status": "exists", "resolved_path": str(self.audio.resolve())})

    def save(self):
        write_json(self.source, self.rows)

    def run(self, **kwargs):
        kwargs.setdefault("expected_s1_counts", dict(Counter(r.get("source_dataset") or r["source"] for r in self.rows)))
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(self.source, self.audit, self.text, self.output, **kwargs)

    def failed(self):
        return sorted(self.folder.glob(self.output.name + ".building-*"), key=lambda p: p.stat().st_mtime_ns)[-1]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="spri-s1-", dir=os.environ.get("RSMOL_TEST_TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)
        self.addCleanup(NativeTextAudit.check.cache_clear)

    def test_selection_gold_original_metadata_and_full_accounting(self):
        f = self.f
        initial = {str(p): sha256_file(p) for p in (f.source, f.audit, f.audio)}
        seal = f.run()
        rows = list(iter_training_records(f.output))
        self.assertEqual(seal["rows"], 6)
        self.assertEqual([r["origin"]["source_row_index"] for r in rows], [0, 1, 2, 6, 7, 8])
        for row in rows:
            self.assertEqual(row["original_metadata"], f.rows[row["origin"]["source_row_index"]])
            self.assertEqual(row["choices"][row["gold_option_index"]].strip().lower(), row["gold_choice"].strip().lower())
        self.assertEqual(rows[0]["gold_choice"], "train")
        for row in rows[1:]:
            self.assertFalse(row["shuffle"]["applied"])
            self.assertEqual(row["input"], row["original_metadata"]["input"])
            if not row["cot_target_replaced_with_direct_answer"]:
                self.assertEqual(row["answer"], row["original_metadata"]["answer"])
        self.assertEqual(rows[-1]["answer"], "b) train")
        self.assertTrue(rows[-1]["cot_target_replaced_with_direct_answer"])
        self.assertEqual(rows[1]["answer_mode"], "unlabelled_yes_no")
        self.assertIsNone(rows[1]["gold_letter"])
        self.assertEqual(rows[1]["answer"], "yes")
        self.assertEqual(len(list(iter_rows(f.output / "provenance.jsonl"))), len(f.rows))
        report = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(report["input_rows"], report["rows"] + report["excluded_rows"])
        self.assertEqual(report["excluded_rows"], 3)
        self.assertEqual(report["audiomcq_cot_rows_retained_with_direct_target"], 1)
        self.assertNotIn("audiomcq_cot_view", report["excluded_by_reason"])
        self.assertFalse(report["audio_content_read"])
        self.assertEqual(report["decode_status"], "NOT_CHECKED")
        self.assertEqual(initial, {str(p): sha256_file(p) for p in (f.source, f.audit, f.audio)})

    def test_no_audio_open_or_ml_import_in_prepare_verify_and_reuse(self):
        f = self.f
        original_io, original_builtin, original_os = io.open, builtins.open, os.open
        target = f.audio.resolve()
        def guard(function):
            def wrapped(path, *args, **kwargs):
                if not isinstance(path, int) and Path(path).resolve() == target:
                    raise AssertionError("audio content was opened")
                return function(path, *args, **kwargs)
            return wrapped
        reject = RejectML()
        sys.meta_path.insert(0, reject)
        try:
            with patch("io.open", guard(original_io)), patch("builtins.open", guard(original_builtin)), patch("os.open", guard(original_os)):
                f.run()
                verify_dataset(f.output, check_inputs=True)
                f.run()
        finally:
            sys.meta_path.remove(reject)
        self.assertFalse(FORBIDDEN & set(sys.modules))

    def test_duplicate_original_rows_retained_and_same_audio_different_question_kept(self):
        f = self.f
        f.rows += [copy.deepcopy(f.rows[0]), reason("What else is heard?")]
        f.save()
        self.assertEqual(f.run()["rows"], 8)
        rows = list(iter_rows(f.output / "train.jsonl"))
        self.assertEqual(rows[0]["shuffle"], rows[-2]["shuffle"])
        self.assertNotEqual(rows[0]["sample_key"], rows[-2]["sample_key"])

    def test_multi_audio_metadata_and_question_filtered_without_reading_old_chunks(self):
        f = self.f
        f.rows += [dict(reason(), input="Compare the first and second audio. A) Car B) train", answer="B) train"),
                   dict(audiomcq(), audio_path2="another original.wav")]
        f.save()
        f.run()
        exclusions = list(iter_rows(f.output / "excluded.jsonl"))
        self.assertEqual(len(exclusions), 5)
        self.assertTrue(any(e["reason"] == "question_requires_two_audio_recordings" for e in exclusions))
        self.assertEqual(len(list(iter_rows(f.output / "train.jsonl"))), 6)

    def test_missing_conflicting_and_unsuccessful_mapping_block_publication(self):
        for change in ("missing", "conflict", "failed"):
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir=self.temp.name) as temp:
                f = Fixture(temp)
                if change == "missing":
                    f.rows[0]["filepath1_original"] = "unmapped.wav"; f.save()
                else:
                    with f.audit.open("a", encoding="utf-8") as handle:
                        handle.write(f"filepath1_original\t{f.rows[0]['filepath1_original']}\texists\t{f.audio}.other\n")
                    if change == "failed":
                        f.audit.write_text(f.audit.read_text().replace("\texists\t", "\tmissing\t"))
                with self.assertRaisesRegex(ValueError, "rows blocked"):
                    f.run()
                self.assertFalse(f.output.exists())
                self.assertTrue((f.failed() / "failure.json").is_file())

    def test_successful_mapping_matches_legacy_ignore_failure_observations_and_strip_raw(self):
        f = self.f
        with f.audit.open("a", encoding="utf-8") as handle:
            handle.write(f"filepath1_original\t{f.rows[0]['filepath1_original']}\tmissing\t\n")
        f.rows[0]["filepath1_original"] = " " + f.rows[0]["filepath1_original"] + " "
        f.save()
        self.assertEqual(f.run()["rows"], 6)

    def test_cot_metadata_generates_answer_without_parsing_reasoning_and_preserves_every_row(self):
        f = self.f
        for i, answer in enumerate(("b) train, because a) car was rejected", "A long chain of thought, conclusion train")):
            f.rows.append(dict(audiomcq(), stageE_variant="audiomcq_cot", answer=answer, id=str(i)))
        f.save()
        self.assertEqual(f.run()["rows"], 8)
        rows = list(iter_rows(f.output / "train.jsonl"))
        cot = [r for r in rows if r["original_view"] == "audiomcq_cot"]
        self.assertEqual(len(cot), 3)
        self.assertTrue(all(r["answer"] == "b) train" for r in cot))
        self.assertTrue(all(r["choices"] == r["original_metadata"]["choices"] for r in cot))
        self.assertEqual([r["original_metadata"]["answer"] for r in cot[-2:]], [r["answer"] for r in f.rows[-2:]])

    def test_cot_contradictory_gold_blocks_without_dropping_row(self):
        raw = dict(audiomcq(), stageE_variant="audiomcq_cot", answer="a) Car, because it is loud")
        with self.assertRaisesRegex(ValueError, "CoT leading label contradicts"):
            transform(raw, 1234)

    def test_one_initial_stat_per_unique_recording_and_publication_recheck(self):
        f = self.f
        original = AudioAuditor.stat
        calls = []
        def counting(path):
            calls.append(str(path))
            return original(path)
        with patch.object(AudioAuditor, "stat", staticmethod(counting)):
            f.run()
        report = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(report["performance"]["unique_initial_stat_calls"], 1)
        self.assertEqual(report["performance"]["stat_cache_hits"], 5)
        self.assertGreater(len(calls), 1)  # final unique-file stat checks retained
        self.assertLess(len(calls), 6)

    def test_mapping_diagnostic_replays_only_issues_without_tokenizer(self):
        f = self.f
        f.rows[0]["filepath1_original"] = "missing.wav"; f.save()
        with self.assertRaises(ValueError):
            f.run()
        with patch.object(NativeTextAudit, "__init__", side_effect=AssertionError("no tokenization")), contextlib.redirect_stdout(io.StringIO()):
            result = diagnose_issues(f.failed() / "issues.jsonl", f.audit)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["current_results"], {"historical_mapping_missing_or_multiple_successes": 1})
        self.assertFalse(result["audio_content_read"])

    def test_failed_build_reuses_unchanged_tokens_but_cot_still_direct(self):
        f = self.f
        old = f.audit.read_text()
        f.audit.write_text(old.replace("audiocaps_audios/original.wav", "unmapped.wav"))
        with self.assertRaises(ValueError):
            f.run()
        failed = f.failed()
        f.audit.write_text(old)
        f.output = f.folder / "v2"
        check = NativeTextAudit.check
        calls = []
        def counting(auditor, prompt, answer):
            calls.append((prompt, answer))
            return check(auditor, prompt, answer)
        with patch.object(NativeTextAudit, "check", counting):
            self.assertEqual(f.run(reuse_building=failed)["rows"], 6)
        report = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(report["performance"]["reused_token_audits"], 3)
        self.assertEqual(len(calls), 3)
        verify_dataset(f.output, check_inputs=True)

    def test_old_v1_cache_restores_previously_excluded_cot_rows_and_preserves_build(self):
        f = self.f
        f.rows[0]["filepath1_original"] = "unmapped.wav"; f.save()
        with self.assertRaises(ValueError):
            f.run()
        failed = f.failed()
        # Explicit v1 artifact fixture: CoT was excluded and new schema fields
        # were absent; only unchanged source-bound tokens can be reused.
        rows = [r for r in iter_rows(failed / "train.jsonl") if r["original_view"] != "audiomcq_cot"]
        for row in rows:
            row["schema_version"] = "samsone134m_spri_stage1_mcq_single_recording_v1"
            row.pop("original_view"); row.pop("cot_target_replaced_with_direct_answer")
        (failed / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (failed / "audio_path_map.jsonl").write_text("".join(json.dumps({"sample_key": r["sample_key"], "audio_reference": r["audio_reference"],
            "resolved_path": r["resolved_path"], "row_sha256": digest(r)}) + "\n" for r in rows))
        report = json.loads((failed / "dataset_report.json").read_text()); report["rows"] = len(rows)
        write_json(failed / "dataset_report.json", report)
        snapshots = {p.name: sha256_file(p) for p in failed.iterdir() if p.is_file()}
        f.output = f.folder / "v2"
        with f.audit.open("a", encoding="utf-8") as handle:
            handle.write(f"filepath1_original\tunmapped.wav\texists\t{f.audio}\n")
        self.assertEqual(f.run(reuse_building=failed)["rows"], 6)
        self.assertEqual(snapshots, {p.name: sha256_file(p) for p in failed.iterdir() if p.is_file()})
        result = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(result["performance"]["reused_token_audits"], 4)
        self.assertEqual(result["audiomcq_cot_rows_retained_with_direct_target"], 1)

    def test_cache_rejects_changed_source_or_incomplete_old_artifacts(self):
        f = self.f
        f.rows[0]["filepath1_original"] = "unmapped.wav"; f.save()
        with self.assertRaises(ValueError):
            f.run()
        failed = f.failed()
        f.output = f.folder / "v2"
        (failed / "train.jsonl").write_text("")
        (failed / "audio_path_map.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "retained row count differs"):
            f.run(reuse_building=failed)

    def test_gold_metadata_and_direct_answer_body_must_agree(self):
        for updates in ({"gold_letter": "a"}, {"gold_option_index": 0}, {"answer": "A) train"}, {"answer": "B) train because it moves"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                transform(dict(reason(), **updates), 1234)

    def test_duplicate_option_text_preserves_original_gold_slot(self):
        raw = reason(choices=["train", "car", "train", "rain"], gold=2)
        row = transform(raw, 1234)
        self.assertTrue(row["duplicate_normalized_choices"])
        self.assertEqual(row["shuffle"]["new_to_old"][row["gold_option_index"]], 2)
        self.assertEqual(row["gold_choice"], "train")

    def test_positional_choice_or_question_keeps_exact_original_order_and_target(self):
        for raw in (reason(choices=["Car", "train", "bird", "All of the above"], gold=3),
                    reason("Is option A plausible?"),
                    reason(choices=["Car", "train", "None of the above", "rain"], gold=2)):
            row = transform(raw, 1234)
            self.assertEqual(row["shuffle"]["policy"], "positional_reference_original_order")
            self.assertFalse(row["shuffle"]["applied"])
            self.assertEqual(row["input"], raw["input"])
            self.assertEqual(row["answer"], raw["answer"])

    def test_audiomcq_whitespace_and_choices_remain_exact(self):
        raw = audiomcq()
        raw["choices"][0] = " Car"
        raw["input"] = raw["input"].replace("a) Car", "a)  Car")
        row = transform(raw, 1234)
        self.assertEqual(row["choices"], raw["choices"])
        self.assertEqual(row["input"], raw["input"])
        self.assertEqual(row["answer"], raw["answer"])

    def test_permutation_gold_synchronization_for_all_original_labels_and_sizes(self):
        for size in (2, 3, 4, 6, 8):
            for gold in range(size):
                raw = reason(choices=["sound " + str(i) for i in range(size)], gold=gold)
                row = transform(raw, 1234)
                self.assertEqual(row["gold_choice"], raw["answer"].split(") ", 1)[1])
                self.assertEqual(row["shuffle"]["new_to_old"][row["gold_option_index"]], gold)
                self.assertEqual(row, transform(raw, 1234))
                self.assertEqual(sorted(row["shuffle"]["new_to_old"]), list(range(size)))

    def test_unregistered_and_malformed_mcq_not_silently_excluded(self):
        for updates in ({"subtype": "unknown", "input": "open words"}, {"input": "Question A) x C) y"},
                        {"input": "Question A) x B) "}, {"source": "unknown"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError) as raised:
                transform(dict(reason(), **updates), 1234)
            self.assertNotIsInstance(raised.exception, Excluded)

    def test_overlength_and_embedded_eos_block_without_truncation(self):
        f = self.f
        f.rows[0] = reason(question="Question " * 800)
        f.rows[6]["input"] += " <|endoftext|>"
        f.save()
        with self.assertRaisesRegex(ValueError, "rows blocked"):
            f.run()
        self.assertFalse(f.output.exists())
        lengths = json.loads((f.failed() / "token_length_report.json").read_text())
        self.assertGreater(lengths["candidate_max_sequence_tokens"], 500)
        self.assertEqual(lengths["truncated_rows"], 0)
        issues = list(iter_rows(f.failed() / "issues.jsonl"))
        self.assertEqual(issues[0]["original_metadata"], f.rows[0])

    def test_zero_byte_missing_audio_and_audio_changes_block(self):
        f = self.f
        f.audio.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "rows blocked"):
            f.run()
        self.assertFalse(f.output.exists())
        f.audio.write_bytes(b"new nonempty bytes")
        f.output = f.folder / "changed"
        original = AudioAuditor.recheck
        def changing(auditor):
            f.audio.write_bytes(b"changed during stat audit")
            original(auditor)
        with patch.object(AudioAuditor, "recheck", changing), self.assertRaisesRegex(RuntimeError, "metadata changed"):
            f.run()
        self.assertFalse(f.output.exists())

    def test_source_counts_and_source_mutation_block(self):
        f = self.f
        with self.assertRaisesRegex(ValueError, "source counts differ"):
            f.run(expected_s1_counts={"wrong": 99})
        original = NativeTextAudit.recheck
        def change(auditor):
            f.source.write_text("[]")
            original(auditor)
        with patch.object(NativeTextAudit, "recheck", change), self.assertRaisesRegex(ValueError, "source metadata/tokenizer changed"):
            f.run()
        self.assertFalse(f.output.exists())

    def test_same_question_different_original_annotations_kept_with_warning(self):
        f = self.f
        f.rows.append(dict(f.rows[0], answer="A) Car"))
        f.save()
        self.assertEqual(f.run()["rows"], 7)
        rows = list(iter_rows(f.output / "train.jsonl"))
        self.assertEqual(rows[0]["gold_choice"], "train")
        self.assertEqual(rows[-1]["gold_choice"], "Car")
        report = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(report["warnings"]["cross_record_annotation_disagreement_original_target_preserved"], 1)
        verify_dataset(f.output, check_inputs=True)

    def test_clothoaqa_yes_no_annotator_disagreement_is_not_mapping_failure(self):
        f = self.f
        f.rows.append(dict(f.rows[1], answer="no")); f.save()
        self.assertEqual(f.run()["rows"], 7)
        rows = list(iter_rows(f.output / "train.jsonl"))
        yesno = [r for r in rows if r["answer_mode"] == "unlabelled_yes_no"]
        self.assertEqual([r["answer"] for r in yesno], ["yes", "no"])

    def test_readonly_reuse_seed_conflict_and_existing_unknown_output(self):
        f = self.f
        f.run()
        before = {p.name: sha256_file(p) for p in f.output.iterdir()}
        f.run()
        self.assertEqual(before, {p.name: sha256_file(p) for p in f.output.iterdir()})
        with self.assertRaisesRegex(ValueError, "other inputs/seed/code/policy"):
            f.run(seed=7)
        f.output = f.folder / "unknown"
        f.output.mkdir(); (f.output / "keep.txt").write_text("keep")
        with self.assertRaises(FileNotFoundError):
            f.run()
        self.assertEqual((f.output / "keep.txt").read_text(), "keep")

    def test_busy_lock_and_overlapping_output_protected(self):
        f = self.f
        lock = f.output.with_name(f.output.name + ".prepare.lock")
        lock.write_text("other")
        with self.assertRaises(FileExistsError):
            f.run()
        self.assertEqual(lock.read_text(), "other")
        f.output = f.source.parent
        with self.assertRaisesRegex(ValueError, "overlaps"):
            f.run()

    def test_resealed_wrong_gold_and_false_exclusion_rejected(self):
        f = self.f
        f.run()
        path = f.output / "train.jsonl"
        rows = list(iter_rows(path)); rows[0]["answer"] = "a) wrong"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.reseal(f.output, path.name)
        with self.assertRaisesRegex(ValueError, "supervision differs"):
            verify_dataset(f.output)

    def test_resealed_wrong_audio_map_and_provenance_coverage_rejected(self):
        f = self.f
        f.run()
        path = f.output / "audio_path_map.jsonl"
        rows = list(iter_rows(path)); rows[0]["resolved_path"] += ".other"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.reseal(f.output, path.name)
        with self.assertRaisesRegex(ValueError, "train/map/TSV"):
            verify_dataset(f.output)

    @staticmethod
    def reseal(folder, filename):
        path = folder / filename
        seal = json.loads((folder / "manifest.json").read_text())
        seal["files"][filename] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        seal.pop("seal_sha256"); seal["seal_sha256"] = digest(seal)
        write_json(folder / "manifest.json", seal)

    def test_cross_mount_device_inode_are_provenance_not_rejection(self):
        f = self.f
        f.run()
        original = AudioAuditor.stat
        def other_client(path):
            p, stamp = original(path)
            return p, {**stamp, "device": stamp["device"]+1, "inode": stamp["inode"]+1}
        with patch.object(AudioAuditor, "stat", other_client):
            verify_dataset(f.output, check_inputs=True)
        f.audio.write_bytes(b"different content length")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            verify_dataset(f.output)

    def test_check_args_and_verify_cli_without_tokenizer_or_ml_imports(self):
        f = self.f
        f.run()
        code = ("import sys; from samsone_spri_stage1_data_prepare.prepare import main; "
                "r=main(sys.argv[1:]); assert not ({'torch','numpy','tokenizers','transformers','torchaudio','soundfile','torchcodec'} & set(sys.modules)); raise SystemExit(r)")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"))
        for args in (["--check-args", "--s1-manifest", "does not exist"], ["--verify-only", "--output-dir", str(f.output)]):
            result = subprocess.run([sys.executable, "-B", "-c", code, *args], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_bash_wrapper_disables_cuda_and_preserves_arguments(self):
        f = self.f
        conda = f.folder / "conda with spaces/etc/profile.d/conda.sh"
        conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n', newline="\n")
        binaries = f.folder / "bin"; binaries.mkdir()
        capture = f.folder / "capture"
        fake = binaries / "python"
        fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CAPTURE"\n', newline="\n")
        fake.chmod(0o755)
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        env = dict(os.environ, RSMOL_CONDA_BASE=conda.parents[2].as_posix(), CAPTURE=capture.as_posix(), CUDA_VISIBLE_DEVICES="7")
        result = subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                                 "test", binaries.as_posix(), str(ROOT / "code/RSmol/prepare_samsone_spri_stage1_data.sh"), "--check-args", "--output-dir", "path with spaces"],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(capture.read_text().splitlines(), ["-B", "-u", "-m", "samsone_spri_stage1_data_prepare", "--check-args", "--output-dir", "path with spaces", "CUDA="])


class TokenTests(unittest.TestCase):
    def test_full_real_tokenizer_and_native_normalization_masks(self):
        folder = Path(json.loads((ROOT / "code/RSmol/samsone_stage1/upstream_manifest.json").read_text())["local_reference"]) / "android/app/src/main/assets"
        audit = NativeTextAudit(folder)
        for prompt, answer in (("What? A) CAR B) train", "B) train"), ("A---B###C    é中", "yes")):
            value = audit.check(prompt, answer)
            first = [audit.reverse[t] for t in audit.tokenizer.encode(normalize(prompt) + " answer: ").ids]
            second = [audit.reverse[t] for t in audit.tokenizer.encode(normalize(answer) + "<|endoftext|>").ids]
            self.assertEqual(value["prompt_token_ids_sha256"], digest(first))
            self.assertEqual(value["answer_token_ids_sha256"], digest(second))
            self.assertEqual(value["sequence_tokens"], 52 + len(first) + len(second))
            self.assertEqual(second[-1], 0)
            self.assertEqual(first.count(0) + second.count(0), 1)
        self.assertEqual(normalize("A    éB---###"), "a b-#")


if __name__ == "__main__":
    unittest.main(verbosity=2)
