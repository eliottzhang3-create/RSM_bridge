"""Real metadata/TSV/tokenizer/stat/publication checks; no production assets or audio reads."""
from __future__ import annotations

from collections import Counter
import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from mizar_s3_data_prepare.io_utils import digest, iter_rows, sha256_file, write_json
from samsone_ac_avqa_data_prepare.prepare import prepare
from samsone_ac_avqa_data_prepare.schema import FORMAT, normalize
from samsone_ac_avqa_data_prepare.text import NativeTextAudit
from samsone_ac_avqa_data_prepare.verify import verify_dataset, iter_training_records
from samsone_s2_data_prepare.audio import AudioAuditor
from test_samsone_s2_data_prepare import Fixture as S2Fixture


class Fixture:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.s2 = S2Fixture(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            self.s2.run()
        self.source = self.folder / "full_s1.json"
        self.audit = self.folder / "historical_union_input.tsv"
        shutil.copyfile(self.s2.audit, self.audit)
        upstream = json.loads((ROOT / "code/RSmol/samsone_stage1/upstream_manifest.json").read_text())
        self.text = Path(upstream["local_reference"]) / "android/app/src/main/assets"
        self.output = self.folder / "merged"
        s2 = self.s2.rows[0]
        direct = {"source": "audiomcq", "source_dataset": "AudioCaps", "id": "42",
                  "audio_path": self.s2.histories[0]["audio_path"], "stageE_variant": "audiomcq_mcq",
                  "audio_contribution": "strong", "question": s2["question"], "choices": s2["choices"],
                  "gold_letter": "a", "input": s2["input"], "answer": s2["answer"],
                  "opaque": {"preserve": [True, "Original Case"]}}
        self.rows = [dict(source="reasonaqa_oneaudio", source_dataset="reasonaqa_oneaudio", id="R"),
                     direct,
                     dict(direct, audio_contribution="weak", question="Other question?", input="Other question? a) Car b) train c) bird d) rain"),
                     dict(direct, stageE_variant="audiomcq_cot", answer="The car engine is audible. Therefore a) Car"),
                     dict(direct, id="43", question="Third question?", input="Third question? a) Car b) train c) bird d) rain")]
        self.save()

    def save(self):
        write_json(self.source, self.rows)

    def run(self, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(self.source, self.audit, self.s2.output, self.text, self.output,
                           expected_s1_counts=dict(Counter(r.get("source_dataset") or r["source"] for r in self.rows)), **options)

    def failed(self):
        folders = list(self.folder.glob("merged.building-*"))
        return folders[-1]


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ac-avqa-", dir=os.environ.get("RSMOL_TEST_TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)
        self.addCleanup(NativeTextAudit.check.cache_clear)

    def test_full_union_preserves_s2_all_views_and_exact_originals(self):
        f = self.f
        inputs = [f.source, f.audit, *f.s2.output.iterdir(), f.s2.avwav, f.s2.mcqwav]
        before = {str(p): sha256_file(p) for p in inputs}
        result = f.run()
        self.assertEqual(result["format"], FORMAT)
        rows = list(iter_training_records(f.output))
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["origin"]["stage"] for r in rows], ["s2", "s2", "s1", "s1", "s1"])
        self.assertEqual([r["original_metadata"] for r in rows[:2]], f.s2.rows[:2])
        self.assertEqual([r["original_metadata"] for r in rows[2:]], f.rows[2:])
        self.assertEqual([r["input"] for r in rows[2:]], [r["input"] for r in f.rows[2:]])
        self.assertEqual([r["answer"] for r in rows[2:]], [r["answer"] for r in f.rows[2:]])
        self.assertEqual(len({r["sample_key"] for r in rows}), 5)
        provenance = list(iter_rows(f.output / "provenance.jsonl"))
        self.assertEqual(len(provenance), 6)
        duplicates = list(iter_rows(f.output / "duplicates.jsonl"))
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["original_metadata"], f.rows[1])
        self.assertEqual(duplicates[0]["target_sample_key"], rows[0]["sample_key"])
        report = json.loads((f.output / "dataset_report.json").read_text())
        self.assertEqual(report["source_counts"], {"AudioCaps": 4, "AVQA": 1})
        self.assertEqual(report["reasonaqa_rows_retained"], 0)
        self.assertFalse(report["audio_content_read"])
        self.assertFalse(report["current_s2_only_loader_compatible"])
        self.assertEqual(before, {str(p): sha256_file(p) for p in inputs})

    def test_same_audio_different_questions_and_direct_cot_remain(self):
        self.f.run()
        rows = list(iter_rows(self.f.output / "train.jsonl"))
        ac = [r for r in rows if r["source"] == "audiomcq"]
        self.assertEqual(len(ac), 4)
        self.assertEqual(len({r["resolved_path"] for r in ac}), 1)
        self.assertEqual(sum(r["view"] == "audiomcq_cot" for r in ac), 1)
        self.assertEqual(sum(r["original_metadata"].get("audio_contribution") == "weak" for r in ac), 1)

    def test_dedup_is_conservative_and_not_audio_or_source_id_only(self):
        f = self.f
        f.rows.append(dict(f.rows[1], input=f.rows[1]["input"] + " Give the direct answer."))
        f.rows.append(copy.deepcopy(f.rows[2]))
        f.save()
        self.assertEqual(f.run()["rows"], 6)
        self.assertEqual(len(list(iter_rows(f.output / "duplicates.jsonl"))), 2)

    def test_missing_historical_path_blocks_publication_and_keeps_metadata(self):
        f = self.f
        f.rows[4]["audio_path"] = "audiocaps_audios/missing.wav"
        f.save()
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()
        self.assertFalse(f.output.exists())
        issue = next(iter_rows(f.failed() / "issues.jsonl"))
        self.assertEqual(issue["original_metadata"], f.rows[4])
        self.assertTrue((f.failed() / "failure.json").is_file())
        self.assertFalse(f.output.with_name(f.output.name + ".prepare.lock").exists())

    def test_conflicting_or_unsuccessful_historical_audit_is_not_ignored(self):
        f = self.f
        raw = f.rows[1]["audio_path"]
        with f.audit.open("a", encoding="utf-8") as handle:
            handle.write(f"audio_path\t{raw}\tmissing\t\n")
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()
        self.assertFalse(f.output.exists())

    def test_wrong_gold_on_same_question_options_blocks_all_data(self):
        f = self.f
        f.rows[1]["gold_letter"] = "b"
        f.rows[1]["answer"] = "b) train"
        f.save()
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()
        messages = [r["error"] for r in iter_rows(f.failed() / "issues.jsonl")]
        self.assertTrue(any("conflicting recording or gold" in s for s in messages))

    def test_explicit_second_original_audio_refused_but_processed_chunks_are_not_read(self):
        f = self.f
        f.rows[1]["filepath2"] = "/missing/processed_second_chunk.wav"
        f.save()
        self.assertEqual(f.run()["rows"], 5)
        f.output = f.folder / "merged_second"
        f.rows[1]["audio_path2"] = "another_original.wav"
        f.save()
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()

    def test_overlength_report_preserves_complete_answer_and_never_publishes(self):
        f = self.f
        f.rows[3]["answer"] = "Original long reasoning " * 600
        f.save()
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()
        stage = f.failed()
        lengths = json.loads((stage / "token_length_report.json").read_text())
        self.assertEqual(lengths["over_limit_candidates"], 1)
        self.assertEqual(lengths["truncated_rows"], 0)
        self.assertGreater(lengths["candidate_max_sequence_tokens"], 500)
        self.assertEqual(next(iter_rows(stage / "issues.jsonl"))["original_metadata"]["answer"], f.rows[3]["answer"])
        self.assertFalse(f.output.exists())

    def test_embedded_eos_and_normalized_empty_text_are_reported(self):
        f = self.f
        f.rows[3]["answer"] = "Reasoning <|endoftext|> answer"
        f.rows[4]["answer"] = "中文"
        f.save()
        with self.assertRaises(ValueError):
            f.run()
        report = json.loads((f.failed() / "token_length_report.json").read_text())
        self.assertEqual(report["token_errors"], 2)

    def test_invalid_s1_strength_choices_or_gold_is_not_silently_dropped(self):
        f = self.f
        f.rows[1]["audio_contribution"] = "unknown"
        f.rows[2]["choices"] = ["one"]
        f.rows[4]["gold_option_index"] = True
        f.save()
        with self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()
        report = json.loads((f.failed() / "dataset_report.json").read_text())
        self.assertEqual(report["blocked_candidates"], 3)
        self.assertEqual(sum(report["candidate_by_stage"].values()), report["rows"] + report["duplicates"] + 3)

    def test_historical_counts_and_missing_source_deny_incomplete_dataset(self):
        f = self.f
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "source counts differ"):
            prepare(f.source, f.audit, f.s2.output, f.text, f.output,
                    expected_s1_counts={"reasonaqa_oneaudio": 1, "AudioCaps": 999})
        self.assertFalse(f.output.exists())
        self.assertEqual(json.loads((f.failed() / "dataset_report.json").read_text())["status"], "FAILED")

    def test_failure_diagnostic_io_does_not_replace_original_error(self):
        import importlib
        module = importlib.import_module("samsone_ac_avqa_data_prepare.prepare")
        f = self.f
        f.rows[4]["audio_path"] = "missing.wav"
        f.save()
        original = module.write_json
        def write(path, value):
            if Path(path).name == "failure.json":
                raise PermissionError("explicit diagnostic I/O failure")
            return original(path, value)
        with patch.object(module, "write_json", side_effect=write), contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "candidates blocked"):
            f.run()

    def test_stat_only_never_opens_audio_contents(self):
        f = self.f
        blocked = {f.s2.avwav.resolve(), f.s2.mcqwav.resolve()}
        original = Path.open
        def guarded(path, *a, **kw):
            if path.resolve() in blocked:
                raise AssertionError("audio content must not be opened")
            return original(path, *a, **kw)
        with patch.object(Path, "open", guarded):
            f.run()
            verify_dataset(f.output, check_inputs=True)

    def test_invalid_nonempty_audio_is_explicitly_not_decode_pass(self):
        f = self.f
        # S1-only path: the sealed S2 files remain untouched.
        bad = f.folder / "not_decodable.wav"
        bad.write_bytes(b"nonempty, deliberately not audio")
        raw = "audiocaps_audios/not_decodable.wav"
        f.rows[4]["audio_path"] = raw
        with f.audit.open("a", encoding="utf-8") as handle:
            handle.write(f"audio_path\t{raw}\texists\t{bad}\n")
        f.save()
        seal = f.run()
        self.assertEqual(seal["decode_status"], "NOT_CHECKED")
        self.assertFalse(seal["audio_content_read"])

    def test_published_cross_mount_stat_allowed_but_size_mtime_changes_rejected(self):
        f = self.f
        f.run()
        original = AudioAuditor.stat
        def mounted(path):
            resolved, stamp = original(path)
            return resolved, dict(stamp, device=stamp["device"] + 1, inode=stamp["inode"] + 2)
        with patch.object(AudioAuditor, "stat", side_effect=mounted):
            self.assertEqual(verify_dataset(f.output)["rows"], 5)
        for field in ("bytes", "mtime_ns"):
            def changed(path):
                resolved, stamp = original(path)
                return resolved, dict(stamp, **{field: stamp[field] + 1})
            with patch.object(AudioAuditor, "stat", side_effect=changed), self.assertRaisesRegex(ValueError, "audio identity changed"):
                verify_dataset(f.output)

    def test_originals_changing_before_publication_are_fatal(self):
        f = self.f
        original = NativeTextAudit.recheck
        def replace_input(auditor):
            f.source.write_text("[]", encoding="utf-8")
            original(auditor)
        with patch.object(NativeTextAudit, "recheck", replace_input), self.assertRaisesRegex(ValueError, "source input changed"):
            f.run()
        self.assertFalse(f.output.exists())

    def test_reuse_is_readonly_and_changed_source_is_rejected(self):
        f = self.f
        f.run()
        before = {p.name: sha256_file(p) for p in f.output.iterdir()}
        self.assertEqual(f.run()["rows"], 5)
        self.assertEqual(before, {p.name: sha256_file(p) for p in f.output.iterdir()})
        f.rows.append(copy.deepcopy(f.rows[1]))
        f.save()
        with self.assertRaisesRegex(ValueError, "original input changed"):
            f.run()

    def test_verify_inputs_rechecks_sealed_s2_artifacts_not_only_manifest_file(self):
        f = self.f
        f.run()
        p = f.s2.output / "train.json"
        p.write_bytes(p.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "prepared file changed"):
            verify_dataset(f.output, check_inputs=True)

    def test_busy_lock_existing_output_and_input_overlap_are_preserved(self):
        f = self.f
        lock = f.output.with_name(f.output.name + ".prepare.lock")
        lock.write_text("other owner")
        with self.assertRaises(FileExistsError):
            f.run()
        self.assertEqual(lock.read_text(), "other owner")
        lock.unlink()
        f.output.mkdir()
        (f.output / "user_file").write_text("keep")
        with self.assertRaises(FileNotFoundError):
            f.run()
        self.assertEqual((f.output / "user_file").read_text(), "keep")
        f.output = f.s2.output / "inside"
        with self.assertRaisesRegex(ValueError, "overlaps"):
            f.run()

    def test_tamper_and_resealed_wrong_map_are_rejected(self):
        f = self.f
        f.run()
        p = f.output / "audio_path_map.jsonl"
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            verify_dataset(f.output)
        rows = [json.loads(s) for s in original.splitlines()]
        rows[0]["resolved_path"] = str(f.s2.avwav.resolve())
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        seal = json.loads((f.output / "manifest.json").read_text())
        seal["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        seal.pop("seal_sha256")
        seal["seal_sha256"] = digest(seal)
        write_json(f.output / "manifest.json", seal)
        with self.assertRaisesRegex(ValueError, "audio map/TSV/audit"):
            verify_dataset(f.output)

    def test_verify_only_and_check_args_import_no_models_or_tokenizers(self):
        f = self.f
        f.run()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"))
        code = ("import sys; from samsone_ac_avqa_data_prepare.prepare import main; "
                "r=main(sys.argv[1:]); assert not ({'torch','transformers','torchaudio','soundfile','tokenizers'} & set(sys.modules)); raise SystemExit(r)")
        for args in (["--verify-only", "--output-dir", str(f.output)], ["--check-args", "--s1-manifest", "missing with spaces"]):
            result = subprocess.run([sys.executable, "-B", "-c", code, *args], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_bash_wrapper_is_cpu_only_and_forwards_spaces(self):
        f = self.f
        conda = f.folder / "conda with spaces/etc/profile.d/conda.sh"
        conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n', newline="\n")
        binaries = f.folder / "bin"
        binaries.mkdir()
        capture = f.folder / "capture"
        fake = binaries / "python"
        fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CAPTURE"\n', newline="\n")
        fake.chmod(0o755)
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        env = dict(os.environ, RSMOL_CONDA_BASE=conda.parents[2].as_posix(), CAPTURE=capture.as_posix(), CUDA_VISIBLE_DEVICES="7")
        r = subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                            "test", binaries.as_posix(), str(ROOT / "code/RSmol/prepare_samsone_ac_avqa_data.sh"), "--check-args", "--output-dir", "path with spaces"],
                           env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(capture.read_text().splitlines(), ["-B", "-u", "-m", "samsone_ac_avqa_data_prepare", "--check-args", "--output-dir", "path with spaces", "CUDA="])


class TokenizerTests(unittest.TestCase):
    def test_backend_audit_matches_real_native_hf_qa_dataset(self):
        code = '''
import importlib.util,json,sys,sysconfig
from pathlib import Path
spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
from transformers import PreTrainedTokenizerFast
from samsone_ac_avqa_data_prepare.text import NativeTextAudit
from samsone_s2_l11_25x3_concat_gate.native_text import QATextDataset
from samsone_s2_l11_25x3_concat_gate.native_preprocessing import TextPreprocessorPipeline,ToLowerCase,RemoveExcessiveWhitespace,RemoveNonLatin,RemoveRepeatedSpecialChars
from mizar_s3_data_prepare.io_utils import digest
root=Path(sys.argv[1]);manifest=json.loads((root/'code/RSmol/samsone_stage1/upstream_manifest.json').read_text())
directory=Path(manifest['local_reference'])/'android/app/src/main/assets'
definition=json.loads((directory/'tokenizer.json').read_text())
tok=PreTrainedTokenizerFast(tokenizer_file=str(directory/'tokenizer.json'),bos_token='<|endoftext|>',eos_token='<|endoftext|>',unk_token='<|endoftext|>',additional_special_tokens=[t['content'] for t in definition['added_tokens'] if t['special']],clean_up_tokenization_spaces=False)
audit=NativeTextAudit(directory)
pairs=[('What? a) CAR b) train','a) CAR'),('A---B###C    é中','The answer is a) Car because its engine is audible.'),('Second\\tquestion?','Reasoning\\nstep one. Therefore b) Train')]
native=QATextDataset([p for p,a in pairs],[a for p,a in pairs],tok,str(root/'code/RSmol/samsone_s2_l11_25x3_concat_gate/native_template.json'),TextPreprocessorPipeline([ToLowerCase(),RemoveExcessiveWhitespace(),RemoveNonLatin(),RemoveRepeatedSpecialChars()]),' answer: ',str(root/'code/RSmol/samsone_stage1/prune_map.json'))
for i,(prompt,answer) in enumerate(pairs):
    original=native[i];split=original.response_mask.index(1);found=audit.check(prompt,answer)
    assert not original.pre_audio_tokens
    assert found['sequence_tokens']==52+len(original.post_audio_tokens)
    assert found['prompt_token_ids_sha256']==digest(original.post_audio_tokens[:split])
    assert found['answer_token_ids_sha256']==digest(original.post_audio_tokens[split:])
print('NATIVE_HF_QA_TOKEN_PARITY_PASS',len(pairs))
'''
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT)], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("NATIVE_HF_QA_TOKEN_PARITY_PASS 3", r.stdout)

    def test_exact_native_preprocessing_order_and_complete_real_tokenizer(self):
        m = json.loads((ROOT / "code/RSmol/samsone_stage1/upstream_manifest.json").read_text())
        audit = NativeTextAudit(Path(m["local_reference"]) / "android/app/src/main/assets")
        samples = [("What? a) CAR b) train", "a) CAR"), ("A---B###C    é中", "The answer is a) Car because its engine is audible."),
                   ("Second\tquestion?", "Reasoning\nstep one. Therefore b) Train")]
        for prompt, answer in samples:
            actual = audit.check(prompt, answer)
            p = audit.tokenizer.encode(normalize(prompt) + " answer: ").ids
            a = audit.tokenizer.encode(normalize(answer) + "<|endoftext|>").ids
            self.assertEqual(actual["sequence_tokens"], 52 + len(p) + len(a))
            self.assertEqual(actual["prompt_token_ids_sha256"], digest([audit.reverse[t] for t in p]))
            self.assertEqual(actual["answer_token_ids_sha256"], digest([audit.reverse[t] for t in a]))
        self.assertEqual(normalize("A    éB---###"), "a b-#")
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
