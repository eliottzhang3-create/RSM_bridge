"""Standard-library stat-only preparation; audio content reads/imports are forbidden."""
from __future__ import annotations

from collections import Counter
import contextlib
import copy
import csv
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
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from mizar_s3_data_prepare.io_utils import canonical, digest, iter_rows, sha256_file, write_json
from mizar_s3_data_prepare.mapping import AUDIO_CONTRACT, AVQAMapper, AudioMCQMapper, Unmatched, candidate_mcq_key
from mizar_s3_data_prepare.prepare import FORMAT as S3_FORMAT, POLICY as S3_POLICY, FILES as S3_FILES
from samsone_s2_data_prepare.audio import AudioAuditor, AuditInputChanged
from samsone_s2_data_prepare.mapping import Mappers, SealedS3, SourceRules, s2_raw_reference
from samsone_s2_data_prepare.prepare import main, prepare, resolve_audio, verify_dataset
from samsone_s2_data_prepare.schema import AUDIO_MODE, EXPECTED_COUNTS, pairing_digest, validate_s2
from test_mizar_s3_data_prepare import annotation, candidate, wav


def s2_row(name, source="AVQA", source_id="avqa_train_00000184", fingerprint="1" * 64):
    row = candidate(name, source=source, source_id=source_id)
    row.pop("audio_input_contract")
    row.update(schema_version="s2ac_a2_direct_identity_preserved_train_v1",
               prompt_contract="alignkd_direct_mcq_v1", target_format="lowercase_letter_rparen_gold_option_text",
               option_valid_mask_abcd=[True] * 4, audio_identity="sha256-f32le-32000:" + fingerprint,
               formal_exact20_audio_hash="sha256-f32le-32000:" + fingerprint,
               source_union_row_sha256="2" * 64)
    row["question"] = "Based only on the audio, what is heard?"
    row["choices"] = ["Car", "train", "bird", "rain"]
    row["gold_choice"], row["answer"] = "Car", "a) Car"
    row["input"] = row["question"] + " a) Car b) train c) bird d) rain"
    if source == "AVQA":
        row["filepath1"] = "/old/chunks/" + source_id + "__chunk1.wav"
        row["filepath2"] = "/old/chunks/" + source_id + "__chunk2.wav"
    else:
        row["filepath1"] = "/old/AudioCaps/pgLXVFvo5GI_27.wav"
    return row


class Fixture:
    def __init__(self, directory):
        self.folder = Path(directory)
        self.root = self.folder / "AVQA"
        self.root.mkdir()
        self.avwav = self.root / "VGG10000/-HIPq7T3eFI_11.wav"
        self.mcqwav = self.folder / "AudioCaps/train/pgLXVFvo5GI_27.wav"
        wav(self.avwav, rate=8000, channels=2)
        wav(self.mcqwav, rate=32000, channels=1)
        self.source, self.ann = self.folder / "s2.json", self.folder / "avqa.jsonl"
        self.history, self.audit = self.folder / "history.json", self.folder / "history.tsv"
        self.config, self.output = self.folder / "mapping.json", self.folder / "samsone prepared"
        self.s3 = self.folder / "s3 prepared"
        self.rows = [s2_row("mcq", "AudioCaps", "42"), s2_row("av"),
                     s2_row("missing", source_id="avqa_train_00000999", fingerprint="3" * 64)]
        self.annotations = [annotation()]
        self.histories = [{"source": "audiomcq", "source_dataset": "AudioCaps", "id": "42",
                           "stageE_variant": "audiomcq_mcq", "audio_contribution": "strong",
                           "choices": ["Car", "train", "bird", "rain"], "gold_letter": "b",
                           "audio_path": "audiocaps_audios/pgLXVFvo5GI_27.wav"}]
        self.audit_records = [{"field": "audio_path", "raw_path": self.histories[0]["audio_path"],
                               "status": "exists", "resolved_path": str(self.mcqwav)}]
        self.rules = [{"name": "ac", "field": "audio_path", "prefix": "audiocaps_audios/",
                       "roots": [str(self.folder / "AudioCaps")], "match": "audiocaps_v2",
                       "metadata_root": str(self.folder / "AudioCaps")}]
        for split in ("train", "val", "test"):
            (self.folder / "AudioCaps" / (split + ".csv")).write_text(
                "youtube_id,start_time\n" + ("pgLXVFvo5GI,27\n" if split == "train" else ""), encoding="utf-8")
        self.save()

    def save(self):
        write_json(self.source, self.rows)
        write_json(self.history, self.histories)
        write_json(self.config, {"rules": self.rules})
        self.ann.write_text("".join(canonical(x) + "\n" for x in self.annotations), encoding="utf-8")
        with self.audit.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["field", "raw_path", "status", "resolved_path"], delimiter="\t")
            writer.writeheader()
            writer.writerows(self.audit_records)

    def run(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(self.source, self.ann, self.root, self.history, self.audit, self.output,
                           expected_counts=dict(Counter(r["source_dataset"] for r in self.rows)),
                           mapping_json=self.config, **kwargs)

    def seal_s3(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row["audio_input_contract"] = AUDIO_CONTRACT
            row["filepath2"] = ""
            if row["source"] == "avqa":
                row["filepath1"] = "/original/" + row["audio_identity"].split(":")[-1] + ".wav"
            for key in ("input", "answer", "question", "gold_choice"):
                row[key] = row[key].lower()
            row["choices"] = [x.lower() for x in row["choices"]]
        # Synthetic *prior* S3 artifacts exercise sealed mapping import. This
        # fixture never decodes and does not pretend to rerun the old S3 audit.
        self.s3.mkdir()
        avqa = AVQAMapper(self.ann, self.root)
        history = AudioMCQMapper(self.history, self.audit,
                   {candidate_mcq_key(r) for r in rows if r["source"] == "audiomcq"})
        for row in rows:
            if row["source"] == "avqa": avqa.observe(row)
        kept, selected, rejected, paths = [], [], [], {}
        for index,row in enumerate(rows):
            item = {"source_row_index":index,"source_record_sha256":digest(row),"sample_key":row["sample_key"]}
            try:
                path,evidence=(avqa if row["source"]=="avqa" else history).resolve(row)
                path=str(Path(path).resolve())
                selected.append(dict(item,selected_index=len(kept),status="verified",resolved_path=path,evidence=evidence))
                kept.append(row)
                paths[row["filepath1"]]=path
            except Unmatched as error:
                rejected.append(dict(item,status="excluded",metadata=row,reason=error.reason))
        write_json(self.s3/"train.json",kept)
        write_json(self.s3/"audio_path_map.json",paths)
        for name,items in (("selection.jsonl",selected),("excluded.jsonl",rejected),
               ("audio_audit.jsonl",[{"resolved_path":path,"stat":AudioAuditor.stat(path)[1],
                   "fixture":"synthetic prior S3 evidence; no decoding performed by this fixture"} for path in sorted(set(paths.values()))])):
            (self.s3/name).write_text("".join(canonical(r)+"\n" for r in items),encoding="utf-8")
        with (self.s3/"resolved_paths.tsv").open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=["field","raw_path","status","resolved_path"],delimiter="\t")
            writer.writeheader()
            for raw,path in paths.items():writer.writerow(dict(field="filepath1",raw_path=raw,status="exists",resolved_path=path))
        binding={"fixture":"synthetic prior sealed S3 metadata only"}
        report={"binding":binding,"policy":S3_POLICY,"input_rows":len(rows),"kept_rows":len(kept),
            "excluded_rows":len(rejected),"input_by_source":dict(Counter(r["source_dataset"] for r in rows)),
            "kept_by_source":dict(Counter(r["source_dataset"] for r in kept)),
            "excluded_by_source":dict(Counter(r["metadata"]["source_dataset"] for r in rejected)),
            "excluded_by_reason":dict(Counter(r["reason"] for r in rejected)),"unique_retained_audio":len(set(paths.values()))}
        write_json(self.s3/"dataset_report.json",report)
        seal={"status":"PASS","format":S3_FORMAT,"policy":S3_POLICY,"binding":binding,"rows":len(kept),
            "files":{name:{"bytes":(self.s3/name).stat().st_size,"sha256":sha256_file(self.s3/name)} for name in S3_FILES}}
        seal["seal_sha256"]=digest(seal)
        write_json(self.s3/"manifest.json",seal)


class S2PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone-s2-", dir=os.environ.get("RSMOL_TEST_TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)

    def test_full_pipeline_preserves_s2_and_exhaustive_coverage(self):
        f = self.f
        before = {p: sha256_file(p) for p in (f.source, f.history, f.audit, f.ann, f.avwav, f.mcqwav)}
        result = f.run()
        self.assertEqual(result["rows"], 2)
        self.assertEqual(list(iter_rows(f.output / "train.json")), f.rows[:2])
        rejection = next(iter_rows(f.output / "excluded.jsonl"))
        self.assertEqual(rejection["metadata"], f.rows[2])
        self.assertEqual(rejection["reason"], "avqa_annotation_id_missing")
        paths = json.loads((f.output / "audio_path_map.json").read_text(encoding="utf-8"))
        self.assertEqual(resolve_audio(f.rows[1], paths), f.avwav.resolve())
        self.assertEqual(paths["av"]["audio_mode"], AUDIO_MODE)
        self.assertEqual(paths["av"]["s2_filepath2"], f.rows[1]["filepath2"])
        audit = list(iter_rows(f.output / "audio_audit.jsonl"))
        self.assertEqual(len(audit), 2)
        self.assertTrue(all(x["decode_status"] == "NOT_CHECKED" and x["audio_content_read"] is False for x in audit))
        report = json.loads((f.output / "dataset_report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["input_rows"], report["kept_rows"], report["excluded_rows"]), (3, 2, 1))
        self.assertFalse(report["cuda_used"])
        self.assertFalse(report["model_loaded"])
        self.assertEqual(report["retained_audiomcq_historical_gold_differences"], 1)
        self.assertEqual(verify_dataset(f.output, check_inputs=True), result)
        self.assertEqual(before, {p: sha256_file(p) for p in before})

    def test_complete_reuse_never_decodes_or_rewrites(self):
        self.f.run()
        hashes = {p: sha256_file(p) for p in self.f.output.iterdir()}
        with patch.object(AudioAuditor, "__init__", side_effect=AssertionError("must not initialize audit again")):
            self.assertEqual(self.f.run()["rows"], 2)
        self.assertEqual(hashes, {p: sha256_file(p) for p in hashes})

    def test_old_decode_format_is_rejected_without_overwriting_output(self):
        self.f.run()
        path = self.f.output / "manifest.json"
        seal = json.loads(path.read_text(encoding="utf-8"))
        seal["format"] = "samsone_s2_original_recording_filtered_v1"
        seal.pop("seal_sha256")
        seal["seal_sha256"] = digest(seal)
        write_json(path, seal)
        before = {p: sha256_file(p) for p in self.f.output.iterdir()}
        with self.assertRaisesRegex(ValueError, "invalid Samsone S2 manifest"):
            self.f.run()
        self.assertEqual(before, {p: sha256_file(p) for p in before})

    def test_resealed_report_cannot_claim_decoding_was_checked(self):
        self.f.run()
        path = self.f.output / "dataset_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["decode_status"] = "CHECKED"
        write_json(path, report)
        seal_path = self.f.output / "manifest.json"
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        seal["files"][path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        seal.pop("seal_sha256")
        seal["seal_sha256"] = digest(seal)
        write_json(seal_path, seal)
        with self.assertRaisesRegex(ValueError, "report contradicts manifest"):
            verify_dataset(self.f.output)

    def test_same_audio_multiple_qa_retained_but_input_checked_once(self):
        row = copy.deepcopy(self.f.rows[0])
        row["sample_key"] = row["id"] = "another question"
        self.f.rows.insert(1, row)
        self.f.save()
        calls, original = [], AudioAuditor.check
        def observe(auditor, path):
            calls.append(str(path))
            return original(auditor, path)
        with patch.object(AudioAuditor, "check", observe):
            self.assertEqual(self.f.run()["rows"], 3)
        self.assertEqual(sum(Path(x).name == self.f.mcqwav.name for x in calls), 1)
        self.assertEqual(len(list(iter_rows(self.f.output / "audio_audit.jsonl"))), 2)

    def test_sealed_s3_rescues_missing_avqa_id_without_overwriting_s2(self):
        self.f.rows[2]["audio_identity"] = self.f.rows[1]["audio_identity"]
        self.f.rows[2]["formal_exact20_audio_hash"] = self.f.rows[1]["formal_exact20_audio_hash"]
        self.f.save()
        self.f.seal_s3()
        old = {p: sha256_file(p) for p in self.f.s3.iterdir()}
        self.assertEqual(self.f.run(s3_dataset=self.f.s3)["rows"], 3)
        self.assertEqual(list(iter_rows(self.f.output / "train.json")), self.f.rows)
        selected = list(iter_rows(self.f.output / "selection.jsonl"))
        self.assertEqual(selected[2]["evidence"]["validated_anchors"][0]["annotation_id"], 184)
        self.assertEqual(selected[0]["evidence"]["method"], "sealed_s3_identity_checked_against_s2")
        self.assertEqual(old, {p: sha256_file(p) for p in old})

    def test_sealed_s3_cannot_rescue_conflicting_avqa_label(self):
        self.f.seal_s3()
        self.f.annotations[0]["answer"] = 1
        self.f.save()
        self.assertEqual(self.f.run(s3_dataset=self.f.s3)["rows"], 1)
        reasons = [r["reason"] for r in iter_rows(self.f.output / "excluded.jsonl")]
        self.assertIn("avqa_options_or_gold_mismatch", reasons)

    def test_sealed_s3_pairing_conflict_never_falls_back(self):
        self.f.seal_s3()
        row = self.f.rows[0]
        row["question"] = "A different question?"
        row["input"] = row["question"] + " a) Car b) train c) bird d) rain"
        self.f.save()
        self.assertEqual(self.f.run(s3_dataset=self.f.s3)["rows"], 1)
        self.assertEqual(next(iter_rows(self.f.output / "excluded.jsonl"))["reason"], "sealed_s3_and_s2_sample_pairing_conflict")

    def test_corrupt_existing_s3_is_not_silently_ignored(self):
        self.f.s3.mkdir()
        with self.assertRaises(FileNotFoundError):
            self.f.run(s3_dataset=self.f.s3)
        self.assertFalse(self.f.output.exists())

    def test_source_rules_recover_missing_audit_using_exact_audiocaps_csv(self):
        self.f.audit_records.clear()
        self.f.save()
        self.assertEqual(self.f.run()["rows"], 2)
        first = next(iter_rows(self.f.output / "selection.jsonl"))
        self.assertEqual(first["evidence"]["resolution"]["method"], "audiocaps_v2_csv_canonical")
        self.assertTrue(first["evidence"]["historical_identity_present"])

    def test_source_rules_can_map_s2_rows_not_in_old_filtered_training(self):
        self.f.histories[0]["id"] = "unrelated-old-row"
        self.f.save()
        self.assertEqual(self.f.run()["rows"], 2)
        self.assertFalse(next(iter_rows(self.f.output / "selection.jsonl"))["evidence"]["historical_identity_present"])

    def test_wrong_recording_filename_and_speechcraft_split_do_not_fallback(self):
        self.f.rows[0]["filepath1"] = "/old/wrong.wav"
        self.f.save()
        self.assertEqual(self.f.run()["rows"], 1)
        self.assertIn("filename_disagree", next(iter_rows(self.f.output / "excluded.jsonl"))["reason"])

    def test_original_avqa_start_case_and_duplicates_are_not_guessed(self):
        for name in ("-HIPq7T3eFI_12.wav", "-hIPq7T3eFI_11.wav"):
            self.f.avwav.rename(self.f.avwav.with_name(name))
            self.f.output = self.f.folder / name
            self.assertEqual(self.f.run()["rows"], 1)
            self.f.avwav.with_name(name).rename(self.f.avwav)
        wav(self.f.root / "VGG20000/-HIPq7T3eFI_000011.wav")
        self.f.output = self.f.folder / "ambiguous"
        self.assertEqual(self.f.run()["rows"], 1)
        self.assertIn("multiple_wavs", next(r for r in iter_rows(self.f.output / "excluded.jsonl") if r["sample_key"] == "av")["reason"])

    def test_nonempty_corrupt_file_retained_missing_empty_filtered_permission_fatal(self):
        self.f.mcqwav.write_bytes(b"not an audio file")
        self.assertEqual(self.f.run()["rows"], 2)
        report=json.loads((self.f.output/"dataset_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["decode_status"],"NOT_CHECKED")
        self.assertFalse(report["audio_content_read"])
        for name,action in (("missing",lambda:self.f.mcqwav.unlink()),("empty",lambda:self.f.mcqwav.write_bytes(b""))):
            self.f.output=self.f.folder/name
            action()
            self.assertEqual(self.f.run()["rows"],1)
            self.assertEqual(next(iter_rows(self.f.output/"excluded.jsonl"))["reason"],"audio_file_metadata_check_failed")
        self.f.output = self.f.folder / "permission-failed"
        with patch.object(AudioAuditor, "check", side_effect=PermissionError("shared mount denied")):
            with self.assertRaises(PermissionError): self.f.run()
        self.assertFalse(self.f.output.exists())
        self.assertTrue(list(self.f.folder.glob("permission-failed.building-*/failure.json")))

    def test_prepare_verify_reuse_never_open_audio_or_import_audio_dependencies(self):
        import builtins
        self.f.seal_s3()
        protected={self.f.avwav.resolve(),self.f.mcqwav.resolve()}
        original_builtin, original_io=builtins.open,io.open
        def guard(original):
            def checked(file,*args,**kwargs):
                if isinstance(file,(str,Path)) and Path(file).resolve() in protected:
                    raise AssertionError("audio content must not be opened")
                return original(file,*args,**kwargs)
            return checked
        blocked={name:None for name in ("torch","torchaudio","soundfile","numpy","torchcodec","transformers","samsone_stage1")}
        with patch.dict(sys.modules,blocked),patch("builtins.open",guard(original_builtin)),patch("io.open",guard(original_io)):
            self.assertEqual(self.f.run(s3_dataset=self.f.s3)["rows"],2)
            self.assertEqual(verify_dataset(self.f.output,check_inputs=True)["rows"],2)
            self.assertEqual(self.f.run(s3_dataset=self.f.s3)["rows"],2)

    def test_invalid_schema_chunk_order_duplicate_ids_and_source_counts_rejected(self):
        source = copy.deepcopy(self.f.rows)
        for mutate in (lambda r: r[1].update(filepath2=r[1]["filepath1"]),
                       lambda r: r[0].update(gold_option_index=True),
                       lambda r: r[0].update(answer="b) train"),
                       lambda r: r[0].update(schema_version="S3"),
                       lambda r: r[1].update(sample_key=r[0]["sample_key"])):
            self.f.rows = copy.deepcopy(source)
            mutate(self.f.rows)
            self.f.save()
            with self.assertRaises(ValueError): self.f.run()
        self.f.rows = source
        self.f.save()
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            prepare(self.f.source, self.f.ann, self.f.root, self.f.history, self.f.audit,
                    self.f.output, mapping_json=self.f.config)

    def test_output_damage_source_change_and_audio_change_refuse_reuse(self):
        self.f.run()
        mapping = self.f.output / "audio_path_map.json"
        original = mapping.read_bytes()
        mapping.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "prepared file changed"): verify_dataset(self.f.output)
        mapping.write_bytes(original)
        self.f.source.write_text(self.f.source.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source input changed"): self.f.run()
        self.f.save()
        self.f.avwav.write_bytes(self.f.avwav.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "audio identity changed"): verify_dataset(self.f.output)

    def test_published_manifest_verification_and_reuse_allow_mount_local_stat_changes(self):
        self.f.run()
        before = {p: sha256_file(p) for p in self.f.output.iterdir()}
        original = AudioAuditor.stat
        def other_mount(path):
            resolved, stamp = original(path)
            return resolved, dict(stamp, device=stamp["device"] + 1000, inode=stamp["inode"] + 2000)
        with patch.object(AudioAuditor, "stat", side_effect=other_mount):
            self.assertEqual(verify_dataset(self.f.output, check_inputs=True)["rows"], 2)
            self.assertEqual(self.f.run()["rows"], 2)
        self.assertEqual(before, {p: sha256_file(p) for p in before})

    def test_published_manifest_still_rejects_size_or_mtime_and_explains_difference(self):
        self.f.run()
        original = AudioAuditor.stat
        for field in ("bytes", "mtime_ns"):
            def changed(path):
                resolved, stamp = original(path)
                return resolved, dict(stamp, **{field: stamp[field] + 1})
            with self.subTest(field=field), patch.object(AudioAuditor, "stat", side_effect=changed):
                with self.assertRaisesRegex(ValueError, "audio identity changed") as captured:
                    verify_dataset(self.f.output)
                self.assertIn(f'"changed_fields": ["{field}"]', str(captured.exception))
                self.assertIn('"expected":', str(captured.exception))
                self.assertIn('"actual":', str(captured.exception))

    def test_mapping_accessor_rejects_row_from_different_sample(self):
        self.f.run()
        paths = json.loads((self.f.output / "audio_path_map.json").read_text(encoding="utf-8"))
        row = dict(self.f.rows[1], filepath2="other chunk")
        with self.assertRaises(ValueError): resolve_audio(row, paths)

    def test_existing_nonempty_output_and_input_overlap_refused(self):
        self.f.output.mkdir()
        (self.f.output / "untouched.txt").write_text("user data")
        with self.assertRaises(FileNotFoundError): self.f.run()
        self.assertEqual((self.f.output / "untouched.txt").read_text(), "user data")
        self.f.output = self.f.root / "should-not-publish"
        with self.assertRaisesRegex(ValueError, "inside an input"): self.f.run()

    def test_busy_lock_is_never_replaced(self):
        lock = self.f.output.with_name(self.f.output.name + ".prepare.lock")
        lock.write_text("other live preparation")
        with self.assertRaises(FileExistsError): self.f.run()
        self.assertEqual(lock.read_text(), "other live preparation")
        self.assertFalse(self.f.output.exists())

    def test_verify_only_real_cli_needs_no_torch_or_decoder(self):
        self.f.run()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"))
        code = "import sys; from samsone_s2_data_prepare.prepare import main; result=main(sys.argv[1:]); assert 'torch' not in sys.modules; raise SystemExit(result)"
        result = subprocess.run([sys.executable, "-B", "-c", code, "--verify-only", "--output-dir", str(self.f.output)],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["event"], "S2_DATASET_VERIFIED")

    def test_conflicting_qa_mapping_excludes_every_row_for_same_original_reference(self):
        row = copy.deepcopy(self.f.rows[0])
        row.update(sample_key="conflicting", id="conflicting", source_sample_key="43")
        self.f.rows.insert(1, row)
        history = dict(self.f.histories[0], id="43", audio_path="audiocaps_audios/subdir/pgLXVFvo5GI_27.wav")
        self.f.histories.append(history)
        other = self.f.folder / "different recording/pgLXVFvo5GI_27.wav"
        wav(other)
        self.f.audit_records.append({"field": "audio_path", "raw_path": history["audio_path"],
                                      "status": "exists", "resolved_path": str(other)})
        self.f.save()
        self.assertEqual(self.f.run()["rows"], 1)
        failures = list(iter_rows(self.f.output / "excluded.jsonl"))
        self.assertEqual([r["reason"] for r in failures[:2]],
                         ["same_s2_recording_reference_maps_to_conflicting_files"] * 2)

    def test_speechcraft_split_and_mtt_relative_path_are_preserved(self):
        row = s2_row("speech", "SpeechCraft", "librittsr_8123_275209_000008_000002")
        row["filepath1"] = "/old/LibriTTS-R/extracted/LibriTTS_R/train-clean-100/8123/275209/utterance.wav"
        self.assertEqual(s2_raw_reference(row), "libritts_r_audios/train-clean-100/8123/275209/utterance.wav")
        self.f.rows[0] = row
        self.f.histories[0].update(source_dataset="SpeechCraft", id=row["source_sample_key"],
                                  audio_path="libritts_r_audios/train-clean-360/8123/275209/utterance.wav")
        self.f.audit_records[0]["raw_path"] = self.f.histories[0]["audio_path"]
        self.f.save()
        self.assertEqual(self.f.run()["rows"], 1)
        self.assertEqual(next(iter_rows(self.f.output / "excluded.jsonl"))["reason"], "audiomcq_speechcraft_split_disagrees")
        row = s2_row("mtt", "LP-MusicCaps-MTT", "40")
        row["filepath1"] = "/old/MagnaTagATune/extracted/9/recording.mp3"
        self.assertEqual(s2_raw_reference(row), "magnatagatune_audios/9/recording.mp3")
        row["filepath1"] = "/old/MagnaTagATune/extracted/../recording.mp3"
        with self.assertRaises(Unmatched): s2_raw_reference(row)

    def test_resealed_wrong_mapping_and_incomplete_audio_inventory_still_rejected(self):
        self.f.run()
        path = self.f.output / "audio_path_map.json"
        original = path.read_bytes()
        def reseal():
            seal_path = self.f.output / "manifest.json"
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            for name in seal["files"]:
                file = self.f.output / name
                seal["files"][name] = {"bytes": file.stat().st_size, "sha256": sha256_file(file)}
            seal.pop("seal_sha256")
            seal["seal_sha256"] = digest(seal)
            write_json(seal_path, seal)
        value = json.loads(original)
        value["av"]["audio_mode"] = "old_chunk_pair"
        write_json(path, value)
        reseal()
        with self.assertRaisesRegex(ValueError, "matching verified"): verify_dataset(self.f.output)
        path.write_bytes(original)
        (self.f.output / "audio_audit.jsonl").write_text("", encoding="utf-8")
        reseal()
        with self.assertRaisesRegex(ValueError, "no file metadata audit"): verify_dataset(self.f.output)

    def test_no_survivors_retains_diagnostics_without_publishing(self):
        self.f.mcqwav.write_bytes(b"")
        self.f.annotations[0]["question_relation"] = "View"
        self.f.save()
        with self.assertRaisesRegex(ValueError, "no reliably paired"): self.f.run()
        self.assertFalse(self.f.output.exists())
        self.assertTrue(list(self.f.folder.glob("samsone prepared.building-*/failure.json")))
        self.assertFalse(self.f.output.with_name(self.f.output.name + ".prepare.lock").exists())

    def test_mizar_musiccaps_mapping_keeps_exact_original_key_and_real_filename(self):
        root = self.f.folder / "MusicCaps"
        file = root / "Y-5xOcMJpTUk_30.wav"
        wav(file)
        mapping = self.f.folder / "audio_mapping.s2.jsonl"
        raw = "musiccaps_audios/-5xOcMJpTUk.wav"
        mapping.write_text(canonical({"source_dataset": "MusicCaps", "audio_path": raw,
                           "status": "file", "local_path": "/old/" + file.name}) + "\n", encoding="utf-8")
        write_json(self.f.config, {"rules": [{"name": "mc", "field": "audio_path", "prefix": "musiccaps_audios/",
                   "match": "s2_mapping", "roots": [str(root)], "source_dataset": "MusicCaps",
                   "s2_mapping_jsonl": str(mapping)}]})
        rules = SourceRules(self.f.config)
        self.assertEqual(Path(rules.resolve(raw)[0]), file.resolve())
        with self.assertRaises(Unmatched): rules.resolve("musiccaps_audios/other.wav")
        rules.recheck()

    def test_all_seven_audiomcq_sources_resolve_through_actual_existing_rules(self):
        f = self.f
        f.histories[0]["id"] = "not-in-S2"
        entries = [
            ("Clotho", "clotho_audios/", "Distorted AM Radio noise.wav", "Distorted AM Radio noise", "basename"),
            ("CompA-R", "compa_r_audios/", "YcQiEI7HLGJg.wav", "YcQiEI7HLGJg", "exact"),
            ("LP-MusicCaps-MTT", "magnatagatune_audios/", "9/recording.mp3", "40", "exact"),
            ("MusicCaps", "musiccaps_audios/", "Y-5xOcMJpTUk_30.wav", "-5xOcMJpTUk", "s2_mapping"),
            ("SpeechCraft", "libritts_r_audios/train-clean-100/", "8123/275209/utterance.wav", "librittsr_8123_275209_000008_000002", "exact"),
            ("TACOS", "tacos_audios/", "718616.mp3", "718616", "exact")]
        for source, prefix, relative, source_id, match in entries:
            directory = f.folder / (source + " source")
            file = directory / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"unchecked nonempty audio content; no decoding in this fixture")
            row = s2_row(source, source, source_id)
            row["filepath1"] = "/old/source/" + Path(relative).name
            rule = {"name": source, "field": "audio_path", "prefix": prefix, "roots": [str(directory)], "match": match}
            if source == "LP-MusicCaps-MTT":
                row["filepath1"] = "/old/MagnaTagATune/extracted/" + relative
            elif source == "SpeechCraft":
                row["filepath1"] = "/old/LibriTTS-R/train-clean-100/" + relative
            elif source == "MusicCaps":
                row["filepath1"] = "/old/MusicCaps/-5xOcMJpTUk.wav"
                sidecar = f.folder / "musiccaps mapping.jsonl"
                sidecar.write_text(canonical({"source_dataset": "MusicCaps", "audio_path": "musiccaps_audios/-5xOcMJpTUk.wav",
                      "status": "file", "local_path": "/old/" + file.name}) + "\n", encoding="utf-8")
                rule.update(source_dataset="MusicCaps", s2_mapping_jsonl=str(sidecar))
            f.rows.insert(-1, row)
            f.rules.append(rule)
        f.save()
        self.assertEqual(f.run()["rows"], 8)
        report = json.loads((f.output / "dataset_report.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["kept_by_source"]), set(EXPECTED_COUNTS))
        self.assertEqual(report["mapping_methods"]["established_mizar_source_rule"], 7)
        self.assertEqual(report["decode_status"], "NOT_CHECKED")
        self.assertNotIn("native_formats", report)

    def test_check_args_requires_no_assets_models_or_audio_dependencies(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "code/RSmol"))
        code = "import sys; from samsone_s2_data_prepare.prepare import main; assert 'torch' not in sys.modules; raise SystemExit(main(['--check-args','--source','missing with spaces']))"
        result = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CPU_ONLY", result.stdout)

    def test_bash_wrapper_activates_existing_env_hides_cuda_and_preserves_arguments(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        conda = self.f.folder / "conda with spaces"
        activate = conda / "etc/profile.d/conda.sh"
        activate.parent.mkdir(parents=True)
        activate.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n', encoding="utf-8", newline="\n")
        bin_dir, capture = self.f.folder / "bin", self.f.folder / "args.txt"
        bin_dir.mkdir()
        fake = bin_dir / "python"
        fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CAPTURE"\n', encoding="utf-8", newline="\n")
        fake.chmod(0o755)
        env = dict(os.environ, RSMOL_CONDA_BASE=conda.as_posix(), CAPTURE=capture.as_posix(), CUDA_VISIBLE_DEVICES="7")
        result = subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                     "s2-test", bin_dir.as_posix(), (ROOT / "code/RSmol/prepare_samsone_s2_data.sh").as_posix(),
                     "--check-args", "--output-dir", "output with spaces"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(capture.read_text(encoding="utf-8").splitlines(),
                         ["-B", "-u", "-m", "samsone_s2_data_prepare", "--check-args", "--output-dir", "output with spaces", "CUDA="])


class S2FileTests(unittest.TestCase):
    def test_saved_file_check_is_portable_without_audio_reads_but_local_check_is_strict(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RSMOL_TEST_TMPDIR")) as temp:
            path = Path(temp) / "audio.wav"
            path.write_bytes(b"nonempty unchecked audio")
            auditor = AudioAuditor()
            saved = auditor.check(path)["stat"]
            original = AudioAuditor.stat
            def remounted(value):
                resolved, stamp = original(value)
                return resolved, dict(stamp, device=stamp["device"] + 1, inode=stamp["inode"] + 1)
            with patch.object(AudioAuditor, "stat", side_effect=remounted), \
                 patch.object(Path, "open", side_effect=AssertionError("no audio content reads")):
                current = AudioAuditor.verify_saved_stat(path, saved)
                self.assertNotEqual(current["inode"], saved["inode"])
                with self.assertRaises(AuditInputChanged):
                    auditor.recheck()
            for invalid in ({"bytes": 1}, dict(saved, bytes=0), dict(saved, mtime_ns=True)):
                with self.assertRaisesRegex(ValueError, "invalid saved"):
                    AudioAuditor.verify_saved_stat(path, invalid)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                AudioAuditor.verify_saved_stat(path, saved)
            path.touch()
            with self.assertRaisesRegex(ValueError, "nonempty"):
                AudioAuditor.verify_saved_stat(path, saved)

    def test_stat_only_accepts_nonempty_invalid_audio_without_reading_content(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RSMOL_TEST_TMPDIR")) as temp:
            path=Path(temp)/"not-a-real-audio.mp3"
            path.write_bytes(b"deliberately invalid audio")
            auditor=AudioAuditor()
            with patch.object(Path,"open",side_effect=AssertionError("no file content reads")):
                result=auditor.check(path)
                auditor.recheck()
            self.assertEqual(result["decode_status"],"NOT_CHECKED")
            self.assertFalse(result["audio_content_read"])
            self.assertEqual(result["stat"]["bytes"],len(b"deliberately invalid audio"))
            self.assertNotIn("decoded_frames",result)

    def test_empty_missing_and_directory_paths_rejected(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RSMOL_TEST_TMPDIR")) as temp:
            root=Path(temp); empty=root/"empty.wav"; empty.touch()
            with self.assertRaises(ValueError): AudioAuditor().check(empty)
            with self.assertRaises(ValueError): AudioAuditor().check(root)
            with self.assertRaises(FileNotFoundError): AudioAuditor().check(root/"missing.wav")

    def test_changed_stat_is_fatal(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RSMOL_TEST_TMPDIR")) as temp:
            path=Path(temp)/"audio.wav";path.write_bytes(b"a")
            auditor=AudioAuditor();auditor.check(path);path.write_bytes(b"changed")
            with self.assertRaises(AuditInputChanged):auditor.check(path)
            with self.assertRaises(AuditInputChanged):auditor.recheck()


if __name__ == "__main__":
    unittest.main(verbosity=2)
