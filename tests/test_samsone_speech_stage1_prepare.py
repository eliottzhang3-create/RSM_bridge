"""Actual PCM/MPEG headers, Parquet, tokenizer, SQLite and manifest pipeline."""
from __future__ import annotations

from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from samsone_speech_stage1_prepare import prepare as tool
from samsone_speech_stage1_prepare.audio_info import wav_info, mp3_info
from samsone_speech_stage1_prepare.prompts import ASR_PROMPTS, PARALINGUISTIC_PROMPTS


def pcm(path, seconds=2, rate=8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\0\0" * int(seconds * rate))


def mp3(path, frames=250, *, xing=False, trim=0):
    """MPEG2/16kHz frames with opaque payloads, not asserted decodable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    word = (2047 << 21) | (2 << 19) | (1 << 17) | (1 << 16) | (8 << 12) | (2 << 10) | (3 << 6)
    header = word.to_bytes(4, "big")
    frame = header + b"\0" * (288 - 4)
    count = frames + (1 if xing else 0)
    first = bytearray(frame)
    if xing:
        first[13:17] = b"Xing"
        first[17:21] = (3).to_bytes(4, "big")
        first[21:25] = frames.to_bytes(4, "big")
        first[25:29] = (288 * count).to_bytes(4, "big")
        first[29:38] = b"LAME3.100"
        first[50:53] = trim.to_bytes(3, "big")
    path.write_bytes(bytes(first) + frame * (count - 1))


def setup_fixture(base):
    args = Namespace(swbd_root=base / "swbd", para_metadata=base / "para", emilia_root=base / "emilia",
                     daily_root=base / "daily", output_dir=base / "out", seed=1234,
                     swbd_quota=3, para_quota=2, daily_quota=13, daily_repeats=4, progress_every=100000)
    audio = args.swbd_root / "audio/swb1/sw2001_a.wav"
    pcm(audio, seconds=70)
    trans = args.swbd_root / "transcriptions/swb_ms98_transcriptions/20/2001/sw2001A-ms98-a-trans.text"
    trans.parent.mkdir(parents=True)
    trans.write_text("\n".join([
        "sw2001A-ms98-a-0001 0.0 2.0 hi um yeah",
        "sw2001A-ms98-a-0002 2.0 4.0 [laughter-hello] [noise] there",
        "sw2001A-ms98-a-0003 4.0 6.0 uh-huh",
        "sw2001A-ms98-a-0004 6.0 8.0 i w[ent]- to the shop",
        "sw2001A-ms98-a-0005 8.0 38.0 exactly thirty seconds",
        "sw2001A-ms98-a-0006 8.0 38.001 too long",
        "sw2001A-ms98-a-0007 8.0 9.0 [silence] [noise]",
        "sw2289A-ms98-a-0001 0.0 1.0 missing call",
        "sw2001A-ms98-a-0008 69.0 71.0 outside recording",
    ]) + "\n", encoding="utf-8")
    dialogue = {}
    labels = ["no emotion", "happiness", "noemotion", "sadness", "no emotion"]
    for i, label in enumerate(labels):
        dialogue[str(i)] = {"index": f"1451-{i}", "turn": 19, "topic": 1, "emotion": label,
                            "act": "inform", "speaker": i % 2, "text": f"Original TEXT turn {i}.", "dialog_idx": 1451}
        pcm(args.daily_root / f"data/1451/{i}_{i%2}_d1451.wav", rate=24000)
    (args.daily_root / "metadata.json").write_text(json.dumps({"1451": dialogue}), encoding="utf-8")
    args.para_metadata.mkdir()
    rows = []
    for i in range(4):
        relative = f"EN/EN_B00001/EN_B00001_S00001/mp3/EN_B00001_S00001_W{i:06}.mp3"
        mp3(args.emilia_root / relative, frames=250, xing=bool(i % 2))
        rows.append({"source": "emilia", "relative_audio_path": relative,
                     "text_description": [" A warm, flowing voice. ", "Second unused caption."],
                     "duration": 9.0, "speakerid": "EN_B00001_S00001"})
    schema = pa.schema([("source", pa.string()), ("relative_audio_path", pa.string()),
                        ("text_description", pa.list_(pa.string())), ("duration", pa.float64()), ("speakerid", pa.string())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), args.para_metadata / "train_scaled-00000.parquet")
    return args


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "audit_reports/.speech_stage1_test_tmp"
        folder.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=folder)
        self.base = Path(self.temp.name).resolve()
        assert ROOT in self.base.parents
        self.addCleanup(self.temp.cleanup)
        self.args = setup_fixture(self.base)

    def audit(self):
        with redirect_stdout(io.StringIO()):
            return tool.audit(self.args)

    def build(self):
        with redirect_stdout(io.StringIO()):
            return tool.build(self.args.output_dir)

    def test_all_prompts_exact_cue_once_no_cot_and_token_mapping(self):
        self.assertEqual((len(ASR_PROMPTS), len(PARALINGUISTIC_PROMPTS)), (25, 25))
        self.assertTrue(all(p == p.lower() for p in ASR_PROMPTS + PARALINGUISTIC_PROMPTS))
        encoder = tool.TextEncoder()
        for task in ("swbd", "paraspeechcaps", "dailytalk"):
            encoded = encoder.encode(task, "key", "Keep ALL words—café.", 1234)
            self.assertEqual(encoded["prompt"].count("answer:"), 1)
            self.assertTrue(encoded["prompt"].endswith(" answer: "))
            self.assertNotIn("think", encoded["target"])
            self.assertEqual(encoded["target"], "keep all words - cafe.")
            self.assertEqual(encoded["prompt"], encoded["prompt"].lower())
            self.assertEqual(encoded["target"], encoded["target"].lower())
            self.assertEqual(encoded["total_tokens"], 52 + len(encoded["post_audio_tokens"]))
            self.assertEqual(encoded["post_audio_tokens"][-1], 0)
            self.assertEqual(sum(encoded["response_mask"]), encoded["target_tokens"])
        self.assertEqual(encoder.encode("dailytalk", "x", "yes", 1)["prompt"], "respond. answer: ")

    def test_full_audit_build_exact_quotas_pairing_offsets_and_no_source_changes(self):
        files = [p for p in self.base.rglob("*") if p.is_file()]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        admitted = self.audit()
        summary = admitted["summary"]
        self.assertTrue(summary["ready_for_manifest"], summary)
        self.assertEqual(summary["eligible_counts"]["swbd"], 5)
        self.assertEqual(summary["daily_emotional_exposures"], 8)
        self.assertEqual(summary["daily_neutral_draws_required"], 5)
        self.assertEqual(summary["target_reply_emotions"], {"happiness": 1, "neutral": 2, "sadness": 1})
        final = self.build()
        self.assertEqual(final["summary"]["task_rows"], {"swbd": 3, "paraspeechcaps": 2, "dailytalk": 13})
        rows = list(tool.read_jsonl(self.args.output_dir / "train.jsonl"))
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({r["draw_id"] for r in rows}), 18)
        daily = [r for r in rows if r["task"] == "dailytalk"]
        for r in daily:
            original = r["original"]
            self.assertEqual(r["original_target"], original["reply"]["text"])
            self.assertEqual(r["target"], r["target"].lower())
            self.assertEqual(r["prompt"], "respond. answer: ")
            self.assertNotIn("history", r["prompt"])
            self.assertEqual(int(original["target_turn_id"]), int(original["input_turn_id"]) + 1)
            self.assertEqual(r["audio"]["source"]["relative_path"], f"data/1451/{original['input_turn_id']}_{original['input']['speaker']}_d1451.wav")
        emotional = [r for r in daily if r["emotion"] != "neutral"]
        self.assertEqual(sorted(__import__('collections').Counter(r["candidate_key"] for r in emotional).values()), [4, 4])
        self.assertEqual(sorted(__import__('collections').Counter(r["candidate_key"] for r in daily if r["emotion"] == "neutral").values()), [2, 3])
        records = (self.args.output_dir / "train.jsonl").read_bytes()
        offsets = (self.args.output_dir / "offsets.u64").read_bytes()
        self.assertEqual(len(offsets), (len(rows) + 1) * 8)
        for i, row_ in enumerate(rows):
            start, end = struct.unpack_from("<QQ", offsets, 8 * i)
            self.assertEqual(json.loads(records[start:end]), row_)
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        self.assertFalse(list(self.args.output_dir.rglob("*.wav")))
        self.assertFalse(list(self.args.output_dir.rglob("*.tar*")))
        self.assertEqual(tool.verified_manifest(self.args.output_dir, "manifest.json")["summary"], final["summary"])

    def test_audio_headers_and_30_second_boundary_without_decoding(self):
        wav = self.base / "thirty.wav"
        pcm(wav, 30)
        self.assertEqual(wav_info(wav)["duration_seconds"], 30)
        for xing in (False, True):
            path = self.base / ("xing.mp3" if xing else "scan.mp3")
            mp3(path, frames=250, xing=xing)
            self.assertEqual(mp3_info(path)["duration_seconds"], 9)
        trimmed = self.base / "trim.mp3"
        mp3(trimmed, frames=250, xing=True, trim=(576 << 12) + 576)
        self.assertAlmostEqual(mp3_info(trimmed)["duration_seconds"], (250 * 576 - 1152) / 16000)
        trimmed.write_bytes(trimmed.read_bytes()[:500])
        with self.assertRaises(ValueError):
            mp3_info(trimmed)

    def test_swbd_lexical_annotations_short_replies_exact_frames_and_exclusions(self):
        self.assertEqual(tool.clean_swbd("[laughter-hello] [noise] w[ent]- uh-huh"), "hello w- uh-huh")
        self.assertEqual(tool.clean_swbd("[silence] [noise]"), "")
        with self.assertRaises(tool.Rejected):
            tool.clean_swbd("[unknown-word]")
        self.assertEqual(tool.decimal_frames("0.0000625", 8000), 1)
        cache = tool.AudioCache()
        target, audio = tool.admit_swbd(["sw2001A-ms98-a-0001", "0", "30", "hi"], {}, self.args.swbd_root, cache)
        self.assertEqual(audio["end_frame"], 240000)
        with self.assertRaisesRegex(tool.Rejected, "over30"):
            tool.admit_swbd(["sw2001A-ms98-a-0001", "0", "30.00001", "hi"], {}, self.args.swbd_root, cache)

    def test_shortfall_blocks_build_without_replacement(self):
        self.args.swbd_quota = 100
        result = self.audit()
        self.assertFalse(result["summary"]["ready_for_manifest"])
        self.assertEqual(result["summary"]["quota_shortfalls"]["swbd"], 95)
        captured = io.StringIO()
        with redirect_stdout(captured):
            tool.audit(self.args)
        self.assertIn('"event": "STAGE1_AUDIT_REVIEW"', captured.getvalue())
        with self.assertRaisesRegex(ValueError, "shortfalls"):
            self.build()
        self.assertFalse((self.args.output_dir / "manifest.json").exists())

    def test_unknown_text_is_reported_and_blocks_silent_filtering(self):
        trans = next(self.args.swbd_root.rglob("*-trans.text"))
        with trans.open("a", encoding="utf-8") as stream:
            stream.write("sw2001A-ms98-a-0099 1.0 2.0 [unknown-word]\n")
        result = self.audit()
        self.assertFalse(result["summary"]["ready_for_manifest"])
        self.assertEqual(result["summary"]["blocking_exclusions"]["swbd:swbd_annotation_unknown"], 1)
        exclusions = list(tool.read_jsonl(self.args.output_dir / "excluded.jsonl"))
        self.assertTrue(any(x["blocking"] for x in exclusions))

    def test_no_cross_dialogue_and_final_input_turn_has_no_reply(self):
        p = self.args.daily_root / "metadata.json"
        data = json.loads(p.read_text())
        data["2000"] = {"0": {"text": "lonely", "speaker": 0}}
        p.write_text(json.dumps(data))
        pairs = list(tool.daily_rows(self.args.daily_root))
        self.assertEqual(len(pairs), 4)
        self.assertTrue(all(x[1]["dialogue_id"] == "1451" for x in pairs))

    def test_existing_outputs_reuse_readonly_and_changed_inputs_rejected(self):
        self.audit()
        self.build()
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.args.output_dir.iterdir() if p.is_file()}
        self.audit()
        self.build()
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before})
        p = self.args.daily_root / "metadata.json"
        p.write_text(p.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "not owned"):
            self.audit()

    def test_selected_audio_change_blocks_build_and_artifact_tamper_detected(self):
        self.audit()
        p = self.args.swbd_root / "audio/swb1/sw2001_a.wav"
        with p.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            self.build()
        (self.args.output_dir / "excluded.jsonl").write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            tool.verified_manifest(self.args.output_dir, "audit_manifest.json")

    def test_interrupted_audit_rebuild_and_lock_protection(self):
        original = tool.admit_daily
        with patch.object(tool, "admit_daily", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.audit()
        self.assertFalse((self.args.output_dir / "audit_manifest.json").exists())
        self.assertTrue(self.audit()["summary"]["ready_for_manifest"])
        with tool.exclusive_lock(self.args.output_dir.with_name(self.args.output_dir.name + ".lock")):
            with self.assertRaisesRegex(RuntimeError, "another"):
                self.build()

    def test_length_is_audio_plus_prompt_plus_whole_answer_and_eos(self):
        encoder = tool.TextEncoder()
        found = {}
        for n in range(900, 1030):
            encoded = encoder.encode("dailytalk", "key", "word " * n, 1234)
            if encoded["total_tokens"] in (1024, 1025):
                found[encoded["total_tokens"]] = encoded
        self.assertEqual(set(found), {1024, 1025})
        self.assertEqual(found[1024]["post_audio_tokens"][-1], 0)
        self.assertEqual(len(found[1024]["post_audio_tokens"]) + 52, 1024)
        self.assertTrue(found[1024]["target"].endswith("word"))
        self.assertEqual(tool.within_length(found[1024]), found[1024])
        with self.assertRaisesRegex(tool.Rejected, "over1024"):
            tool.within_length(found[1025])

    def test_unknown_directory_overlap_and_changed_recipe_are_rejected(self):
        self.args.output_dir.mkdir()
        sentinel = self.args.output_dir / "KEEP.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "not owned"):
            self.audit()
        self.assertEqual(sentinel.read_text(), "keep")
        self.args.output_dir = self.args.daily_root / "new"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.audit()

    def test_mp3_missing_and_metadata_mismatch_do_not_silently_pass(self):
        for p in self.args.emilia_root.rglob("*.mp3"):
            p.unlink()
        result = self.audit()
        self.assertFalse(result["summary"]["ready_for_manifest"])
        self.assertEqual(result["summary"]["exclusion_reasons"]["paraspeechcaps_audio:missing_audio"], 4)
        self.assertEqual(result["summary"]["quota_shortfalls"]["paraspeechcaps"], 2)

    def test_real_cli_audit_build_verify_cpu_only(self):
        # Block all decoding/ML packages in a fresh process, but keep the actual
        # PyArrow/tokenizers path to exercise production CLI end-to-end.
        runner = r'''
import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','transformers','soundfile','torchaudio','datasets'}:
            raise RuntimeError('forbidden dependency: '+fullname)
sys.meta_path.insert(0,Block())
script=sys.argv[1];sys.argv=sys.argv[1:]
runpy.run_path(script,run_name='__main__')
'''
        common = ["--output-dir", str(self.args.output_dir)]
        audit_args = ["--swbd-root", str(self.args.swbd_root), "--para-metadata", str(self.args.para_metadata),
                      "--emilia-root", str(self.args.emilia_root), "--daily-root", str(self.args.daily_root),
                      "--swbd-quota", "3", "--para-quota", "2", "--daily-quota", "13"]
        for action in ("audit", "build", "verify"):
            result = subprocess.run([sys.executable, "-B", "-c", runner, tool.__file__, action,
                                     *common, *(audit_args if action == "audit" else [])],
                                    capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("STAGE1_", result.stdout)


if __name__ == "__main__":
    unittest.main()
