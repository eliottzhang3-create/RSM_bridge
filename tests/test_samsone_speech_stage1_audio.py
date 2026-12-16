"""Exact PCM payloads, real sealed plans, recovery and unique staging bytes."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
import hashlib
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
from samsone_speech_stage1_audio import materialize as audio
from samsone_speech_stage1_prepare import prepare as prepare
from test_samsone_speech_stage1_prepare import setup_fixture


class AudioTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "audit_reports/.speech_stage1_audio_test_tmp"
        folder.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=folder)
        self.base = Path(self.temp.name).resolve()
        assert ROOT in self.base.parents
        self.addCleanup(self.temp.cleanup)
        self.args = setup_fixture(self.base)
        # Nonzero signed-PCM bit patterns prove byte range/endian preservation.
        source = next(self.args.swbd_root.rglob("*.wav"))
        info = audio.wav_info(source)
        with source.open("r+b") as stream:
            stream.seek(info["data_offset"])
            stream.write(bytes(range(256)) * (info["data_bytes"] // 256))
        with redirect_stdout(io.StringIO()):
            prepare.audit(self.args)
            prepare.build(self.args.output_dir)
        self.out = self.base / "audio_out"

    def run_audio(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return audio.materialize(self.args.output_dir, self.out, **kwargs)

    def test_exact_ranges_native_format_mapping_offsets_unique_size_and_readonly_reuse(self):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.base.rglob("*") if p.is_file()}
        summary = self.run_audio(workers=2)
        self.assertEqual(summary["training_rows"], 18)
        self.assertEqual(summary["unique_audio_inputs"], 9)
        self.assertEqual(summary["staging_files"], 9)
        self.assertEqual({k: v["files"] for k, v in summary["by_task"].items()}, {"swbd": 3, "paraspeechcaps": 2, "dailytalk": 4})
        self.assertEqual({k: v["training_rows"] for k, v in summary["by_task"].items()}, {"swbd": 3, "paraspeechcaps": 2, "dailytalk": 13})
        roots = audio.load_json(self.out / "roots.json")
        files = {e["file_id"]: e for e in audio.read_jsonl(self.out / "staging_files.jsonl")}
        mappings = {e["audio_id"]: e for e in audio.read_jsonl(self.out / "audio_map.jsonl")}
        self.assertEqual(summary["staging_total_bytes"], sum(audio.final_path(self.out, e, roots).stat().st_size for e in files.values()))
        self.assertEqual(summary["staging_total_GiB"], round(summary["staging_total_bytes"] / 1024**3, 6))
        originals = list(audio.read_jsonl(self.args.output_dir / "train.jsonl"))
        final_rows = list(audio.read_jsonl(self.out / "train_audio.jsonl"))
        data = (self.out / "train_audio.jsonl").read_bytes()
        offsets = (self.out / "train_audio.offsets.u64").read_bytes()
        self.assertEqual(len(offsets), 19 * 8)
        for i, (original, final) in enumerate(zip(originals, final_rows)):
            for key in ("row_index", "draw_id", "candidate_key", "audio_id"):
                self.assertEqual(original[key], final[key])
            a, b = struct.unpack_from("<QQ", offsets, i * 8)
            self.assertEqual(json.loads(data[a:b]), final)
            mapping = mappings[original["audio_id"]]
            self.assertEqual(original["audio"], mapping["original_audio"])
            entry = files[final["file_id"]]
            if original["task"] == "swbd":
                spec, source = original["audio"], original["audio"]["source"]
                raw = audio.source_path(source, audio.load_json(self.args.output_dir / "roots.json")).read_bytes()
                expected = raw[source["data_offset"] + spec["start_frame"] * source["block_align"]:
                               source["data_offset"] + spec["end_frame"] * source["block_align"]]
                clip = audio.final_path(self.out, entry, roots)
                self.assertEqual(clip.read_bytes()[44:], expected)
                self.assertNotEqual(set(expected), {0})
                self.assertEqual(entry["pcm_payload_sha256"], hashlib.sha256(expected).hexdigest())
                self.assertEqual((entry["sample_rate"], entry["channels"], entry["bits_per_sample"]), (8000, 1, 16))
            else:
                self.assertNotIn(self.out, audio.final_path(self.out, entry, roots).parents)
        draws = Counter(row["audio_id"] for row in final_rows)
        self.assertEqual(draws, Counter({k: v["reference_rows"] for k, v in mappings.items()}))
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})
        self.assertFalse(list(self.out.rglob("*.tar*")))
        self.assertFalse((self.out / ".work.sqlite").exists())
        sealed = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.out.rglob("*") if p.is_file()}
        self.assertEqual(self.run_audio(workers=1), summary)
        self.assertEqual(audio.verify(self.out), summary)
        self.assertEqual(sealed, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in sealed})

    def interrupt_after_one_clip(self):
        actual = audio.store_clip
        calls = 0

        def fail(output, item, payload):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated CPU process failure")
            return actual(output, item, payload)

        with patch.object(audio, "store_clip", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.run_audio(workers=1)
        self.assertFalse((self.out / "manifest.json").exists())
        return next(self.out.rglob("*.wav"))

    def test_interrupted_resume_preserves_completed_clip_and_replaces_partial(self):
        saved = self.interrupt_after_one_clip()
        before = (saved.read_bytes(), saved.stat().st_mtime_ns)
        plans = list(audio.read_jsonl(self.args.output_dir / "audio_plan.jsonl"))
        other = next(p for p in plans if p["audio"]["kind"] == "pcm_segment" and p["audio_id"] != saved.stem)
        partial = self.out / f"swbd/{other['audio_id'][:2]}/{other['audio_id']}.wav.partial"
        partial.parent.mkdir(exist_ok=True)
        partial.write_bytes(b"interrupted write")
        for suffix in ("-journal", "-wal", "-shm"):
            (self.out / (".work.sqlite" + suffix)).write_bytes(b"stale interrupted scratch")
        summary = self.run_audio(workers=1)
        self.assertEqual(summary["reused_pcm_clips"], 1)
        self.assertEqual(before, (saved.read_bytes(), saved.stat().st_mtime_ns))
        self.assertFalse(list(self.out.rglob("*.partial")))
        self.assertFalse(list(self.out.glob(".work.sqlite*")))
        self.assertEqual(audio.verify(self.out), summary)

    def test_existing_corrupt_clip_is_rejected_without_overwrite(self):
        path = self.interrupt_after_one_clip()
        corrupted = bytearray(path.read_bytes())
        corrupted[-1] ^= 1
        path.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.run_audio(workers=1)
        self.assertEqual(path.read_bytes(), corrupted)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_verify_detects_same_size_clip_or_original_corruption(self):
        self.run_audio()
        for task in ("swbd", "paraspeechcaps", "dailytalk"):
            entry = next(e for e in audio.read_jsonl(self.out / "staging_files.jsonl") if e["task"] == task)
            path = audio.final_path(self.out, entry, audio.load_json(self.out / "roots.json"))
            before = path.read_bytes()
            changed = bytearray(before)
            changed[-1] ^= 1
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "SHA"):
                audio.verify(self.out)
            path.write_bytes(before)
        audio.verify(self.out)

    def test_changed_admitted_source_refused(self):
        source = next(self.args.swbd_root.rglob("*.wav"))
        with source.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.run_audio(workers=1)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_unsealed_or_tampered_source_and_output_rejected(self):
        manifest = self.args.output_dir / "manifest.json"
        before = manifest.read_bytes()
        value = json.loads(before)
        value["summary"]["rows"] += 1
        audio.atomic_json(manifest, value)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_audio()
        manifest.write_bytes(before)
        self.out.mkdir()
        (self.out / "precious.txt").write_text("user file", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unowned"):
            self.run_audio()
        self.assertEqual((self.out / "precious.txt").read_text(), "user file")

    def test_audit_binding_and_artifact_changes_rejected(self):
        path = self.args.output_dir / "train.jsonl"
        before = path.read_bytes()
        path.write_bytes(before + b"{}\n")
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.run_audio()
        path.write_bytes(before)
        audit_path = self.args.output_dir / "audit_manifest.json"
        audit = audio.load_json(audit_path)
        audit["binding"]["not_the_same_audit"] = True
        audit["manifest_sha256"] = audio.digest({k: v for k, v in audit.items() if k != "manifest_sha256"})
        audio.atomic_json(audit_path, audit)
        with self.assertRaisesRegex(ValueError, "passed audit"):
            self.run_audio()

    def test_paths_bounds_lock_and_extra_clip_checks(self):
        for value in ("../x.wav", "/x.wav", "C:/x.wav", "a\\b", "a//b", "a/./b"):
            with self.assertRaises(ValueError):
                audio.relative_path(value)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audio.materialize(self.args.output_dir, self.args.output_dir / "bad")
        self.run_audio()
        with audio.exclusive_lock(self.out.with_name(self.out.name + ".lock")):
            with self.assertRaisesRegex(RuntimeError, "another preparation"):
                audio.verify(self.out)
        extra = self.out / "swbd/extra.wav"
        extra.write_bytes(b"not in the plan")
        with self.assertRaisesRegex(ValueError, "unreferenced"):
            audio.verify(self.out)

    def test_native_8bit_odd_padding_and_24bit_exact_frames(self):
        for bits in (8, 24):
            source_root = self.base / f"native{bits}"
            source_root.mkdir()
            # Seven mono frames with an odd byte count; copy frames [2,5).
            payload = bytes(range(7 * (bits // 8)))
            source = {"channels": 1, "sample_rate": 8000, "bits_per_sample": bits}
            path = source_root / "call.wav"
            path.write_bytes(audio.pcm_header(source, len(payload)) + payload + b"\0")
            source.update(audio.wav_info(path))
            source.update(root="swbd", relative_path="call.wav", bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            spec = {"kind": "pcm_segment", "source": source, "start_frame": 2, "end_frame": 5, "duration_seconds": 3 / 8000}
            item = {"audio": spec, "audio_id": audio.digest(spec), "reference_rows": 1}
            output = self.base / f"bits{bits}"
            output.mkdir()
            [(got, entry, reused)] = audio.process_group(output, {"swbd": str(source_root)}, [item])
            expected = payload[2 * (bits // 8):5 * (bits // 8)]
            self.assertEqual((output / entry["relative_path"]).read_bytes()[44:], expected + b"\0")
            self.assertEqual(entry["total_frames"], 3)
            self.assertFalse(reused)
            for start, end in ((-1, 2), (2, 8), (4, 4), (0, 240001)):
                bad = json.loads(json.dumps(item))
                bad["audio"].update(start_frame=start, end_frame=end)
                with self.assertRaisesRegex(ValueError, "frame range"):
                    audio.process_group(output, {"swbd": str(source_root)}, [bad])

    def test_mapping_corruption_detected_even_if_artifact_resealed(self):
        self.run_audio()
        path = self.out / "train_audio.jsonl"
        rows = list(audio.read_jsonl(path))
        old = rows[0]["staging_relative_path"]
        rows[0]["staging_relative_path"] = "x" * len(old)
        with path.open("wb") as stream:
            for row in rows:
                audio.write_row(stream, row)
        manifest = audio.load_json(self.out / "manifest.json")
        manifest["artifacts"]["train_audio.jsonl"] = audio.source_identity(path)
        manifest["manifest_sha256"] = audio.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        audio.atomic_json(self.out / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            audio.verify(self.out)

    def test_actual_cli_uses_only_standard_library(self):
        # Fixtures above use PyArrow/tokenizers; the production subprocess must
        # not import either, nor any waveform decoder or ML package.
        guard = """
import importlib.abc, runpy, sys
from pathlib import Path
blocked = {'torch','transformers','soundfile','torchaudio','datasets','pyarrow','tokenizers','numpy','librosa','av','audioread'}
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise RuntimeError('forbidden production dependency: ' + fullname)
sys.meta_path.insert(0, Guard())
entry = sys.argv.pop(1)
runpy.run_path(entry, run_name='__main__')
"""
        entry = ROOT / "code/RSmol/samsone_speech_stage1_audio/materialize.py"
        args = ["--input-dir", str(self.args.output_dir), "--output-dir", str(self.out), "--workers", "1"]
        for extra, event in ((["--check-args"], "ARGS"), ([], "STAGE1_AUDIO_READY"), (["--verify-only"], "STAGE1_AUDIO_VERIFIED")):
            result = subprocess.run([sys.executable, "-B", "-c", guard, str(entry), *args, *extra],
                                    cwd=ROOT, capture_output=True, text=True, timeout=60,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1])["event"], event)


if __name__ == "__main__":
    unittest.main()
