"""Real Parquet export/resume/integrity tests. Synthetic FLAC is header-only.

The tool deliberately never decodes frames. A separate acceptance check also
exports real embedded FLAC samples from the available local datasets.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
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

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/RSmol"))
from aural_data_prepare import prepare as tool


def fake_flac(seed):
    # STREAMINFO + opaque fixture payload; not claimed to be decodable FLAC.
    value = (16000 << 44) | (15 << 36) | (16000 + seed)
    info = b"\0" * 10 + value.to_bytes(8, "big") + b"\0" * 16
    return b"fLaC\x80\0\0\x22" + info + b"OPAQUE_TEST_BYTES" + bytes([seed])


def row(sample_id, audio, *, instruction="", response="That sounds hard—I'm here."):
    return {"id": sample_id, "audio": {"bytes": audio, "path": "../../never-use-this-path.wav"},
            "instruction": instruction, "transcript": "  Original TRANSCRIPT.\n",
            "reasoning": "  Cue: naïve—warm\nPlan: preserve ALL characters!  ",
            "response": response, "language": "en", "source": "test-source"}


SCHEMA = pa.schema([
    ("id", pa.string()), ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    *[(k, pa.string()) for k in tool.TEXT_FIELDS[1:]],
], metadata={b"huggingface": b'{"info":{"test":true}}'})


def fixture(folder, records=None):
    source = Path(folder) / "source"
    output = Path(folder) / "prepared"
    records = records or {
        "EmotionCOT": [row("e/0", fake_flac(1), instruction="What emotion?", response="Happy"),
                       row("e1", fake_flac(1), instruction="Another question?", response="Different target"),
                       row("e2", fake_flac(2), instruction="What emotion?")],
        "HumanSpeech_en": [row("h0", fake_flac(3)), row("h1", fake_flac(4), response="確かに、ゆっくり食べましょう。")],
        "LIME": [row("l0", fake_flac(5)), row("l1", fake_flac(6), response=" Keep\nthis ‘reply’ EXACTLY! ")],
    }
    expected, originals = {}, []
    for dataset in tool.DATASETS:
        folder = source / dataset
        if dataset == "LIME":
            folder = folder / "data/LIME_en"
        folder.mkdir(parents=True)
        groups = [records[dataset][:2], records[dataset][2:]] if len(records[dataset]) > 2 else [records[dataset]]
        entries = []
        for number, group in enumerate(groups):
            p = folder / f"train-{number:05d}.parquet"
            pq.write_table(pa.Table.from_pylist(group, schema=SCHEMA), p, compression="NONE")
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            entries.append((p.name, p.stat().st_size, sha, len(group)))
            originals.extend((dataset, p.relative_to(source).as_posix(), i, r) for i, r in enumerate(group))
        h = hashlib.sha256()
        for name, size, sha, _ in entries:
            h.update(f"{name}\t{size}\t{sha}\n".encode())
        expected[dataset] = {"files": len(entries), "rows": sum(v[3] for v in entries),
                             "bytes": sum(v[1] for v in entries), "inventory_sha256": h.hexdigest()}
    return source, output, expected, originals


class ExportTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / "audit_reports/.aural_prepare_test_tmp"
        parent.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=parent)
        self.folder = Path(self.temp.name).resolve()
        assert ROOT in self.folder.parents  # Every test cleanup stays inside this workspace.
        self.addCleanup(self.temp.cleanup)
        self.source, self.output, self.expected, self.originals = fixture(self.folder)

    def run_export(self, **options):
        with redirect_stdout(io.StringIO()):
            return tool.prepare(self.source, self.output, expected=self.expected, progress_every=0, **options)

    def run_verify(self):
        return tool.verify_dataset(self.output, progress_every=0)

    def test_exact_original_text_audio_provenance_dedup_and_sources_unchanged(self):
        before = {p: p.read_bytes() for p in self.source.rglob("*.parquet")}
        summary = self.run_export(batch_size=1)
        self.assertEqual((summary["rows"], summary["unique_audio_files"]), (7, 6))
        self.assertEqual(summary["cjk_response_rows_preserved"], 1)
        self.assertEqual(summary["duplicate_audio_reference_rows"], 1)
        exported = list(tool.read_jsonl(self.output / "metadata.jsonl"))
        for saved, (dataset, parquet, index, original) in zip(exported, self.originals):
            self.assertEqual({k: saved[k] for k in tool.TEXT_FIELDS}, {k: original[k] for k in tool.TEXT_FIELDS})
            self.assertEqual(saved["origin"], {"parquet": parquet, "row": index, "audio_path": original["audio"]["path"]})
            self.assertEqual((self.output / saved["audio"]["path"]).read_bytes(), original["audio"]["bytes"])
            self.assertEqual(saved["dataset"], dataset)
        self.assertEqual(exported[0]["audio"]["path"], exported[1]["audio"]["path"])
        self.assertNotEqual(exported[0]["response"], exported[1]["response"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual(self.run_verify(), summary)
        report = tool.load_json(self.output / "audit_report.json")
        for field in ("audio_decoding_performed", "text_normalization_performed", "sample_filtering_performed", "archives_created", "gpu_used"):
            self.assertIs(report[field], False)
        self.assertFalse(list(self.output.rglob("*.tar*")))
        self.assertFalse(list(self.output.rglob("*.partial")))

    def test_complete_repeat_is_readonly_and_batch_size_independent(self):
        first = self.run_export(batch_size=1)
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual(self.run_export(batch_size=3), first)
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in before})

    def test_interrupted_export_rescans_and_reuses_verified_audio(self):
        save = tool.save_audio
        called = []

        def interrupt(*args):
            if called:
                raise RuntimeError("simulated interruption")
            result = save(*args)
            called.append(result)
            return result

        with patch.object(tool, "save_audio", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.run_export()
        self.assertFalse((self.output / "manifest.json").exists())
        cached = self.output / called[0]["path"]
        stamp = cached.stat().st_mtime_ns
        # A partial binary written before a crash is safely rewritten on resume.
        partial_hash = hashlib.sha256(fake_flac(2)).hexdigest()
        partial = self.output / tool.audio_path(partial_hash)
        partial.parent.mkdir(exist_ok=True)
        partial.with_suffix(".flac.partial").write_bytes(b"short")
        self.assertEqual(self.run_export()["rows"], 7)
        self.assertEqual(cached.stat().st_mtime_ns, stamp)
        self.assertEqual(self.run_verify()["rows"], 7)

    def test_corrupt_audio_on_resume_is_rejected_without_overwriting(self):
        with patch.object(tool, "verify_content", side_effect=RuntimeError("stop before seal")):
            with self.assertRaises(RuntimeError):
                self.run_export()
        audio = next((self.output / "audio").rglob("*.flac"))
        audio.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.run_export()
        self.assertEqual(audio.read_bytes(), b"corrupt")
        self.assertFalse((self.output / "manifest.json").exists())

    def test_wrong_source_snapshot_is_rejected_before_export(self):
        expected = json.loads(json.dumps(self.expected))
        expected["LIME"]["inventory_sha256"] = "0" * 64
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "audited snapshot"):
            tool.prepare(self.source, self.output, expected=expected)
        self.assertFalse(self.output.exists())

    def test_original_source_change_before_completion_prevents_seal(self):
        verify = tool.verify_content

        def change(*args, **kwargs):
            result = verify(*args, **kwargs)
            p = next(self.source.rglob("*.parquet"))
            with p.open("ab") as stream:
                stream.write(b"changed")
            return result

        with patch.object(tool, "verify_content", side_effect=change):
            with self.assertRaises(Exception):
                self.run_export()
        self.assertFalse((self.output / "manifest.json").exists())

    def test_existing_unknown_output_and_overlapping_path_are_rejected(self):
        self.output.mkdir()
        sentinel = self.output / "user-file.txt"
        sentinel.write_text("KEEP", encoding="utf-8")
        with self.assertRaises(Exception):
            self.run_export()
        self.assertEqual(sentinel.read_text(), "KEEP")
        with self.assertRaisesRegex(ValueError, "overlap"):
            tool.prepare(self.source, self.source / "new", expected=self.expected)

    def test_concurrent_preparation_lock_is_exclusive(self):
        lock = self.output.with_name(self.output.name + ".lock")
        with tool.exclusive_lock(lock):
            with self.assertRaisesRegex(RuntimeError, "another preparation"):
                self.run_export()

    def test_corrupt_export_and_metadata_are_detected(self):
        self.run_export()
        audio = next((self.output / "audio").rglob("*.flac"))
        original = audio.read_bytes()
        audio.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.run_verify()
        audio.write_bytes(original)
        with (self.output / "metadata.jsonl").open("ab") as stream:
            stream.write(b"{}\n")
        with self.assertRaisesRegex(ValueError, "changed metadata artifact"):
            self.run_verify()

    def test_unreferenced_audio_and_incomplete_completion_manifest_are_rejected(self):
        self.run_export()
        sha = hashlib.sha256(fake_flac(99)).hexdigest()
        extra = self.output / tool.audio_path(sha)
        extra.parent.mkdir(exist_ok=True)
        extra.write_bytes(fake_flac(99))
        with self.assertRaisesRegex(ValueError, "unreferenced"):
            self.run_verify()
        (self.output / "manifest.json").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "completion manifest"):
            self.run_verify()

    def test_invalid_header_and_non_english_rows_fail_without_filtering(self):
        with patch.object(tool, "flac_header", side_effect=ValueError("invalid header")):
            with self.assertRaisesRegex(ValueError, "invalid header"):
                self.run_export()
        self.assertFalse((self.output / "manifest.json").exists())
        for field, value in (("response", " "), ("reasoning", ""), ("language", "zh")):
            invalid = row("invalid", fake_flac(1))
            invalid[field] = value
            with self.assertRaises(ValueError):
                tool.validate_text(invalid)

    def test_escaping_original_names_never_become_output_paths(self):
        self.run_export()
        for p in (self.output / "audio").rglob("*.flac"):
            self.assertEqual(p.name, hashlib.sha256(p.read_bytes()).hexdigest() + ".flac")
        self.assertFalse((self.folder / "never-use-this-path.wav").exists())

    def test_portable_output_and_verify_cli_need_no_pyarrow_audio_or_gpu_imports(self):
        summary = self.run_export()
        copied = self.folder / "relocated"
        assert self.folder in copied.resolve().parents
        shutil.copytree(self.output, copied)
        code = r'''
import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pyarrow','numpy','torch','transformers','datasets','soundfile','torchaudio'}:
            raise RuntimeError('forbidden import: '+fullname)
sys.meta_path.insert(0, Block())
script, output = sys.argv[1:]
sys.argv = [script, '--source-root', '/nonexistent', '--output-dir', output, '--verify-only', '--progress-every', '0']
runpy.run_path(script, run_name='__main__')
'''
        result = subprocess.run([sys.executable, "-B", "-c", code, tool.__file__, str(copied)],
                                text=True, capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(json.loads(result.stdout)["rows"], summary["rows"])

    def test_check_args_does_not_read_assets_or_write_output(self):
        result = subprocess.run([sys.executable, "-B", tool.__file__, "--source-root", str(self.folder / "missing"),
                                 "--output-dir", str(self.output), "--check-args"], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["event"], "ARGS")
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
