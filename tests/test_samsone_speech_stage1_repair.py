"""Real incremental audit copying, exact repair rules and unchanged legacy data."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from samsone_speech_stage1_prepare import prepare as tool
from samsone_speech_stage1_prepare import repair as fix
from test_samsone_speech_stage1_prepare import setup_fixture


class RepairTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "audit_reports/.speech_stage1_test_tmp"
        folder.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="repair-", dir=folder)
        self.base = Path(self.temp.name).resolve()
        assert ROOT in self.base.parents
        self.addCleanup(self.temp.cleanup)
        self.args = setup_fixture(self.base)
        self.output = self.base / "repaired"

    def legacy_audit(self, *, unknown=False):
        # The production audit implementation is the original exact source;
        # only its inventory is pinned to the original pre-repair file set.
        transcript = next(self.args.swbd_root.rglob("*-trans.text"))
        lines = ["{alrighty} uh", "[disea-/diesel] uh diesel engine", "to[laughter-s[omething]-] to see",
                 "becau[se_1]-", "401[K]- 401K", "{pricewise} [splace/space]"]
        if unknown:
            lines.append("[unexplained] text")
        with transcript.open("a", encoding="utf-8") as stream:
            for i, text in enumerate(lines, 100):
                stream.write(f"sw2001A-ms98-a-{i:04} 1.0 2.0 {text}\n")
        p = self.args.daily_root / "metadata.json"
        daily = json.loads(p.read_text())
        daily["1451"]["1"]["text"] = "I---I'm proud of you."
        daily["1451"]["2"]["text"] = "Nancy Brown \u3002"
        # Both pair2->3 and pair3->4 now have equal speaker IDs.
        daily["1451"]["3"]["speaker"] = 0
        p.write_text(json.dumps(daily), encoding="utf-8")
        with patch.object(tool, "code_identity", return_value=fix.LEGACY_CODE), redirect_stdout(io.StringIO()):
            result = tool.audit(self.args)
        self.assertFalse(result["summary"]["ready_for_manifest"])
        return result

    def repair(self):
        with redirect_stdout(io.StringIO()):
            return fix.repair(self.args.output_dir, self.output)

    def test_rules_preserve_spoken_words_partial_fragments_and_boundaries(self):
        cases = {
            "{alrighty} {pricewise}": "alrighty pricewise",
            "[disea-/diesel] uh diesel": "disea- uh diesel",
            "to[laughter-s[omething]-] to see": "to s- to see",
            "becau[se_1]-": "becau-",
            "401[K]- 401K": "401- 401K",
            "that's [laughter-ri-]": "that's ri-",
            "[laughter-[th]at]": "at",
            "[dis[ea]-/diesel]": "dis-",
            "uh-huh um": "uh-huh um",
        }
        for raw, expected in cases.items():
            self.assertEqual(fix.clean_swbd_v2(raw), expected, raw)
        with self.assertRaises(tool.Rejected):
            fix.clean_swbd_v2("[unexplained] text")
        with self.assertRaises(tool.Rejected):
            fix.clean_swbd_v2("{free form comment} text")
        with self.assertRaisesRegex(tool.Rejected, "unintelligible"):
            fix.clean_swbd_v2("word[unintelligible]here")
        enc = fix.RepairTextEncoder().encode("dailytalk", "id", "I---I’m Nancy Brown 。", 1234)
        self.assertEqual(enc["target"], "i - i'm nancy brown .")
        self.assertEqual(enc["post_audio_tokens"][-1], 0)

    def test_repair_reuses_all_prior_tokens_and_mp3s_no_decode_parent_immutable(self):
        parent = self.legacy_audit()
        before = {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in self.args.output_dir.iterdir() if p.is_file()}
        connection = sqlite3.connect(str(self.args.output_dir / "candidates.sqlite"))
        old_rows = dict(connection.execute("SELECT key,record FROM candidates"))
        connection.close()
        # MP3 sources may even be unavailable during repair: their headers are
        # reused, while final build will still stat the selected source files.
        with patch.object(tool, "mp3_info", side_effect=AssertionError("MP3 reopened")):
            result = self.repair()
        self.assertTrue(result["summary"]["ready_for_manifest"], result["summary"])
        outcome = result["summary"]["incremental_repair"]
        self.assertEqual(outcome["recovered_rows"], 8)
        self.assertEqual(outcome["reviewed_excluded_rows"], 2)
        self.assertEqual(result["summary"]["mp3_audio_reopened"], 0)
        self.assertEqual(result["summary"]["eligible_counts"]["para_audio_valid"], 2)
        self.assertEqual(before, {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                                  for p in self.args.output_dir.iterdir() if p.is_file()})
        connection = sqlite3.connect(str(self.output / "candidates.sqlite"))
        new_rows = dict(connection.execute("SELECT key,record FROM candidates"))
        connection.close()
        self.assertEqual({k: new_rows[k] for k in old_rows}, old_rows)
        self.assertEqual(len(new_rows), len(old_rows) + 8)
        self.assertEqual(result["binding"]["repair_parent_manifest_sha256"], parent["manifest_sha256"])
        with redirect_stdout(io.StringIO()):
            final = tool.build(self.output)
        self.assertEqual(final["summary"]["rows"], 18)
        self.assertEqual(tool.verified_manifest(self.output, "manifest.json")["summary"], final["summary"])

    def test_unhandled_markers_still_review_not_bypass(self):
        self.legacy_audit(unknown=True)
        result = self.repair()
        self.assertFalse(result["summary"]["ready_for_manifest"])
        self.assertEqual(result["summary"]["blocking_exclusions"], {"swbd:swbd_annotation_unknown": 1})
        with self.assertRaisesRegex(ValueError, "blocking exclusions"):
            tool.build(self.output)

    def test_repeat_reuses_completed_output_and_modified_parent_is_rejected(self):
        self.legacy_audit()
        result = self.repair()
        before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.output.iterdir() if p.is_file()}
        self.assertEqual(self.repair()["summary"], result["summary"])
        self.assertEqual(before, {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.output.iterdir() if p.is_file()})
        (self.args.output_dir / "excluded.jsonl").write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.repair()

    def test_interruption_then_resume_and_unknown_producer_refused(self):
        self.legacy_audit()
        with patch.object(fix, "replay", side_effect=RuntimeError("interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.repair()
        self.assertFalse((self.output / "audit_manifest.json").exists())
        self.assertTrue(self.repair()["summary"]["ready_for_manifest"])
        with patch.object(fix, "LEGACY_CODE", {"unknown": "producer"}):
            with self.assertRaisesRegex(ValueError, "known v1 audit producer"):
                self.repair()

    def test_metadata_and_cached_wav_change_are_not_ignored(self):
        self.legacy_audit()
        path = self.args.swbd_root / "audio/swb1/sw2001_a.wav"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "cached WAV source changed"):
            self.repair()
        self.assertFalse((self.output / "audit_manifest.json").exists())

    def test_actual_repair_build_verify_cli_without_pyarrow_or_decoders(self):
        self.legacy_audit()
        runner = r'''
import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','transformers','soundfile','torchaudio','datasets','pyarrow'}:
            raise RuntimeError('forbidden dependency: '+fullname)
sys.meta_path.insert(0,Block())
script=sys.argv[1];sys.argv=sys.argv[1:]
runpy.run_path(script,run_name='__main__')
'''
        commands = [[fix.__file__, "--source-dir", str(self.args.output_dir), "--output-dir", str(self.output)],
                    [tool.__file__, "build", "--output-dir", str(self.output)],
                    [tool.__file__, "verify", "--output-dir", str(self.output)]]
        for command in commands:
            result = subprocess.run([sys.executable, "-B", "-c", runner, *command],
                                    capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("STAGE1_", result.stdout)


if __name__ == "__main__":
    unittest.main()
