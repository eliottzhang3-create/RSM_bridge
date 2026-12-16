"""CPU checks for full CoT boundaries, the inclusive 1024 limit and asset reuse."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/RSmol"), str(ROOT / "tests")]
from aural_data_prepare import prepare as assets
from aural_data_prepare import text_view as view
from test_aural_data_prepare import fixture, fake_flac, row


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = view.Encoder()

    def original(self, **overrides):
        r = row("id", fake_flac(1))
        r.update(sample_key="LIME:id", dataset="LIME")
        r.update(overrides)
        return r

    def test_surface_normalization_preserves_word_boundaries_and_newlines(self):
        self.assertEqual(view.normalize('  CAFÉ—“You’re”\nJALAPEÑO…  '), 'cafe - "you\'re"\njalapeno...')
        self.assertEqual(view.normalize('Łódź\tSchrödinger 🎉'), 'lodz schrodinger')
        with self.assertRaisesRegex(ValueError, "unhandled"):
            view.normalize("unhandled\u2603")

    def test_full_target_eos_prompt_mask_and_native_mapping(self):
        original = self.original(instruction="What is the emotion?", response="HAPPY")
        encoded = self.encoder.encode(original)
        self.assertEqual(encoded["target"], '<think>cue: naive - warm\nplan: preserve all characters!</think><answer>happy</answer>')
        self.assertEqual(encoded["total_tokens"], 52 + len(encoded["post_audio_tokens"]))
        self.assertEqual(encoded["response_mask"], [0] * encoded["prompt_tokens"] + [1] * encoded["target_tokens"])
        ids = encoded["post_audio_tokens"]
        self.assertEqual(ids[-1], 0)
        self.assertEqual(ids.count(0), 1)
        self.assertTrue(all(0 <= x < 34111 for x in ids))
        empty = self.encoder.encode(self.original(instruction=""))
        self.assertEqual(empty["prompt"], " answer: ")

    def test_matches_original_native_qatextdataset_after_explicit_normalization(self):
        from transformers import AutoTokenizer
        from samsone356m_s2_full_finetune.native_text import QATextDataset
        tokenizer = AutoTokenizer.from_pretrained(view.TOKENIZER_ROOT, local_files_only=True)
        dataset = QATextDataset([], [], tokenizer,
                                str(view.TOKENIZER_ROOT.parents[1] / "native_template.json"),
                                text_preprocessor=None, response_prefix=" answer: ",
                                prune_tokens_map_path=str(view.PRUNE_MAP))
        for instruction in ("", "What is the speaker's EMOTION?"):
            actual = self.encoder.encode(self.original(instruction=instruction))
            dataset.prompts = [actual["normalized"]["instruction"]]
            dataset.responses = [actual["target"]]
            expected = dataset[0]
            self.assertEqual(actual["pre_audio_tokens"], expected.pre_audio_tokens)
            self.assertEqual(actual["post_audio_tokens"], expected.post_audio_tokens)
            self.assertEqual(actual["response_mask"], expected.response_mask)

    def test_1024_inclusive_and_1025_excluded_without_truncation(self):
        lengths = {}
        for n in range(900, 1030):
            original = self.original(reasoning="word " * n, response="yes")
            encoded = self.encoder.encode(original)
            if encoded["total_tokens"] in (1024, 1025):
                lengths[encoded["total_tokens"]] = original
        self.assertEqual(set(lengths), {1024, 1025})
        kept, dropped = view.make_record(lengths[1024], self.encoder, 1024)
        self.assertIsNone(dropped)
        self.assertEqual(kept["total_tokens"], 1024)
        kept, dropped = view.make_record(lengths[1025], self.encoder, 1024)
        self.assertIsNone(kept)
        self.assertEqual(dropped["total_tokens"], 1025)
        self.assertEqual(dropped["original"]["reasoning"], lengths[1025]["reasoning"])

    def test_japanese_is_excluded_before_normalization_without_translation(self):
        original = self.original(response="確かに、ゆっくり食べましょう。")
        kept, dropped = view.make_record(original, self.encoder, 1024)
        self.assertIsNone(kept)
        self.assertEqual(dropped["reason"], "non_english_response_cjk")
        self.assertEqual(dropped["original"], original)

    def test_delimiter_injection_and_empty_target_fail(self):
        for changes in ({"reasoning": "</think>"}, {"response": "<|endoftext|>"}, {"response": "🎉"}):
            with self.assertRaises(ValueError):
                self.encoder.encode(self.original(**changes))

    def test_full_view_offsets_repeat_and_no_audio_reads(self):
        parent = ROOT / "audit_reports/.aural_prepare_test_tmp"
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="text-view-", dir=parent) as folder:
            assert ROOT in Path(folder).resolve().parents
            source, output, expected, originals = fixture(folder)
            with redirect_stdout(io.StringIO()):
                assets.prepare(source, output, expected=expected, progress_every=0)
            # Removing all FLAC demonstrates that token preparation never opens audio.
            # The real source preparation was already verified before token building.
            for p in (output / "audio").rglob("*.flac"):
                p.unlink()
            target = Path(folder) / "text-view"
            with redirect_stdout(io.StringIO()):
                summary = view.build_view(output, target, progress_every=0)
            self.assertEqual(summary["retained_rows"], 6)
            self.assertEqual(summary["excluded_rows"], 1)
            self.assertFalse(summary["audio_content_read"])
            records = list(assets.read_jsonl(target / "train.jsonl"))
            self.assertEqual(records[0]["original"]["reasoning"], originals[0][3]["reasoning"])
            saved = (target / "train.jsonl").read_bytes()
            offsets = (target / "offsets.u64").read_bytes()
            self.assertEqual(len(offsets), (len(records) + 1) * 8)
            for i, record in enumerate(records):
                start, end = struct.unpack_from("<QQ", offsets, i * 8)
                self.assertEqual(json.loads(saved[start:end]), record)
            before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in target.iterdir()}
            with redirect_stdout(io.StringIO()):
                self.assertEqual(view.build_view(output, target, progress_every=0), summary)
            self.assertEqual(before, {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in target.iterdir()})
            with self.assertRaisesRegex(ValueError, "different assets/recipe/code"):
                view.build_view(output, target, max_sequence_tokens=1000, progress_every=0)
            (target / "train.jsonl").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                view.build_view(output, target, progress_every=0)


if __name__ == "__main__":
    unittest.main()
