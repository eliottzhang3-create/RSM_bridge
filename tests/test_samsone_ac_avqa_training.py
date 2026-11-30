"""Merged publication -> both real native training indices, without audio audit."""
from __future__ import annotations

import copy
import ast
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mizar_s3_data_prepare.io_utils import digest, iter_rows
from samsone_ac_avqa_training_data import FORMAT, training_rows, verify_text_audit
from samsone_ac_avqa_training_fixture import training_fixture
from test_samsone_s2_full_finetune import tokenizer_files, tiny_bundle

ROUTES = ("samsone_s2_full_finetune", "samsone_s2_l11_25x3_concat_gate")


class MergedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="merged-training-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tokens = self.folder / "tokenizer"
        tokenizer_files(self.tokens)

    def test_both_indices_preserve_all_stages_views_targets_and_paths(self):
        f = training_fixture(self.folder, 9)
        original = list(iter_rows(f.output / "train.jsonl"))
        self.assertEqual({r["origin"]["stage"] for r in original}, {"s1", "s2"})
        self.assertIn("audiomcq_cot", {r["view"] for r in original})
        indexed = []
        for route in ROUTES:
            data = importlib.import_module(route + ".data")
            with patch("samsone_stage1.audio.load_audio", side_effect=AssertionError("no admission decoding")):
                index = data.build_index(f.output, self.tokens, self.folder / route)
                self.assertEqual(data.build_index(f.output, self.tokens, self.folder / route), index)
            seal = data.verify_index(index)
            self.assertEqual(seal["binding"]["training_data_format"], FORMAT)
            self.assertEqual(seal["source_counts"], {"AudioCaps": 8, "AVQA": 1})
            records = data.Records(index)
            self.addCleanup(records.close)
            indexed.append([records[i] for i in range(len(records))])
            for raw, item in zip(original, indexed[-1]):
                self.assertEqual(item["metadata_sha256"], digest(raw))
                self.assertEqual(item["sample_key"], raw["sample_key"])
                self.assertEqual(item["path"], raw["resolved_path"])
                self.assertEqual(item["view"], raw["view"])
                verify_text_audit(raw, item)
                self.assertEqual(item["post"].count(0), 1)
                self.assertEqual(sum(item["response"]), raw["text_audit"]["answer_tokens_including_eos"])
            cot = next(r for r in indexed[-1] if r["view"] == "audiomcq_cot")
            self.assertGreater(sum(cot["response"]), 4)  # Full reasoning, not just the answer letter.
            self.assertEqual(len({r["path"] for r in indexed[-1]}), 2)
            self.assertTrue(any(":s1:audiomcq_cot" in name for name in seal["probe_rows"]))
        self.assertEqual(indexed[0], indexed[1])

    def test_actual_native_token_drift_is_rejected_by_both_indexers(self):
        f = training_fixture(self.folder, 2)
        for route in ROUTES:
            data = importlib.import_module(route + ".data")
            encode = data.encode_record
            def wrong(row, text):
                result = encode(row, text)
                result["post"][0] += 1
                return result
            with patch.object(data, "encode_record", side_effect=wrong):
                with self.assertRaisesRegex(ValueError, "sealed text_audit"):
                    data.build_index(f.output, self.tokens, self.folder / route)

    def test_changed_map_is_rejected_and_explicit_row_map_must_match(self):
        f = training_fixture(self.folder, 2)
        p = f.output / "audio_path_map.jsonl"
        rows = list(iter_rows(p))
        rows[0]["resolved_path"] = str(f.avwav)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "row/map"):
            list(training_rows(f.output))
        for route in ROUTES:
            data = importlib.import_module(route + ".data")
            with self.assertRaisesRegex(ValueError, "merged artifact changed"):
                data.build_index(f.output, self.tokens, self.folder / route)

    def test_publication_above_current_training_limit_never_truncates(self):
        from test_samsone_ac_avqa_data_prepare import Fixture
        f = Fixture(self.folder)
        f.rows[3]["answer"] = "car engine " * 300
        f.save()
        f.run(max_sequence_tokens=2000)
        for route in ROUTES:
            data = importlib.import_module(route + ".data")
            with self.assertRaisesRegex(ValueError, "no truncation"):
                data.build_index(f.output, self.tokens, self.folder / route)

    def test_old_s2_dataset_and_old_index_are_rejected(self):
        f = training_fixture(self.folder, 2)
        for route in ROUTES:
            data = importlib.import_module(route + ".data")
            contract = importlib.import_module(route + ".contract")
            with self.assertRaisesRegex(ValueError, "merged manifest"):
                data.build_index(f.s2.output, self.tokens, self.folder / route)
            old = self.folder / (route + "-old-index")
            old.mkdir()
            contract.seal_json(old / "index.json", {"status": "PASS", "binding": {"dataset_seal": "old"}})
            with self.assertRaisesRegex(ValueError, "different data/tokenizer/code"):
                data.verify_index(old)

    def test_old_dataset_checkpoint_binding_is_rejected(self):
        from samsone_s2_full_finetune import checkpoint, contract, model, preflight
        import torch
        net = tiny_bundle(self.tokens)[0]
        g = contract.geometry(789456)
        optimizer = preflight.build_optimizer(net, g)
        binding = {"geometry": g, "recipe": contract.RECIPE, "dataset_seal": "old-filtered-s2"}
        payload = checkpoint.payload(net, optimizer, binding, 0,
            [checkpoint.rng_state(torch.device("cpu"))], model.frozen_digest(net))
        current = copy.deepcopy(binding)
        current["dataset_seal"] = "published-merged-data"
        with self.assertRaises(ValueError):
            checkpoint.validate(payload, net, optimizer, current)

    def test_two_epoch_geometry_and_data_namespaces(self):
        from samsone_s2_full_finetune import contract as full
        from samsone_s2_l11_25x3_concat_gate import contract as loop
        self.assertNotEqual(full.ROUTE, loop.ROUTE)
        for contract in (full, loop):
            self.assertTrue(contract.ROUTE.startswith("samsone134m_ac_full_avqa_"))
            self.assertTrue(contract.DEFAULT_DATA.endswith("/data/Mizar/ac_full_avqa_merged_v1"))
            self.assertEqual(contract.RECIPE["training_data_format"], FORMAT)
            g = contract.geometry(789456)
            self.assertEqual((g["epochs"], g["steps_per_epoch"], g["total_steps"],
                g["warmup_steps"], g["last_update_rows"]), (2, 6168, 12336, 617, 80))
            self.assertEqual(g["checkpoint_steps"], [3084, 6168, 9252, 12336])
            self.assertEqual(contract.cursor(12336, g), (2, 0))

    def test_model_optimizer_training_loop_and_recipe_preserved(self):
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads((root / "audit_reports/samsone_ac_full_avqa_training_changes.json").read_text(encoding="utf-8"))
        for name, expected in baseline["preserved_lf_sha256"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)
        for key, expected in baseline["preserved_function_ast_sha256"].items():
            name, function = key.rsplit(":", 1)
            node = next(n for n in ast.parse((root / name).read_text(encoding="utf-8")).body
                        if isinstance(n, ast.FunctionDef) and n.name == function)
            self.assertEqual(hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(), expected, key)
        for route in ROUTES:
            contract = importlib.import_module(route + ".contract")
            before = dict(baseline["previous_recipes"][route])
            current = json.loads(json.dumps(contract.RECIPE))
            before.pop("route")
            current.pop("route")
            current.pop("training_data_format")
            self.assertEqual(current, before)
