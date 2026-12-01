"""The modified twelve-layer trainer uses the published mixed-source contract."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import test_samsone_ac_avqa_training as merged_tests
from samsone_s2_l11_22x3_loopres import checkpoint, contract, model, preflight
from samsone_s2_l11_22x3_loopres import data
from samsone_ac_avqa_training_fixture import training_fixture
from test_samsone_s2_l11_22x3_loopres import tiny_bundle


class TwelveLayerMergedTests(merged_tests.MergedTrainingTests):
    def setUp(self):
        super().setUp()
        self.routes = patch.object(merged_tests, "ROUTES", (
            "samsone_s2_l11_22x3_loopres", "samsone_s2_l11_25x3_concat_gate"))
        self.routes.start()
        self.addCleanup(self.routes.stop)

    def test_two_epoch_geometry_and_data_namespaces(self):
        g = contract.geometry(789456)
        self.assertEqual((g["epochs"], g["steps_per_epoch"], g["total_steps"],
            g["warmup_steps"], g["last_update_rows"]), (2, 6168, 12336, 617, 80))
        self.assertEqual(g["checkpoint_steps"], [3084, 6168, 9252, 12336])
        self.assertEqual(contract.cursor(12336, g), (2, 0))
        self.assertIn("ac_full_avqa_l11_22x3", contract.ROUTE)
        self.assertTrue(contract.DEFAULT_DATA.endswith("/data/Mizar/ac_full_avqa_merged_v1"))
        self.assertEqual(contract.RECIPE["training_data_format"], merged_tests.FORMAT)

    def baseline(self):
        root = Path(__file__).resolve().parents[1]
        return root, json.loads((root / "audit_reports/samsone_s2_l11_22x3_training_changes.json").read_text(encoding="utf-8"))

    def test_model_optimizer_training_loop_and_recipe_preserved(self):
        root, _ = self.baseline()
        guard = json.loads((contract.PACKAGE / "parent_sources.json").read_text())
        for name, expected in guard["files"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)
        parent = contract.PACKAGE.parent / "samsone_s2_l11_22x3_concat_gate"
        for file in ("data.py", "staging.py", "train.py", "native_text.py", "native_preprocessing.py"):
            expected = (parent / file).read_text(encoding="utf-8").replace(
                "samsone_s2_l11_22x3_concat_gate", "samsone_s2_l11_22x3_loopres").replace(
                "ac_full_avqa_l11_22x3_concat_gate", "ac_full_avqa_l11_22x3_loopres").replace(
                'used_lrs["other"]', 'used_lrs["all"]')
            self.assertEqual((contract.PACKAGE / file).read_text(encoding="utf-8"), expected, file)
        from samsone_s2_l11_22x3_concat_gate.contract import RECIPE as parent_recipe
        before = copy.deepcopy(parent_recipe)
        after = json.loads(json.dumps(contract.RECIPE))
        for value in (before, after):
            for key in ("route", "recurrence", "lr_groups"):
                value.pop(key)
            for key in ("max_lr", "min_lr"):
                value["adamw"].pop(key)
        self.assertEqual(before, after)

    def test_old_dataset_checkpoint_binding_is_rejected(self):
        net, instance, _ = tiny_bundle(self.tokens)
        f = training_fixture(self.folder, 2)
        index = data.build_index(f.output, self.tokens, self.folder / "checkpoint-index")
        records = data.Records(index)
        self.addCleanup(records.close)
        dataset = data.AudioDataset(records, instance)
        batch = data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)
        g = contract.geometry(789456)
        optimizer = preflight.build_optimizer(net, g)
        net(batch).backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = contract.lr_at(1, g, group["lr_group"])
        binding = {"geometry": g, "recipe": contract.RECIPE, "dataset_seal": "published-merged-data"}
        payload = checkpoint.payload(net, optimizer, binding, 1,
            [checkpoint.rng_state(torch.device("cpu")) for _ in range(g["world_size"])], model.frozen_digest(net))
        path = self.folder / "current-step-1.ckpt"
        checkpoint.save(path, payload)
        payload = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint.validate(payload, net, optimizer, binding), 1)
        _, baseline = self.baseline()
        old_binding = {"geometry": contract.geometry(272824), "recipe": baseline["old_recipe"],
                       "dataset_seal": "old-filtered-s2"}
        old = copy.deepcopy(payload)
        old.update(route=baseline["old_recipe"]["route"], contract=old_binding,
                   contract_sha256=contract.digest(old_binding))
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            checkpoint.validate(old, net, optimizer, binding)
        old["route"] = contract.ROUTE
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            checkpoint.validate(old, net, optimizer, binding)
        changed_data = copy.deepcopy(binding)
        changed_data["dataset_seal"] = "different-published-data"
        with self.assertRaises(ValueError):
            checkpoint.validate(payload, net, optimizer, changed_data)


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromTestCase(TwelveLayerMergedTests)
