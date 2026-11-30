"""Cross-route checks with actual native-model states and AdamW payloads."""
import copy
import importlib
from pathlib import Path
import unittest

import torch

from test_samsone_s2_l18_21x3_concat_gate import TrainingTests


RANGES = ((11, 14), (18, 21), (23, 26))


def namespace(start, end):
    return f"samsone_s2_l{start}_{end}x3_concat_gate"


class CrossRangeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = TrainingTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        model, self.batch = self.fixture.batch()
        self.models = {(18, 21): model}
        for span in ((11, 14), (23, 26)):
            module = importlib.import_module("test_" + namespace(*span))
            self.models[span] = module.tiny_bundle(self.fixture.token_dir)[0]
        self.contracts = {span: importlib.import_module(namespace(*span) + ".contract") for span in RANGES}
        self.preflights = {span: importlib.import_module(namespace(*span) + ".preflight") for span in RANGES}
        self.checkpoints = {span: importlib.import_module(namespace(*span) + ".checkpoint") for span in RANGES}

    def test_same_initial_values_and_only_four_correct_high_lr_layers(self):
        reference = self.models[(11, 14)].state_dict()
        for (start, end), model in self.models.items():
            state = model.state_dict()
            self.assertEqual(set(state), set(reference))
            for name, value in reference.items():
                self.assertTrue(torch.equal(value, state[name]), name)
            contract = self.contracts[(start, end)]
            optimizer = self.preflights[(start, end)].build_optimizer(model, contract.geometry(1000, 1, 1, 1))
            names = {id(p): name for name, p in model.named_parameters()}
            grouped = {group["lr_group"]: {names[id(p)] for p in group["params"]} for group in optimizer.param_groups}
            expected = {name for name, p in model.named_parameters()
                if ".model.layers." in name and start-1 <= int(name.split(".model.layers.")[1].split(".")[0]) < end}
            self.assertEqual(grouped["loop"], expected)
            self.assertEqual(len(grouped["gate"]), 2)
            model.eval()
            with torch.no_grad():
                self.assertTrue(bool(torch.isfinite(model(self.batch))))
            self.assertEqual(model.audio_lm.text_model.model.model.last_layer_trace,
                tuple(range(start-1)) + tuple(range(start-1, end))*3 + tuple(range(end, 30)))

    def test_all_pairwise_full_checkpoint_rejections_and_forged_labels(self):
        payloads, optimizers, contracts = {}, {}, {}
        for span in RANGES:
            model, recipe = self.models[span], self.contracts[span]
            geometry = recipe.geometry(1000, 1, 1, 1)
            contracts[span] = {"geometry": geometry, "recipe": recipe.RECIPE}
            optimizer = self.preflights[span].build_optimizer(model, geometry)
            optimizer.zero_grad(set_to_none=True)
            model(self.batch).backward()
            optimizer.step()
            for group in optimizer.param_groups:
                group["lr"] = recipe.lr_at(1, geometry, group["lr_group"])
            checkpoint = self.checkpoints[span]
            model_module = importlib.import_module(namespace(*span) + ".model")
            payloads[span] = checkpoint.payload(model, optimizer, contracts[span], 1,
                [checkpoint.rng_state(torch.device("cpu"))], model_module.frozen_digest(model))
            optimizers[span] = optimizer
            self.assertEqual(checkpoint.validate(payloads[span], model, optimizer, contracts[span]), 1)
        for source in RANGES:
            for target in RANGES:
                if source == target:
                    continue
                with self.assertRaises(ValueError):
                    self.checkpoints[target].validate(payloads[source], self.models[target],
                        optimizers[target], contracts[target])
                forged = copy.deepcopy(payloads[source])
                forged.update(route=self.contracts[target].ROUTE, contract=contracts[target],
                    contract_sha256=self.contracts[target].digest(contracts[target]))
                # Same model tensor names/shapes and same LR values cannot hide
                # a wrong assignment of layer names to optimizer groups.
                with self.assertRaisesRegex(ValueError, "optimizer named inventory"):
                    self.checkpoints[target].validate(forged, self.models[target],
                        optimizers[target], contracts[target])

    def test_production_sources_only_differ_in_range_and_namespace(self):
        root = Path(__file__).resolve().parents[1]
        parent = root / "code/RSmol/samsone_s2_l11_14x3_concat_gate"
        for start, end in RANGES[1:]:
            package = root / "code/RSmol" / namespace(start, end)
            paths = [*package.glob("*.py"), package / "run.sh",
                     root / "code/RSmol" / f"run_{namespace(start, end)}_3090.sh"]
            for path in paths:
                source = parent / path.name if path.parent == package else root / "code/RSmol/run_samsone_s2_l11_14x3_concat_gate_3090.sh"
                value = path.read_text(encoding="utf-8").replace(f"l{start}_{end}", "l11_14")
                value = value.replace(f"l{start}x3", "l11x3").replace(f"L{start}-{end}", "L11-14")
                if path.name == "contract.py":
                    value = value.replace(f"tuple(range({start-1})) + tuple(range({start-1}, {end})) * 3 + tuple(range({end}, 30))",
                        "tuple(range(10)) + tuple(range(10, 14)) * 3 + tuple(range(14, 30))")
                    value = value.replace(f'"layers_one_based": {list(range(start, end+1))}',
                        '"layers_one_based": [11, 12, 13, 14]')
                if path.name == "model.py":
                    value = value.replace(f"in range({start-1}, {end})", "in range(10, 14)")
                if path.name == "recurrent.py":
                    value = value.replace(f"physical == {start-1}:", "physical == 10:")
                    value = value.replace(f"physical == {end-1}:", "physical == 13:")
                self.assertEqual(value, source.read_text(encoding="utf-8"), str(path))


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromTestCase(CrossRangeTests)
