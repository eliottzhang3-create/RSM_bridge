"""Independent native-mask recurrence, task gradients and grouped-state checks."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import create_causal_mask

from samsone_s2_l11_25x3_concat_gate import checkpoint, contract, model, preflight
from samsone_s2_l11_25x3_concat_gate.recurrent import SharedChannelGate, install
from test_samsone_s2_l11_25x3_concat_gate import TrainingTests, tiny_bundle


class RecurrenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def decoder(self, implementation="sdpa", width=16):
        cfg = LlamaConfig(hidden_size=width, intermediate_size=2*width, num_hidden_layers=30,
            vocab_size=31, num_attention_heads=2 if width == 16 else 9,
            num_key_value_heads=1 if width == 16 else 3, tie_word_embeddings=True,
            use_cache=False, attention_dropout=0.)
        cfg._attn_implementation = implementation
        lm = LlamaForCausalLM(cfg).float().eval()
        before = copy.deepcopy(lm)
        install(lm)
        return lm, before

    def test_parent_source_guard(self):
        root = Path(__file__).resolve().parents[1]
        value = json.loads((contract.PACKAGE / "parent_sources.json").read_text())
        for name, expected in value["files"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)

    def test_exact_fifteen_layer_three_pass_schedule_and_gate_positions(self):
        expected = tuple(range(10)) + tuple(range(10, 25)) * 3 + tuple(range(25, 30))
        self.assertEqual(contract.SCHEDULE, expected)
        self.assertEqual(len(expected), 60)
        recurrence = contract.RECIPE["recurrence"]
        self.assertEqual(recurrence["layers_one_based"], list(range(11, 26)))
        self.assertEqual((recurrence["passes"], recurrence["gate_calls"], recurrence["logical_layers"]), (3, 3, 60))
        lm, _ = self.decoder()
        trace, gates, handles = [], [], []
        for i, layer in enumerate(lm.model.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i)))
        handles.append(lm.model.shared_gate.register_forward_hook(lambda *_: gates.append(len(trace))))
        try:
            with torch.no_grad():
                lm(input_ids=torch.tensor([[1, 2, 3]]))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(trace, list(expected))
        self.assertEqual(gates, [25, 40, 55])
        self.assertEqual(lm.model.last_gate_trace, (1, 2, 3))
        for physical in range(30):
            self.assertEqual(trace.count(physical), 3 if 10 <= physical < 25 else 1)

    def test_model_sources_only_differ_in_range_and_namespace(self):
        root = Path(__file__).resolve().parents[1]
        parent = root / "code/RSmol/samsone_s2_l11_14x3_concat_gate"
        paths = [contract.PACKAGE / name for name in ("__init__.py", "model.py", "recurrent.py",
                 "native_text.py", "native_preprocessing.py", "checkpoint.py", "staging.py")]
        self.assertEqual(len(paths), 7)
        for path in paths:
            source = parent / path.name if path.parent == contract.PACKAGE else root / "code/RSmol/run_samsone_s2_l11_14x3_concat_gate_3090.sh"
            value = path.read_text(encoding="utf-8").replace("l11_25x3", "l11_14x3").replace("l11-25x3", "l11x3")
            edits = {
                "contract.py": (
                    ("tuple(range(10)) + tuple(range(10, 25)) * 3 + tuple(range(25, 30))",
                     "tuple(range(10)) + tuple(range(10, 14)) * 3 + tuple(range(14, 30))"),
                    ('"layers_one_based": list(range(11, 26))', '"layers_one_based": [11, 12, 13, 14]'),
                    ('"logical_layers": 60', '"logical_layers": 38')),
                "recurrent.py": (
                    ("three shared L11-25 gated passes", "three shared L11-14 gated passes"),
                    ("physical == 24:", "physical == 13:")),
                "model.py": (
                    ("in range(10, 25)", "in range(10, 14)"),
                    ("L11-25 x3", "L11-14 x3"),
                    ('"logical_layers": 60', '"logical_layers": 38'),
                    ("recurrent 60-layer/three-gate trajectory differs", "recurrent 38-layer/three-gate trajectory differs")),
                "run_samsone_s2_l11_25x3_concat_gate_3090.sh": (("L11-25x3_shared", "L11-14x3_shared"),),
            }
            for before, after in edits.get(path.name, ()):
                self.assertIn(before, value)
                value = value.replace(before, after)
            self.assertEqual(value, source.read_text(encoding="utf-8"), str(path))
        for name in ("native_sources.json", "native_template.json"):
            self.assertEqual((contract.PACKAGE / name).read_bytes(), (parent / name).read_bytes())

    def test_gate_initialization_rng_and_channel_formula(self):
        torch.manual_seed(31)
        rng = torch.get_rng_state().clone()
        gate = SharedChannelGate(576)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 664128)
        self.assertTrue(torch.equal(gate.linear.weight, torch.zeros(576, 1152)))
        self.assertTrue(torch.equal(gate.linear.bias, torch.full((576,), -2.)))
        candidate, previous = torch.randn(2, 7, 576), torch.randn(2, 7, 576)
        g = torch.sigmoid(torch.tensor(-2.))
        self.assertAlmostEqual(float(g), .119202922, places=7)
        self.assertTrue(torch.equal(gate(candidate, previous), g*candidate+(1-g)*previous))
        with torch.no_grad():
            gate.linear.weight.normal_(std=.02)
            gate.linear.bias.copy_(torch.linspace(-1, 1, 576))
        expected = torch.sigmoid(torch.nn.functional.linear(torch.cat((candidate, previous), -1),
            gate.linear.weight, gate.linear.bias))
        self.assertGreater(float(expected.detach().std()), .01)
        self.assertTrue(torch.equal(gate(candidate, previous), expected*candidate+(1-expected)*previous))
        self.assertFalse(torch.equal(gate(candidate, previous), gate(previous, candidate)))

    def test_original_weights_objects_tie_and_gate_install_once(self):
        lm, native = self.decoder()
        for name, value in native.state_dict().items():
            self.assertTrue(torch.equal(lm.state_dict()[name], value), name)
        self.assertIs(lm.get_input_embeddings().weight, lm.get_output_embeddings().weight)
        self.assertEqual(len({id(x) for x in lm.model.layers}), 30)
        self.assertEqual([x.self_attn.layer_idx for x in lm.model.layers], list(range(30)))
        with self.assertRaises(ValueError): install(lm)

    def test_eager_sdpa_all_three_gates_match_independent_recurrence(self):
        for implementation in ("eager", "sdpa"):
            lm, native = self.decoder(implementation)
            gate = lm.model.shared_gate
            with torch.no_grad():
                gate.linear.weight.normal_(std=.05)
                gate.linear.bias.uniform_(-2, 0)
            x = torch.randn(2, 9, 16)
            validity = torch.tensor([[1]*9, [1]*6+[0]*3])
            positions = torch.arange(9)
            mask = create_causal_mask(config=native.config, input_embeds=x, attention_mask=validity,
                cache_position=positions, past_key_values=None, position_ids=positions.unsqueeze(0))
            rotary = native.model.rotary_emb(x, positions.unsqueeze(0))
            observed, handles, norm_calls, gate_calls = [], [], [], []
            for i, layer in enumerate(lm.model.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _a, i=i: observed.append(i)))
            handles += [lm.model.norm.register_forward_hook(lambda *a: norm_calls.append(1)),
                        gate.register_forward_hook(lambda *a: gate_calls.append(1))]
            with torch.no_grad():
                actual = lm(inputs_embeds=x, attention_mask=validity).logits
                h = x
                def layers(indices, value):
                    for i in indices:
                        value = native.model.layers[i](value, attention_mask=mask,
                            position_ids=positions.unsqueeze(0), past_key_value=None,
                            cache_position=positions, position_embeddings=rotary)
                    return value
                h = layers(range(10), h)
                for _ in range(3):
                    old, candidate = h, layers(range(10, 25), h)
                    g = torch.sigmoid(torch.nn.functional.linear(torch.cat((candidate, old), -1),
                        gate.linear.weight, gate.linear.bias))
                    h = g*candidate+(1-g)*old
                h = layers(range(25, 30), h)
                expected = native.lm_head(native.model.norm(h))
            for handle in handles: handle.remove()
            self.assertTrue(torch.equal(actual, expected), implementation)
            self.assertEqual(observed, list(contract.SCHEDULE))
            self.assertEqual(len(gate_calls), 3)
            self.assertEqual(len(norm_calls), 1)
            with torch.no_grad():
                self.assertTrue(torch.equal(actual, lm(inputs_embeds=x, attention_mask=validity).logits))

    def test_native_padding_causality_and_no_cache(self):
        lm, _ = self.decoder()
        x = torch.randn(2, 11, 16)
        mask = torch.tensor([[1]*11, [1]*7+[0]*4])
        with torch.no_grad():
            before = lm(inputs_embeds=x, attention_mask=mask).logits
            future = x.clone()
            future[:, 8:] += 20
            after = lm(inputs_embeds=future, attention_mask=mask).logits
            self.assertTrue(torch.equal(before[:, :8], after[:, :8]))
            padded = x.clone()
            padded[1, 7:] += 30
            changed = lm(inputs_embeds=padded, attention_mask=mask).logits
            self.assertTrue(torch.equal(before[1, :7], changed[1, :7]))
        with self.assertRaises(ValueError): lm(inputs_embeds=x, use_cache=True)
        lm.model.gradient_checkpointing = True
        with self.assertRaises(ValueError): lm(inputs_embeds=x)

    def test_production_width576_decoder_and_gate(self):
        lm, native = self.decoder(width=576)
        self.assertEqual(sum(p.numel() for p in lm.model.shared_gate.parameters()), 664128)
        self.assertEqual(lm.model.shared_gate.linear.weight.shape, (576, 1152))
        x = torch.randn(1, 4, 576)
        with torch.no_grad():
            output = lm(inputs_embeds=x, attention_mask=torch.ones(1, 4)).logits
            self.assertEqual(output.shape, (1, 4, 31))
            self.assertTrue(bool(torch.isfinite(output).all()))
            self.assertFalse(torch.equal(output, native(inputs_embeds=x, attention_mask=torch.ones(1, 4)).logits))
        self.assertEqual(lm.model.last_layer_trace, contract.SCHEDULE)
        self.assertEqual(lm.model.last_gate_trace, (1, 2, 3))

    def test_all_group_lr_positions_production_budget(self):
        g = contract.geometry(789456)
        self.assertEqual((g["steps_per_epoch"], g["total_steps"], g["warmup_steps"], g["last_update_rows"]), (6168, 12336, 617, 80))
        self.assertEqual(g["checkpoint_steps"], [3084, 6168, 9252, 12336])
        for step in range(g["total_steps"]):
            lr = contract.lrs_at(step, g)
            self.assertEqual(lr["loop"], 2*lr["other"])
            self.assertEqual(lr["gate"], 4*lr["other"])
        for name, limits in contract.LR_GROUPS.items():
            self.assertEqual(contract.lr_at(0, g, name), limits["min_lr"])
            self.assertEqual(contract.lr_at(g["warmup_steps"] - 1, g, name), limits["max_lr"])
            self.assertEqual(contract.lr_at(g["total_steps"] - 1, g, name), limits["min_lr"])


class GroupedTrainingTests(TrainingTests):
    # Reuse the test data helpers without rerunning inherited tests here.
    pass


def load_tests(loader, tests, pattern):
    suite = loader.loadTestsFromTestCase(RecurrenceTests)
    for name in ("test_grouped_optimizer_unique_parameters_and_gate_task_gradients",
                 "test_grouped_checkpoint_rejects_route_gate_and_group_corruption",
                 "test_fifteen_layer_high_lr_named_membership",
                 "test_full_checkpoint_isolation_from_other_recurrent_routes"):
        suite.addTest(GroupedTrainingTests(name))
    return suite


def grouped_gradients(self):
    wrapped, batch = self.batch()
    optimizer = preflight.build_optimizer(wrapped, contract.geometry(12800))
    grouped = {group["lr_group"]: {id(p) for p in group["params"]} for group in optimizer.param_groups}
    self.assertEqual(sum(len(x) for x in grouped.values()), len(set.union(*grouped.values())))
    for name, param in wrapped.named_parameters():
        role = model.parameter_group(name)
        self.assertEqual(any(id(param) in values for values in grouped.values()), param.requires_grad)
        if param.requires_grad: self.assertIn(id(param), grouped[role])
    saved = model.frozen_digest(wrapped)
    retained, handles = [], []
    def capture(module, values, output):
        output.retain_grad()
        retained.append(output)
    core = wrapped.audio_lm.text_model.model.model
    for layer in core.layers[10:25]:
        handles.append(layer.register_forward_hook(capture))
    handles.append(core.shared_gate.register_forward_hook(capture))
    try:
        wrapped(batch).backward()
        self.assertEqual(len(retained), 48)  # 45 core-block outputs + three gate outputs.
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all())
                            and float(value.grad.norm()) > 0 for value in retained))
    finally:
        for handle in handles: handle.remove()
        retained.clear()
    audit = model.gradient_audit(wrapped, detailed=True)
    self.assertTrue(all(v > 0 for v in audit["roles"].values()))
    self.assertGreater(audit["roles"]["gate_weight"], 0)
    self.assertGreater(audit["roles"]["gate_bias"], 0)
    old = wrapped.audio_lm.text_model.model.model.shared_gate.linear.weight.detach().clone()
    optimizer.step()
    self.assertFalse(torch.equal(old, wrapped.audio_lm.text_model.model.model.shared_gate.linear.weight))
    self.assertEqual(saved, model.frozen_digest(wrapped))


def grouped_checkpoint(self):
    wrapped, batch = self.batch()
    geometry = contract.geometry(1000, 1, 1, 1)
    optimizer = preflight.build_optimizer(wrapped, geometry)
    wrapped(batch).backward()
    optimizer.step()
    for group in optimizer.param_groups: group["lr"] = contract.lr_at(1, geometry, group["lr_group"])
    c = {"geometry": geometry}
    value = checkpoint.payload(wrapped, optimizer, c, 1, [checkpoint.rng_state(torch.device("cpu"))], model.frozen_digest(wrapped))
    self.assertEqual(checkpoint.validate(value, wrapped, optimizer, c), 1)
    gate_key = "audio_lm.text_model.model.model.shared_gate.linear.weight"
    for change in (
        lambda x: x.update(route="old single pass"),
        lambda x: x["state_dict"].pop(gate_key),
        lambda x: x["optimizer"]["param_groups"][0].update(lr_group="other"),
        lambda x: x["optimizer"]["param_groups"][0].update(lr=contract.lr_at(1, geometry)),
        lambda x: x["scheduler"]["next_lr_by_group"].update(gate=.1),
    ):
        broken = copy.deepcopy(value)
        change(broken)
        with self.assertRaises(ValueError): checkpoint.validate(broken, wrapped, optimizer, c)


GroupedTrainingTests.test_grouped_optimizer_unique_parameters_and_gate_task_gradients = grouped_gradients
GroupedTrainingTests.test_grouped_checkpoint_rejects_route_gate_and_group_corruption = grouped_checkpoint


def fifteen_layer_membership(self):
    wrapped, _ = self.batch()
    optimizer = preflight.build_optimizer(wrapped, contract.geometry(12800))
    names = {id(p): name for name, p in wrapped.named_parameters()}
    groups = {g["lr_group"]: {names[id(p)] for p in g["params"]} for g in optimizer.param_groups}
    expected = {name for name, p in wrapped.named_parameters()
                if ".model.layers." in name and 10 <= int(name.split(".model.layers.")[1].split(".")[0]) < 25}
    self.assertEqual(groups["loop"], expected)
    self.assertEqual(len(groups["gate"]), 2)
    self.assertEqual({int(n.split(".model.layers.")[1].split(".")[0]) for n in groups["loop"]}, set(range(10, 25)))
    self.assertEqual({int(n.split(".model.layers.")[1].split(".")[0]) for n in groups["other"]
                      if ".model.layers." in n}, set(range(10)) | set(range(25, 30)))


def recurrent_checkpoint_isolation(self):
    import importlib
    wrapped, batch = self.batch()
    routes = [(wrapped, contract, preflight, checkpoint, model)]
    for namespace in ("samsone_s2_l11_14x3_concat_gate", "samsone_s2_l11_22x2_concat_gate"):
        fixture = importlib.import_module("test_" + namespace)
        other = fixture.tiny_bundle(self.token_dir)[0]
        self.assertEqual(set(wrapped.state_dict()), set(other.state_dict()))
        for name, value in wrapped.state_dict().items():
            self.assertTrue(torch.equal(value, other.state_dict()[name]), (namespace, name))
        routes.append((other, *[importlib.import_module(namespace + "." + part)
                               for part in ("contract", "preflight", "checkpoint", "model")]))
    states = []
    for net, recipe, factory, checkpoints, model_module in routes:
        geometry = recipe.geometry(1000, 1, 1, 1)
        binding = {"geometry": geometry, "recipe": recipe.RECIPE}
        optimizer = factory.build_optimizer(net, geometry)
        optimizer.zero_grad(set_to_none=True)
        net(batch).backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = recipe.lr_at(1, geometry, group["lr_group"])
        saved = checkpoints.payload(net, optimizer, binding, 1,
            [checkpoints.rng_state(torch.device("cpu"))], model_module.frozen_digest(net))
        self.assertEqual(checkpoints.validate(saved, net, optimizer, binding), 1)
        states.append((saved, net, optimizer, binding, recipe, checkpoints))
    for source_index, source in enumerate(states):
        for target_index, target in enumerate(states):
            if source_index == target_index:
                continue
            _, net, optimizer, binding, recipe, checkpoints = target
            with self.subTest(source=source_index, target=target_index):
                with self.assertRaises(ValueError):
                    checkpoints.validate(source[0], net, optimizer, binding)
                forged = copy.deepcopy(source[0])
                forged.update(route=recipe.ROUTE, contract=binding, contract_sha256=recipe.digest(binding))
                with self.assertRaisesRegex(ValueError, "optimizer named inventory"):
                    checkpoints.validate(forged, net, optimizer, binding)


GroupedTrainingTests.test_fifteen_layer_high_lr_named_membership = fifteen_layer_membership
GroupedTrainingTests.test_full_checkpoint_isolation_from_other_recurrent_routes = recurrent_checkpoint_isolation
