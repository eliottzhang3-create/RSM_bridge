"""Independent LoopRes equations, actual Llama sub-layers, gradients and identity."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm, create_causal_mask

from samsone_s2_l11_22x3_loopres import contract, model, preflight, checkpoint
from samsone_s2_l11_22x3_loopres.read import LoopResRead
from samsone_s2_l11_22x3_loopres.recurrent import install, QUERY_NAMES, is_adapter_name, adapter_parameter_count
from test_samsone_s2_l11_22x3_loopres import tiny_bundle, tokenizer_files


def decoder(implementation="sdpa", width=16):
    cfg = LlamaConfig(hidden_size=width, intermediate_size=2*width, num_hidden_layers=30,
        vocab_size=31, num_attention_heads=2 if width == 16 else 9,
        num_key_value_heads=1 if width == 16 else 3, tie_word_embeddings=True,
        use_cache=False, attention_dropout=0.)
    cfg._attn_implementation = implementation
    lm = LlamaForCausalLM(cfg).float().eval()
    native = copy.deepcopy(lm)
    install(lm)
    return lm, native


def nonzero_queries(lm):
    with torch.no_grad():
        for name, p in lm.model.named_parameters():
            if is_adapter_name(name) and "query" in name:
                p.normal_(std=.13)
            elif is_adapter_name(name) and "norm.weight" in name:
                p.uniform_(.8, 1.2)


def oracle(lm, native, x, validity):
    """Store all blocks, select history by explicit round index; no production read/control flow."""
    position = torch.arange(x.shape[1])
    attention = dict(attention_mask=create_causal_mask(config=native.config, input_embeds=x,
        attention_mask=validity, cache_position=position, past_key_values=None, position_ids=position[None]),
        position_ids=position[None], past_key_value=None, cache_position=position,
        position_embeddings=native.model.rotary_emb(x, position[None]))
    def stock(indices, value):
        for i in indices:
            value = native.model.layers[i](value, **attention)
        return value
    def mix(values, keys, q, cq, norm):
        # Explicit RMSNorm on each source, separate structural/content terms.
        content = [v * torch.rsqrt(v.square().mean(-1, keepdim=True)+norm.variance_epsilon)
                   * norm.weight for v in values]
        logits = torch.stack([k @ q + (v*cq).sum(-1) for k, v in zip(keys, content)])
        weights = logits.softmax(0)
        return (weights[..., None] * torch.stack(values)).sum(0)
    p = stock(range(10), x)
    r, history = lm.model.loopres, []
    for t in range(3):
        values, keys = [p], [r.prelude_key]
        if t:
            values += history[t-1]
            keys += list(r.block_keys[t-1])
        blocks = []
        for b in range(2):
            partial = None
            for physical in range(10+b*6, 16+b*6):
                layer, trained = native.model.layers[physical], lm.model.layers[physical]
                vv = values + blocks + ([] if partial is None else [partial])
                kk = keys + list(r.block_keys[t][:b]) + ([] if partial is None else [r.update_keys[t][b]])
                z = mix(vv, kk, trained.loopres_attn_query[t], trained.loopres_attn_content_query[t], trained.loopres_attn_norm)
                a = layer.self_attn(hidden_states=layer.input_layernorm(z), **attention)[0]
                partial = a if partial is None else partial+a
                z = mix(values+blocks+[partial], keys+list(r.block_keys[t][:b])+[r.update_keys[t][b]],
                    trained.loopres_mlp_query[t], trained.loopres_mlp_content_query[t], trained.loopres_mlp_norm)
                partial = partial + layer.mlp(layer.post_attention_layernorm(z))
            blocks.append(partial)
        history.append(blocks)
    out = mix([p]+history[1]+history[2], [r.prelude_key]+list(r.block_keys[1])+list(r.block_keys[2]),
        r.output_query, r.output_content_query, r.output_norm)
    return native.lm_head(native.model.norm(stock(range(22, 30), out)))


class LoopResTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_parent_and_official_reference_sources_unchanged(self):
        root = Path(__file__).resolve().parents[1]
        guard = json.loads((contract.PACKAGE/"parent_sources.json").read_text())
        for name, expected in guard["files"].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)
        reference = json.loads((contract.PACKAGE/"upstream_sources.json").read_text())
        for name, expected in reference["files"].items():
            self.assertEqual(hashlib.sha256((contract.PACKAGE/"reference"/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)

    def test_read_values_and_every_gradient_against_fp64_and_official_cpu(self):
        source = ast.parse((contract.PACKAGE/"reference/kernels.py").read_text())
        function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "static_read")
        namespace = {"torch": torch, "nn": torch.nn}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "official-static-read", "exec"), namespace)
        for count in (1, 2, 5):
            norm = LlamaRMSNorm(16, eps=1e-5)
            norm.weight.data.uniform_(.7, 1.3)
            values = [torch.randn(2, 7, 16, requires_grad=True) for _ in range(count)]
            keys = [torch.randn(16, requires_grad=True) for _ in range(count)]
            q, cq = [torch.randn(16, requires_grad=True) for _ in range(2)]
            pairs = [(v, k, str(i)) for i, (v, k) in enumerate(zip(values, keys))]
            out = LoopResRead()(pairs, q, cq, norm)
            official = namespace["static_read"]([(v, k) for v, k, _ in pairs], q, cq, norm)
            torch.testing.assert_close(out, official, rtol=0, atol=0)
            grad = torch.randn_like(out)
            leaves = [*values, *keys, q, cq, norm.weight]
            actual = torch.autograd.grad(out, leaves, grad)
            doubles = [p.detach().double().requires_grad_() for p in leaves]
            vv, kk = doubles[:count], doubles[count:2*count]
            dq, dcq, dw = doubles[-3:]
            logits = torch.stack([k@dq + ((v*torch.rsqrt(v.square().mean(-1, keepdim=True)+1e-5)*dw)*dcq).sum(-1)
                                  for v, k in zip(vv, kk)])
            expected = (logits.softmax(0)[..., None]*torch.stack(vv)).sum(0)
            gradients = torch.autograd.grad(expected, doubles, grad.double())
            torch.testing.assert_close(out.double(), expected, rtol=3e-5, atol=3e-5)
            for a, e in zip(actual, gradients):
                torch.testing.assert_close(a.double(), e, rtol=2e-4, atol=5e-5)

    def test_zero_query_uniform_weights_raw_values_and_no_token_mixing(self):
        values = [torch.randn(2, 7, 16) * scale for scale in (1., 5., .2)]
        pairs = [(v, torch.randn(16), str(i)) for i, v in enumerate(values)]
        zero = torch.zeros(16)
        actual = LoopResRead()(pairs, zero, zero, LlamaRMSNorm(16))
        torch.testing.assert_close(actual, sum(values)/3)
        changed = [(v.clone(), k, name) for v, k, name in pairs]
        changed[0][0][:, 5:] += 100
        other = LoopResRead()(changed, torch.randn(16), torch.randn(16), LlamaRMSNorm(16))
        original = LoopResRead()(pairs, zero, zero, LlamaRMSNorm(16))
        # Uniform read is local to each token regardless of changes elsewhere.
        uniform = LoopResRead()(changed, zero, zero, LlamaRMSNorm(16))
        torch.testing.assert_close(uniform[:, :5], original[:, :5], rtol=0, atol=0)
        self.assertEqual(other.shape, actual.shape)

    def test_install_preserves_parameters_rng_ties_and_has_no_concat_gate(self):
        lm, native = decoder()
        for name, value in native.state_dict().items():
            self.assertTrue(torch.equal(value, lm.state_dict()[name]), name)
        self.assertIs(lm.get_input_embeddings().weight, lm.get_output_embeddings().weight)
        self.assertEqual([x.self_attn.layer_idx for x in lm.model.layers], list(range(30)))
        self.assertFalse(any("shared_gate" in n for n in lm.state_dict()))
        self.assertEqual(sum(p.numel() for n, p in lm.model.named_parameters() if is_adapter_name(n)), 184*16)
        self.assertTrue(all(torch.count_nonzero(q) == 0 for layer in lm.model.layers[10:22]
                            for name in QUERY_NAMES for q in getattr(layer, name)))
        keys = torch.cat([lm.model.loopres.prelude_key, *[k for step in lm.model.loopres.block_keys for k in step],
                          *[k for step in lm.model.loopres.update_keys for k in step]])
        self.assertGreater(float(keys.detach().std()), .7)
        self.assertLess(float(keys.detach().std()), 1.3)
        with self.assertRaises(ValueError): install(lm)
        cfg = copy.deepcopy(native.config)
        fresh = LlamaForCausalLM(cfg)
        old_params, old_modules = dict(fresh.model.named_parameters()), list(fresh.model.layers)
        rng = torch.get_rng_state().clone()
        install(fresh)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, p in old_params.items(): self.assertIs(p, dict(fresh.model.named_parameters())[name])
        for i, layer in enumerate(old_modules): self.assertIs(layer, fresh.model.layers[i])

    def test_all_sources_73_reads_six_blocks_54_layers_and_single_norm(self):
        lm, _ = decoder()
        calls = []
        handles = [layer.register_forward_pre_hook(lambda _m, _a, i=i: calls.append(i)) for i, layer in enumerate(lm.model.layers)]
        norms = []
        handles.append(lm.model.norm.register_forward_hook(lambda *a: norms.append(1)))
        try:
            lm(torch.tensor([[1, 2, 3]]))
        finally:
            for h in handles: h.remove()
        self.assertEqual(calls, list(contract.SCHEDULE))
        self.assertEqual(norms, [1])
        self.assertEqual(lm.model.last_block_trace, ((1,1,16),(1,2,22),(2,1,28),(2,2,34),(3,1,40),(3,2,46)))
        starts = {(1,10):("P",), (1,16):("P","B1.1"),
            (2,10):("P","B1.1","B1.2"), (2,16):("P","B1.1","B1.2","B2.1"),
            (3,10):("P","B2.1","B2.2"), (3,16):("P","B2.1","B2.2","B3.1")}
        for t, physical, sub, sources in lm.model.last_read_trace[:-1]:
            first = 10 if physical < 16 else 16
            base = starts[t, first]
            expected = base if sub == "attention" and physical == first else (*base, f"U{t}.{1 if physical<16 else 2}")
            self.assertEqual(sources, expected)
        self.assertEqual(lm.model.last_read_trace[-1][-1], ("P","B2.1","B2.2","B3.1","B3.2"))
        self.assertEqual(len(lm.model.last_read_trace), 73)

    def test_eager_sdpa_nonzero_connections_match_independent_full_recurrence(self):
        for backend in ("eager", "sdpa"):
            lm, native = decoder(backend)
            nonzero_queries(lm)
            for length in (3, 9, 59):
                x = torch.randn(2, length, 16)
                mask = torch.ones(2, length, dtype=torch.long)
                mask[1, -2:] = 0
                with torch.no_grad():
                    actual = lm(inputs_embeds=x, attention_mask=mask).logits
                    expected = oracle(lm, native, x, mask)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

    def test_padding_future_causality_no_cross_forward_state_and_cache_rejection(self):
        lm, _ = decoder()
        nonzero_queries(lm)
        x = torch.randn(1, 9, 16)
        validity = torch.tensor([[1]*6+[0]*3])
        with torch.no_grad():
            a = lm(inputs_embeds=x, attention_mask=validity).logits
            changed = x.clone(); changed[:, 6:] += 17
            b = lm(inputs_embeds=changed, attention_mask=validity).logits
            torch.testing.assert_close(a[:, :6], b[:, :6], rtol=0, atol=0)
            lm(torch.tensor([[2,3,4]]))
            torch.testing.assert_close(a, lm(inputs_embeds=x, attention_mask=validity).logits, rtol=0, atol=0)
        with self.assertRaises(ValueError): lm(inputs_embeds=x, use_cache=True)
        with self.assertRaises(ValueError): lm.model(inputs_embeds=x.bfloat16())
        lm.model.gradient_checkpointing = True
        with self.assertRaises(ValueError): lm(inputs_embeds=x)
        lm.model.gradient_checkpointing = False
        with torch.no_grad(): lm(inputs_embeds=x)

    def test_full_bptt_every_core_call_and_read_receives_task_gradient(self):
        lm, _ = decoder()
        nonzero_queries(lm)
        retained = []
        def capture(_m, _a, out):
            out.retain_grad(); retained.append(out)
        handles = [layer.register_forward_hook(capture) for layer in lm.model.layers[10:22]]
        handles.append(lm.model.loopres.reader.register_forward_hook(capture))
        x = torch.randn(1, 7, 16, requires_grad=True)
        try:
            loss = lm(inputs_embeds=x).logits.square().mean()
            loss.backward()
        finally:
            for h in handles: h.remove()
        self.assertEqual(len(retained), 36+73)
        self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.norm()>0 for t in retained))
        self.assertGreater(float(x.grad.norm()), 0)
        for name, p in lm.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_expected_zero_initial_key_norm_gradients_and_query_learning(self):
        lm, _ = decoder()
        lm(torch.tensor([[1,2,3,4]])).logits.square().mean().backward()
        r = lm.model.loopres
        for key in [r.prelude_key, *[k for step in r.block_keys for k in step], *[k for step in r.update_keys for k in step]]:
            self.assertIsNotNone(key.grad)
            self.assertEqual(torch.count_nonzero(key.grad), 0)
        self.assertEqual(torch.count_nonzero(r.output_norm.weight.grad), 0)
        self.assertGreater(float(r.output_query.grad.norm()), 0)
        self.assertGreater(float(r.output_content_query.grad.norm()), 0)
        # First block/first loop/first attention has only P: its softmax is 1,
        # so these two particular query vectors have zero task gradient.
        for name in ("loopres_attn_query", "loopres_attn_content_query"):
            self.assertEqual(torch.count_nonzero(getattr(lm.model.layers[10], name)[0].grad), 0)
        opt = torch.optim.AdamW(lm.parameters(), lr=3e-5, betas=(.9,.999), weight_decay=.01)
        opt.step(); opt.zero_grad()
        lm(torch.tensor([[1,2,3,4]])).logits.square().mean().backward()
        self.assertGreater(float(r.output_norm.weight.grad.norm()), 0)
        self.assertTrue(any(k.grad.norm()>0 for step in r.block_keys for k in step))

    def test_width576_gqa_and_exact_adapter_parameter_count(self):
        lm, _ = decoder(width=576)
        self.assertEqual(adapter_parameter_count(576), 105984)
        self.assertEqual(sum(p.numel() for n,p in lm.model.named_parameters() if is_adapter_name(n)), 105984)
        with torch.no_grad():
            self.assertEqual(lm(torch.tensor([[1,2,3]])).logits.shape, (1,3,31))

    def test_single_lr_all_production_positions_and_mother_recipe_only_allowed_changes(self):
        from samsone_s2_l11_22x3_concat_gate import contract as mother
        g = contract.geometry(789456)
        self.assertEqual(g, mother.geometry(789456))
        self.assertEqual(g["warmup_steps"], 617)
        for completed in range(g["total_steps"]+1):
            value = contract.lr_at(completed, g)
            self.assertEqual(contract.lrs_at(completed, g), {"all": value})
            self.assertTrue(3e-6 <= value <= 3e-5)
        self.assertEqual(contract.lr_at(0,g), 3e-6)
        self.assertEqual(contract.lr_at(616,g), 3e-5)
        self.assertEqual(contract.lr_at(12335,g), 3e-6)
        before, after = copy.deepcopy(mother.RECIPE), copy.deepcopy(contract.RECIPE)
        for recipe in (before, after):
            for key in ("route", "recurrence", "lr_groups"): recipe.pop(key)
            for key in ("max_lr", "min_lr"): recipe["adamw"].pop(key)
        self.assertEqual(before, after)

    def test_valid_full_checkpoints_cross_route_rejected_and_all_vectors_decay(self):
        from samsone_s2_l11_22x3_concat_gate import checkpoint as old_ckpt, contract as old_contract
        from samsone_s2_l11_22x3_concat_gate import preflight as old_preflight, model as old_model
        from test_samsone_s2_l11_22x3_concat_gate import tiny_bundle as old_bundle
        from samsone_ac_avqa_training_fixture import training_fixture
        from samsone_s2_l11_22x3_loopres import data
        with tempfile.TemporaryDirectory(prefix="loopres-checkpoint-") as folder:
            folder = Path(folder)
            tokens = folder/"tokens"
            tokenizer_files(tokens)
            f = training_fixture(folder, 2)
            index = data.build_index(f.output, tokens, folder/"index")
            nets = [tiny_bundle(tokens), old_bundle(tokens)]
            saved, optimizers, bindings = [], [], []
            g = contract.geometry(9, 1, 1, 1)
            records = data.Records(index)
            try:
                for i, (ck, ct, pf, md) in enumerate(((checkpoint, contract, preflight, model),
                                                   (old_ckpt, old_contract, old_preflight, old_model))):
                    net, instance, _ = nets[i]
                    dataset = data.AudioDataset(records, instance)
                    batch = data.collate([dataset[0],dataset[1]], instance.model.text_model.tokenizer)
                    opt = pf.build_optimizer(net, g)
                    binding = {"geometry": g, "recipe": ct.RECIPE, "dataset_seal": "same-merged-data"}
                    net(batch).backward(); opt.step()
                    for group in opt.param_groups: group["lr"] = ct.lr_at(1, g, group["lr_group"])
                    p = ck.payload(net, opt, binding, 1, [ck.rng_state(torch.device("cpu"))], md.frozen_digest(net))
                    file = folder/f"route{i}.ckpt"
                    ck.save(file, p)
                    p = torch.load(file, weights_only=True)
                    self.assertEqual(ck.validate(p, net, opt, binding), 1)
                    saved.append(p); optimizers.append(opt); bindings.append(binding)
            finally:
                records.close()
            for i, ck in enumerate((checkpoint, old_ckpt)):
                for forged in (False, True):
                    bad = copy.deepcopy(saved[1-i])
                    if forged:
                        for key in ("route", "schema_version", "contract", "contract_sha256", "scheduler"):
                            bad[key] = saved[i][key]
                    with self.assertRaises(ValueError): ck.validate(bad, nets[i][0], optimizers[i], bindings[i])
            net, opt = nets[0][0], optimizers[0]
            ids = [id(p) for group in opt.param_groups for p in group["params"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {id(p) for p in net.parameters() if p.requires_grad})
            self.assertEqual(len(opt.param_groups), 1)
            self.assertEqual(opt.param_groups[0]["weight_decay"], .01)
            self.assertEqual(opt.param_groups[0]["betas"], (.9,.999))
            for n, p in net.named_parameters():
                if is_adapter_name(n):
                    self.assertIn(id(p), ids, n)
                    self.assertEqual(p.ndim, 1, n)
            # A valid new full checkpoint must fail even when only an adapter is damaged.
            key = next(n for n in saved[0]["state_dict"] if "loopres_attn_query" in n)
            for corruption in ("missing", "shape", "dtype", "nan"):
                bad = copy.deepcopy(saved[0])
                if corruption == "missing": del bad["state_dict"][key]
                elif corruption == "shape": bad["state_dict"][key] = torch.zeros(1)
                elif corruption == "dtype": bad["state_dict"][key] = bad["state_dict"][key].bfloat16()
                else: bad["state_dict"][key][0] = float("nan")
                with self.assertRaises(ValueError): checkpoint.validate(bad, net, opt, bindings[0])


if __name__ == "__main__":
    unittest.main()
