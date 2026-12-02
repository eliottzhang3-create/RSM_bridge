"""356M/S2-specific contracts, production dimensions and independent gradients."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle, tokenizer_files
from samsone356m_s2_l14_25x3_concat_gate import contract, data, initialization, model, preflight
from samsone356m_s2_training_fixture import training_fixture
from samsone_stage1.runtime import load_checkpoint


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="samsone356m-s2-adapt-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tokens = self.root / "tokenizer"
        tokenizer_files(self.tokens)

    def test_initialization_is_exact_successful356_constructor_and_original_sources_preserved(self):
        parents = json.loads((contract.PACKAGE / "parent_sources.json").read_text())
        root = contract.ROOT.parents[1]
        for name, expected in parents["sources_lf_sha256"].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), expected, name)
        self.assertEqual((contract.PACKAGE/"initialization.py").read_bytes(),
                         (contract.ROOT/"samsone356m_eval/model.py").read_bytes())

    def test_true_full32x960_parameter_inventory_and_32_gradient_roles(self):
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        with torch.device("meta"):
            native, _, _ = tiny_bundle(self.tokens, width=960, wrap=False)
            native.requires_grad_(False)
            native.projector.requires_grad_(True)
            native.text_model.requires_grad_(True)
            native.text_model.embedding_layer.weight.requires_grad_(False)
            native.text_model.model.config.use_cache = False
            native.text_model.model.set_decoder(RecurrentDecoder(native.text_model.model.model))
            wrapped = model.TrainingModel.__new__(model.TrainingModel)
            torch.nn.Module.__init__(wrapped)
            wrapped.audio_lm = native
            wrapped.train()
        counts = wrapped.audit()
        self.assertEqual(counts["projector"], 1292160)
        self.assertEqual(counts["lm"], 314635200)
        self.assertEqual(counts["gate"], 1844160)
        self.assertEqual(sum(counts[k] for k in ("projector","lm","gate")), 317771520)
        self.assertEqual(len(wrapped.audio_lm.text_model.model.model.layers), 32)
        self.assertIs(wrapped.audio_lm.text_model.embedding_layer.weight,
                      wrapped.audio_lm.text_model.model.lm_head.weight)

    def test_eager_sdpa_native32_answer_masks_and_all_trainable_gradients(self):
        f = training_fixture(self.root/"data", 2)
        index = data.build_index(f.output, self.tokens, self.root/"cache")
        records = data.Records(index)
        self.addCleanup(records.close)
        reference = None
        for attention in ("eager", "sdpa"):
            wrapped, instance, _ = tiny_bundle(self.tokens, attention=attention)
            wrapped.eval()
            dataset = data.AudioDataset(records, instance)
            batch = data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)
            self.assertEqual(model.source_probe(wrapped, batch)["layer_trace"], list(contract.SCHEDULE))
            loss = wrapped(batch)
            loss.backward()
            audit = model.gradient_audit(wrapped, detailed=True)
            self.assertEqual(set(audit["roles"]), {"projector", "final_norm", "gate_weight", "gate_bias", *{f"layer{i}" for i in range(32)}})
            if reference is not None:
                torch.testing.assert_close(loss.detach(), reference, atol=1e-5, rtol=1e-5)
            reference = loss.detach()

    def test_real960_15_5_gqa_projector_native_training_backward(self):
        native, instance, _ = tiny_bundle(self.tokens, width=960, layers=2, wrap=False)
        native.audio_encoder.requires_grad_(False).eval()
        native.sep_token.requires_grad_(False)
        native.text_model.embedding_layer.weight.requires_grad_(False)
        native.text_model.model.config.use_cache = False
        text = data.text_dataset(native.text_model.tokenizer)
        from test_samsone_s2_data_prepare import s2_row
        item = data.encode_record(s2_row("short"), text)
        batch = data.collate([(item, {"input_features": torch.ones(1,50,384)})], native.text_model.tokenizer)
        output, _ = native(**batch, max_tokens=500)
        output.loss.backward()
        self.assertEqual(native.text_model.model.model.layers[0].self_attn.k_proj.out_features, 320)
        self.assertEqual(native.projector.linear2.weight.shape, (960,960))
        self.assertGreater(float(native.projector.linear1.weight.grad.norm()), 0)
        for layer in native.text_model.model.model.layers:
            self.assertGreater(float(layer.self_attn.q_proj.weight.grad.norm()), 0)
        self.assertIsNone(native.text_model.embedding_layer.weight.grad)

    def test_s2_direct_original_maps_only_no_merge_weak_cot_or_audio_content_audit(self):
        f = training_fixture(self.root/"data", 2)
        before = {p.name:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        with patch("samsone_stage1.audio.load_audio", side_effect=AssertionError("no decode during index")):
            index = data.build_index(f.output,self.tokens,self.root/"cache")
        records = data.Records(index)
        self.addCleanup(records.close)
        self.assertEqual([records[i]["sample_key"] for i in range(2)], ["mcq","av"])
        self.assertTrue(all(x not in records[i]["path"] for i in range(2) for x in ("chunk1","chunk2")))
        self.assertEqual(before,{p.name:p.read_bytes() for p in f.output.iterdir() if p.is_file()})
        self.assertEqual(records.seal["binding"]["training_data_format"], "samsone_s2_original_recording_paths_filtered_v2")
        from samsone_ac_avqa_training_fixture import training_fixture as merged_fixture
        (self.root/"mixed").mkdir()
        merged = merged_fixture(self.root/"mixed",2)
        with self.assertRaises(ValueError):
            data.build_index(merged.output,self.tokens,self.root/"mixed-cache")

    def test_same_shape_wrong_config_and_same_vocab_wrong_bpe_rejected_for_training(self):
        path=self.tokens/"config.json"; original=path.read_text(encoding="utf-8")
        values=json.loads(original);values["rope_theta"]=10000
        path.write_text(json.dumps(values), encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"360M config"): data.native_tokenizer(self.tokens)
        path.write_text(original, encoding="utf-8")
        path=self.tokens/"tokenizer.json";values=json.loads(path.read_text(encoding="utf-8"))
        values["model"]["merges"][0],values["model"]["merges"][1]=values["model"]["merges"][1],values["model"]["merges"][0]
        path.write_text(json.dumps(values), encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"BPE"): data.native_tokenizer(self.tokens)

    def test_wrong30_layer_model_rejected_and_no_inference_constructor_training_state(self):
        with self.assertRaisesRegex(ValueError,"32-layer"):
            tiny_bundle(self.tokens,layers=30)
        self.assertEqual(contract.RECIPE["epochs"],3)
        self.assertEqual(contract.RECIPE["adamw"]["max_lr"],1e-5)
        self.assertEqual(contract.RECIPE["adamw"]["min_lr"],1e-6)

    def test_old_recipe_and_epochs_cannot_resume_356m_s2(self):
        from samsone356m_s2_l14_25x3_concat_gate import checkpoint
        wrapped, _, _=tiny_bundle(self.tokens)
        g=contract.geometry(2,1,1,1); optimizer=preflight.build_optimizer(wrapped,g)
        for p in wrapped.parameters():
            if p.requires_grad:p.grad=torch.ones_like(p)
        optimizer.step()
        for group in optimizer.param_groups:group["lr"]=contract.lr_at(1,g,group["lr_group"])
        value=checkpoint.payload(wrapped,optimizer,{"geometry":g},1,[checkpoint.rng_state(torch.device("cpu"))],model.frozen_digest(wrapped))
        checkpoint.validate(value,wrapped,optimizer,{"geometry":g})
        for changes in ({"epochs":2},{"route":"samsone134m_s2"},{"cursor":[3,0]}):
            with self.assertRaises(ValueError):checkpoint.validate({**value,**changes},wrapped,optimizer,{"geometry":g})
        path=self.root/"complete.ckpt";checkpoint.save(path,value)
        target,_,_=tiny_bundle(self.tokens)
        load_checkpoint(target.audio_lm,path)
        self.assertTrue(all(torch.equal(v,target.state_dict()[k]) for k,v in wrapped.state_dict().items()))
