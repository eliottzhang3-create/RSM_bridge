"""Explicit tiny native30/real tokenizer and sealed S2 fixtures for both SFT arms."""
import importlib
from pathlib import Path
from types import SimpleNamespace
import torch
from test_samsone_s2_full_finetune import tiny_bundle as dense_bundle
from test_samsone_s2_data_prepare import Fixture, s2_row


def modules(arm):
    prefix = "samsone_spri_"+arm+"_sft"
    names = ("contract","data","model","moe","optimization","checkpoint","source_restore",
             "initialization","preflight","staging","train","smoke")
    return SimpleNamespace(**{name:importlib.import_module(prefix+"."+name) for name in names})


def tiny_bundle(text, arm="loop", learned=False):
    m = modules(arm)
    _,instance,audit = dense_bundle(text)
    m.moe.replace_ffns(instance.model)
    if arm == "loop":
        decoder = importlib.import_module("samsone_spri_loop_sft.recurrent").install(instance.model)
        if learned:
            with torch.no_grad():
                decoder.loop_step_emb.fill_(.031)
                for adapter in decoder.loop_adapters:
                    adapter.attn_norm.weight.fill_(1.02); adapter.moe_norm.weight.fill_(.97)
                    adapter.attn_gate.weight.fill_(.001); adapter.attn_gate.bias.fill_(-1.7)
                    adapter.moe_gate.weight.fill_(-.002); adapter.moe_gate.bias.fill_(-1.3)
    wrapped = m.model.TrainingModel(instance.model)
    return wrapped,instance,audit


def s2_fixture(folder, rows=9):
    f = Fixture(folder)
    f.rows = [s2_row("row"+str(i), "AudioCaps", "42") if i%2 == 0 else s2_row("row"+str(i))
              for i in range(rows)]
    f.save(); f.run()
    return f


def source_payload(wrapped, arm, released_sha):
    m = modules(arm)
    source = importlib.import_module(m.contract.SOURCE_PACKAGE+".contract")
    geometry = source.geometry(source.EXPECTED_ROWS)
    c = {"recipe":source.RECIPE, "geometry":geometry, "code":"historical provenance fixture",
         "context_limit":wrapped.context_limit, "released_initialization":{"sha256":released_sha}}
    groups = {role:[] for role in source.PEAKS}
    for name,p in wrapped.named_parameters():
        if p.requires_grad:
            groups[m.model.parameter_role(name,p)].append({"name":name,"shape":list(p.shape),"dtype":str(p.dtype)})
    return {"schema_version":m.contract.SOURCE_SCHEMA, "stage":m.contract.SOURCE_STAGE,
            "route":source.ROUTE, "contract":c, "contract_sha256":source.digest(c), "total_step":23086,
            "cursor":[2,0], "epochs":2, "precision":"float32", "autocast":False, "grad_scaler":None,
            "scheduler":{"completed_updates":23086,"next_lrs":source.lrs_at(23086,geometry)},
            "state_dict":{n:v.clone() for n,v in wrapped.state_dict().items()},
            "frozen_sha256":m.model.frozen_digest(wrapped), "optimizer_inventory":list(groups.values()),
            "optimizer":{"explicit_fixture":"must never be restored"}}
