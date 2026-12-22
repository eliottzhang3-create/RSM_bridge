"""Sealed S2 StrongAC-direct/AVQA index and native batching; no audit decoding."""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

from mizar_s3_data_prepare.io_utils import canonical, digest, iter_rows, publish, sha256_file, sync
from samsone_s2_data_prepare.schema import FORMAT
from samsone_s2_data_prepare.prepare import resolve_audio, verify_dataset as verify_s2
from .contract import PACKAGE, code_identity, load_sealed, seal_json
from .epoch_views import POLICY, permute_record, select_view
from .option_spans import option_ids,body_metadata,POLICY as OPTION_POLICY
from .native_preprocessing import (TextPreprocessorPipeline, ToLowerCase, RemoveExcessiveWhitespace,
                                   RemoveNonLatin, RemoveRepeatedSpecialChars)


def native_tokenizer(path):
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from samsone_stage1.runtime import tokenizer_contract
    from .initialization import validate_assets
    validate_assets(SimpleNamespace(text_model_dir=str(path)))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer_contract(tokenizer)
    if tokenizer.chat_template or tokenizer.encode("", add_special_tokens=True):
        raise ValueError("expected native base SmolLM2 tokenizer: no chat template or empty-text BOS")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
    if tokenizer.pad_token_id != 0 or tokenizer.eos_token_id != 0 or tokenizer.padding_side != "right":
        raise ValueError("native training requires right padding with existing EOS/PAD=0")
    return tokenizer


def verify_dataset(root):
    # Full sealed metadata/order/selection/map inventory; no login-node audio stat/decode scan.
    # File identities are checked by the original raw-byte staging implementation.
    return verify_s2(root, check_audio=False)


def context_limit(text_dir):
    config=json.loads((Path(text_dir)/'config.json').read_text(encoding='utf-8'))
    value=config.get('max_position_embeddings')
    if type(value) is not int or value<=52:raise ValueError('invalid native LM context')
    return value


def text_dataset(tokenizer):
    from .native_text import QATextDataset
    result = QATextDataset([], [], tokenizer, str(PACKAGE / "native_template.json"),
        TextPreprocessorPipeline([ToLowerCase(), RemoveExcessiveWhitespace(), RemoveNonLatin(),
                                  RemoveRepeatedSpecialChars()]), " answer: ",
        str(PACKAGE.parent / "samsone_stage1/prune_map.json"))
    result.max_sequence_tokens=context_limit(tokenizer.name_or_path)
    return result


def encode_record(row, dataset):
    dataset.prompts, dataset.responses = [row["input"]], [row["answer"]]
    encoded = dataset[0]
    pre, post, response = encoded.pre_audio_tokens, encoded.post_audio_tokens, encoded.response_mask
    if pre or not post or not any(response) or len(post) != len(response):
        raise ValueError(f"invalid native text layout: {row['sample_key']}")
    start = response.index(1)
    if (post[-1] != 0 or post.count(0) != 1 or response != [0] * start + [1] * (len(post) - start)
            or len(pre) + 52 + len(post) > dataset.max_sequence_tokens):
        raise ValueError(f"native sequence/EOS/length failed, no truncation permitted: {row['sample_key']}")
    result = {"sample_key": row["sample_key"], "source_dataset": row["source_dataset"],
            "metadata_sha256": digest(row), "pre": pre, "post": post, "response": response}
    try:
        result['option_ids']=option_ids(row,dataset,result)
        result['body_token_ids'],result['body_end_positions']=body_metadata(row,dataset,result)
    except ValueError as error:
        raise ValueError(f"body-last index failed: sample_key={row['sample_key']}: {error}") from error
    return result


def verify_index(root, binding=None):
    root = Path(root)
    seal = load_sealed(root / "index.json")
    if (seal.get("status") != "PASS" or seal.get("binding", {}).get("training_data_format") != FORMAT
            or (binding is not None and seal["binding"] != binding)):
        raise ValueError("index belongs to different data/tokenizer/code")
    if set(seal["files"]) != {"records.jsonl", "offsets.u64", "permutation_plan.jsonl"}:
        raise ValueError("wrong index inventory")
    if seal["binding"].get("text_view_policy") != POLICY or seal.get("text_view_policy") != POLICY:
        raise ValueError("wrong epoch text policy")
    if seal['binding'].get('option_policy')!=OPTION_POLICY:raise ValueError('wrong option span policy')
    audit=seal.get('body_last_audit',{})
    for epoch in range(2):
        queries=audit.get('query_tokens_by_epoch',[])
        empty=audit.get('empty_bodies_by_epoch',[])
        if len(queries)!=2 or len(empty)!=2 or any(type(v) is not int or v<0 for v in queries+empty):
            raise ValueError('missing/invalid body-last query audit')
        if queries[epoch]+empty[epoch]!=4*seal['rows']:raise ValueError('body-last option coverage differs')
    for name, entry in seal["files"].items():
        path = root / name
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"index artifact changed: {path}")
    if (root / "offsets.u64").stat().st_size != (seal["rows"] + 1) * 8:
        raise ValueError("wrong index offset count")
    return seal


def build_index(data_dir, text_dir, cache_root):
    from samsone_stage1.common import file_sha
    data_dir = Path(data_dir).resolve()
    data = verify_dataset(data_dir)  # verifies sealed metadata; audio identity checked during node staging.
    tokenizer = native_tokenizer(text_dir)
    text_files = {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))}
    binding = {"training_data_format": FORMAT, "dataset_seal": data["seal_sha256"], "dataset_dir": str(data_dir),
               "tokenizer_files": text_files, "context_limit":context_limit(text_dir), "code": code_identity(), "text_view_policy": POLICY,
               "option_policy":OPTION_POLICY}
    cache = Path(cache_root).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / digest(binding)
    if target.exists():
        verify_index(target, binding)
        return target
    lock = target.with_suffix(".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    stage = None
    try:
        os.close(fd)
        stage = Path(tempfile.mkdtemp(prefix=target.name + ".building-", dir=cache))
        stamps = {x["resolved_path"]: x["stat"] for x in iter_rows(data_dir / "audio_audit.jsonl")}
        paths = json.loads((data_dir / "audio_path_map.json").read_text(encoding="utf-8"))
        text = text_dataset(tokenizer)
        count, maximum, sources, probes = 0, 0, {}, {}
        longest_row=0; longest_epoch=0
        view_max=[0,0]; view_longest=[0,0]
        permutation_counts={}; original_gold=[0]*4; new_gold=[0]*4; changed=0
        query_totals=[0,0];empty_bodies=[0,0];no_query_rows=[0,0];query_hist=[{},{}]
        with (stage / "records.jsonl").open("wb") as records, (stage / "offsets.u64").open("wb") as offsets, (stage / "permutation_plan.jsonl").open("wb") as plans:
            for row in iter_rows(data_dir / "train.json"):
                item = encode_record(row, text)
                derived, plan = permute_record(row, data["seal_sha256"])
                item["epoch2"] = encode_record(derived, text)
                plan["row_index"]=count
                plans.write((canonical(plan)+"\n").encode("utf-8"))
                order="".join(map(str,plan["new_to_old"]))
                permutation_counts[order]=permutation_counts.get(order,0)+1
                original_gold[plan["original_gold"]]+=1;new_gold[plan["new_gold"]]+=1
                changed+=plan["new_to_old"]!=[0,1,2,3]
                path = str(resolve_audio(row, paths))
                item.update(row_index=count, path=path, stat=stamps[path],
                            source_stage="s2", view="audiomcq_mcq" if row["source"] == "audiomcq" else "avqa_direct")
                offsets.write(struct.pack("<Q", records.tell()))
                records.write((canonical(item) + "\n").encode("utf-8"))
                sources[row["source_dataset"]] = sources.get(row["source_dataset"], 0) + 1
                probes.setdefault(row["source_dataset"] + ":s2:" + item["view"], count)
                for epoch,view in enumerate((item,item["epoch2"])):
                    query_count=sum(p>=0 for p in view['body_end_positions'])
                    query_totals[epoch]+=query_count;empty_bodies[epoch]+=4-query_count
                    no_query_rows[epoch]+=query_count==0
                    key=str(query_count);query_hist[epoch][key]=query_hist[epoch].get(key,0)+1
                    length=52+len(view["post"])
                    if length>view_max[epoch]:view_max[epoch]=length;view_longest[epoch]=count
                    if length>maximum:maximum,longest_row,longest_epoch=length,count,epoch
                count += 1
                if count % 10000 == 0:
                    print(f"[samsone-ft] indexed {count:,}/{data['rows']:,}; no audio decoding", flush=True)
            offsets.write(struct.pack("<Q", records.tell()))
            sync(records)
            sync(offsets)
            sync(plans)
        if count != data["rows"]:
            raise ValueError("index did not cover the sealed S2 rows")
        if verify_dataset(data_dir)["seal_sha256"] != data["seal_sha256"] or code_identity() != binding["code"]:
            raise ValueError("dataset/code changed while indexing")
        if {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))} != text_files:
            raise ValueError("tokenizer assets changed while indexing")
        seal_json(stage / "index.json", {"status": "PASS", "binding": binding, "rows": count,
            "max_sequence_tokens": maximum, "longest_row":longest_row, "longest_epoch":longest_epoch,
            "text_view_policy":POLICY,"epoch_max_sequence_tokens":view_max,"epoch_longest_rows":view_longest,
            "body_last_audit":dict(query_tokens_by_epoch=query_totals,empty_bodies_by_epoch=empty_bodies,
                no_query_rows_by_epoch=no_query_rows,query_count_histogram_by_epoch=query_hist),
            "permutation_audit":dict(changed_rows=changed,identity_rows=count-changed,permutation_counts=permutation_counts,
                original_gold_counts=original_gold,epoch2_gold_counts=new_gold), "source_counts": sources, "probe_rows": probes,
            "staging":{"unique_audio_files":len(stamps),"known_audio_bytes":sum(s['bytes'] for s in stamps.values()),
                       "unknown_size_files":0,"total_audio_bytes":sum(s['bytes'] for s in stamps.values())},
            "decode_status": "NOT_CHECKED", "files": {name: {"bytes": (stage / name).stat().st_size,
            "sha256": sha256_file(stage / name)} for name in ("records.jsonl", "offsets.u64", "permutation_plan.jsonl")}})
        verify_index(stage, binding)
        publish(stage, target)
        return target
    finally:
        lock.unlink()


class Records:
    def __init__(self, root):
        self.root = Path(root)
        self.seal = load_sealed(self.root / "index.json")
        self.offsets = (self.root / "offsets.u64").read_bytes()
        self.handle = (self.root / "records.jsonl").open("rb")
        self.mapping = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return self.seal["rows"]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = struct.unpack_from("<QQ", self.offsets, index * 8)
        return json.loads(self.mapping[start:end])

    def close(self):
        self.mapping.close()
        self.handle.close()


class AudioDataset:
    def __init__(self, records, instance, stage_root=None):
        self.records, self.instance = records, instance
        self.stage_root, self.local = Path(stage_root) if stage_root else None, False
        self.epoch=0

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch not in (0,1):raise ValueError("invalid training epoch")
        self.epoch=epoch

    def __getitem__(self, index):
        import torch
        from samsone_stage1.audio import load_audio
        from .staging import local_name
        item = select_view(self.records[index],self.epoch)
        path = self.stage_root / local_name(item["path"]) if self.local else Path(item["path"])
        try:
            wave = load_audio(path, sample_rate=16000)
            wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
            wave, mask = self.instance.crop_or_pad(wave, mask)
            features = self.instance.feature_extractor(wave, mask)
            features['valid_samples']=mask.sum(-1).long()
            return item, features
        except Exception as error:
            raise RuntimeError(f"audio load failed: sample_key={item['sample_key']} row={index} path={path}: {error}") from error


def collate(items, tokenizer):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    rows, features = zip(*items)
    return {"audio_features_batch": {k: torch.cat([x[k] for x in features]) for k in features[0] if k!='valid_samples'},
            "audio_valid_samples":torch.cat([x['valid_samples'] for x in features]),
            "post_option_mask_batch":pad_sequence([torch.tensor([i in x['body_end_positions'] for i in range(len(x['post']))],dtype=torch.bool) for x in rows],batch_first=True,padding_value=False),
            "metadata_batch": {AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.arange(len(rows))},
            "pre_audio_tokens_batch": tokenizer.pad([{"input_ids": x["pre"]} for x in rows], padding=True, return_tensors="pt"),
            "post_audio_tokens_batch": tokenizer.pad([{"input_ids": x["post"]} for x in rows], padding=True, return_tensors="pt"),
            "response_mask_batch": pad_sequence([torch.tensor(x["response"]) for x in rows], batch_first=True, padding_value=0)}
