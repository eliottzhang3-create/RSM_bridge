"""Consume sealed v4 directly; full native answer/CoT tokens and optional saved stat."""
from __future__ import annotations

from collections import Counter
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

from samsone_spri_stage1_data_prepare.io_utils import canonical, digest, iter_rows, publish, sha256_file, sync
from samsone_spri_stage1_manifest_merge.merge import FORMAT, FILES, POLICY, BOUNDARY
from .contract import PACKAGE, code_identity, load_sealed, seal_json
from .native_preprocessing import (TextPreprocessorPipeline, ToLowerCase, RemoveExcessiveWhitespace,
                                   RemoveNonLatin, RemoveRepeatedSpecialChars)


def native_tokenizer(path):
    from transformers import AutoTokenizer
    from samsone_stage1.runtime import tokenizer_contract
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer_contract(tokenizer)
    if tokenizer.chat_template or tokenizer.encode("", add_special_tokens=True):
        raise ValueError("expected native base SmolLM2 tokenizer: no chat template or empty-text BOS")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
    if tokenizer.pad_token_id != 0 or tokenizer.eos_token_id != 0 or tokenizer.padding_side != "right":
        raise ValueError("native training requires right padding with existing EOS/PAD=0")
    return tokenizer


def context_limit(text_dir):
    config = json.loads((Path(text_dir) / "config.json").read_text(encoding="utf-8"))
    limit = config.get("max_position_embeddings")
    if type(limit) is not int or limit <= 52:
        raise ValueError("native LM config must provide a valid max_position_embeddings")
    return limit


def metadata_stamps(root, seal):
    result = {}
    for name in seal["files"]:
        path = Path(root) / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing/nonregular v4 metadata artifact: " + name)
        info = path.stat()
        result[name] = (info.st_size, info.st_mtime_ns)
    return result


def verify_dataset(root):
    """Validate the published v4 itself; never replay v2/v3 or inspect an audio."""
    root = Path(root)
    seal = load_sealed(root / "manifest.json")
    if (seal.get("format") != FORMAT or seal.get("status") != "PASS" or seal.get("policy") != POLICY
            or set(seal.get("files", {})) != set(FILES)
            or any(seal.get(k) != v for k, v in BOUNDARY.items())):
        raise ValueError("expected successfully sealed full-answer Stage1 v4")
    before = metadata_stamps(root, seal)
    for name, saved in seal["files"].items():
        if before[name][0] != saved["bytes"] or sha256_file(root / name) != saved["sha256"]:
            raise ValueError("v4 metadata artifact changed: " + name)
    report = json.loads((root / "dataset_report.json").read_text(encoding="utf-8"))
    if (report.get("status") != "PASS" or report.get("binding") != seal["binding"] or report.get("policy") != POLICY
            or report.get("rows") != seal["rows"] or report.get("original_row_coverage_exact") is not True
            or report.get("duplicate_merge_rows") != 0 or (root / "issues.jsonl").stat().st_size):
        raise ValueError("v4 report contradicts its successful original-row coverage")
    if metadata_stamps(root, seal) != before or load_sealed(root / "manifest.json") != seal:
        raise ValueError("v4 metadata changed during admission")
    return seal


def text_dataset(tokenizer, max_tokens=None):
    from .native_text import QATextDataset
    dataset = QATextDataset([], [], tokenizer, str(PACKAGE / "native_template.json"),
        TextPreprocessorPipeline([ToLowerCase(), RemoveExcessiveWhitespace(), RemoveNonLatin(),
                                  RemoveRepeatedSpecialChars()]), " answer: ",
        str(PACKAGE.parent / "samsone_stage1/prune_map.json"))
    dataset.max_sequence_tokens = context_limit(tokenizer.name_or_path) if max_tokens is None else max_tokens
    return dataset


def encode_record(row, dataset):
    dataset.prompts, dataset.responses = [row["input"]], [row["answer"]]
    encoded = dataset[0]
    pre, post, response = encoded.pre_audio_tokens, encoded.post_audio_tokens, encoded.response_mask
    if pre or not post or not any(response) or len(post) != len(response):
        raise ValueError(f"invalid native text layout: {row['sample_key']}")
    start = response.index(1)
    if (post[-1] != 0 or post.count(0) != 1 or response != [0] * start + [1] * (len(post) - start)
            or len(pre) + 52 + len(post) > dataset.max_sequence_tokens):
        raise ValueError(f"native sequence/EOS/context failed, no truncation permitted: {row['sample_key']}; "
                         f"sequence={52+len(post)}, context={dataset.max_sequence_tokens}")
    return {"sample_key": row["sample_key"], "source_dataset": row["source_dataset"],
            "metadata_sha256": digest(row), "pre": pre, "post": post, "response": response}


def verify_text_audit(row, encoded):
    post, mask = encoded["post"], encoded["response"]
    start = mask.index(1)
    expected = row.get("text_audit")
    if expected is None:
        if row.get("text_audit_status") == "REUSED_UNCHANGED":
            raise ValueError("v4 claims an inherited text audit but provides none")
        return
    actual = {"prompt_tokens": start, "answer_tokens_including_eos": len(post)-start,
              "audio_sep_prefix_tokens": 52, "sequence_tokens": 52+len(post),
              "prompt_token_ids_sha256": digest(post[:start]), "answer_token_ids_sha256": digest(post[start:])}
    if actual != expected:
        raise ValueError("native token IDs/lengths differ from inherited unchanged text audit: "+row["sample_key"])


def verify_index(root, binding=None):
    root = Path(root)
    seal = load_sealed(root / "index.json")
    if (seal.get("status") != "PASS" or seal.get("binding", {}).get("training_data_format") != FORMAT
            or (binding is not None and seal["binding"] != binding)):
        raise ValueError("index belongs to different data/tokenizer/code")
    if set(seal["files"]) != {"records.jsonl", "offsets.u64"}:
        raise ValueError("wrong index inventory")
    for name, entry in seal["files"].items():
        path = root / name
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"index artifact changed: {path}")
    if (root / "offsets.u64").stat().st_size != (seal["rows"] + 1) * 8:
        raise ValueError("wrong index offset count")
    return seal


def build_index(data_dir, text_dir, cache_root):
    from samsone_spri_stage1_data_prepare.io_utils import sha256_file as file_sha
    data_dir = Path(data_dir).resolve()
    data = verify_dataset(data_dir)
    stamps_before = metadata_stamps(data_dir, data)
    limit = context_limit(text_dir)
    tokenizer = native_tokenizer(text_dir)
    text_files = {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))}
    binding = {"training_data_format": FORMAT, "dataset_seal": data["seal_sha256"], "dataset_dir": str(data_dir),
               "tokenizer_files": text_files, "context_limit": limit, "code": code_identity()}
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
        stamps = {}
        for x in iter_rows(data_dir / "audio_inventory.jsonl"):
            path, stamp = x["resolved_path"], x.get("saved_stat")
            if path in stamps or not Path(path).is_absolute():
                raise ValueError("duplicate/nonabsolute v4 audio inventory entry")
            if stamp is not None and (type(stamp.get("bytes")) is not int or stamp["bytes"] <= 0
                                      or type(stamp.get("mtime_ns")) is not int):
                raise ValueError("invalid inherited file stat in v4")
            stamps[path] = stamp
        text = text_dataset(tokenizer, limit)
        count, maximum, sources, probes = 0, 0, {}, {}
        views, used, last_origin = Counter(), set(), -1
        longest_row = 0
        with (stage / "records.jsonl").open("wb") as records, (stage / "offsets.u64").open("wb") as offsets:
            for row in iter_rows(data_dir / "train.jsonl"):
                origin = row["origin"]["source_row_index"]
                if (row.get("schema_version") != FORMAT or type(origin) is not int or origin <= last_origin
                        or row["sample_key"] != f"s1:{row['source']}:{origin}"):
                    raise ValueError("v4 training original-row identity/order changed")
                last_origin = origin
                if row["view"] == "audiomcq_cot" and (row["answer"] != row["original_metadata"]["answer"]
                        or row.get("cot_target_replaced_with_direct_answer") is not False):
                    raise ValueError("v4 CoT must supervise the full original answer")
                item = encode_record(row, text)
                verify_text_audit(row, item)
                path = row["resolved_path"]
                if path not in stamps:
                    raise ValueError("v4 inventory missing retained original recording")
                used.add(path)
                views[row["view"]] += 1
                item.update(row_index=count, path=path, stat=stamps[path],
                            source_stage="stage1", view=row["view"])
                offsets.write(struct.pack("<Q", records.tell()))
                records.write((canonical(item) + "\n").encode("utf-8"))
                sources[row["source_dataset"]] = sources.get(row["source_dataset"], 0) + 1
                probes.setdefault(row["source_dataset"] + ":" + "stage1" + ":" + row["view"], count)
                if 52+len(item["post"]) > maximum:
                    maximum, longest_row = 52+len(item["post"]), count
                count += 1
                if count % 10000 == 0:
                    print(f"[samsone-ft] indexed {count:,}/{data['rows']:,}; no audio decoding", flush=True)
            offsets.write(struct.pack("<Q", records.tell()))
            sync(records)
            sync(offsets)
        report = json.loads((data_dir / "dataset_report.json").read_text(encoding="utf-8"))
        if count != data["rows"] or dict(views) != report["retained_view_counts"] or used != set(stamps):
            raise ValueError("index did not cover every v4 row/view/inventory reference")
        if (load_sealed(data_dir / "manifest.json")["seal_sha256"] != data["seal_sha256"]
                or metadata_stamps(data_dir, data) != stamps_before or code_identity() != binding["code"]):
            raise ValueError("dataset/code changed while indexing")
        if {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))} != text_files:
            raise ValueError("tokenizer assets changed while indexing")
        known_bytes = sum(x["bytes"] for x in stamps.values() if x is not None)
        unknown = sum(x is None for x in stamps.values())
        seal_json(stage / "index.json", {"status": "PASS", "binding": binding, "rows": count,
            "max_sequence_tokens": maximum, "longest_row": longest_row, "source_counts": sources, "probe_rows": probes,
            "view_counts": dict(views), "staging": {"unique_audio_files": len(stamps),
            "known_audio_bytes": known_bytes, "unknown_size_files": unknown,
            "total_audio_bytes": None if unknown else known_bytes},
            "decode_status": "NOT_CHECKED", "files": {name: {"bytes": (stage / name).stat().st_size,
            "sha256": sha256_file(stage / name)} for name in ("records.jsonl", "offsets.u64")}})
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

    def __getitem__(self, index):
        import torch
        from samsone_stage1.audio import load_audio
        from .staging import local_name
        item = self.records[index]
        path = self.stage_root / local_name(item["path"]) if self.local else Path(item["path"])
        try:
            wave = load_audio(path, sample_rate=16000)
            wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
            wave, mask = self.instance.crop_or_pad(wave, mask)
            features = self.instance.feature_extractor(wave, mask)
            return item, features
        except Exception as error:
            raise RuntimeError(f"audio load failed: sample_key={item['sample_key']} row={index} path={path}: {error}") from error


def collate(items, tokenizer):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    rows, features = zip(*items)
    return {"audio_features_batch": {k: torch.cat([x[k] for x in features]) for k in features[0]},
            "metadata_batch": {AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.arange(len(rows))},
            "pre_audio_tokens_batch": tokenizer.pad([{"input_ids": x["pre"]} for x in rows], padding=True, return_tensors="pt"),
            "post_audio_tokens_batch": tokenizer.pad([{"input_ids": x["post"]} for x in rows], padding=True, return_tensors="pt"),
            "response_mask_batch": pad_sequence([torch.tensor(x["response"]) for x in rows], batch_first=True, padding_value=0)}
