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
from samsone_s2_data_prepare.prepare import resolve_audio, verify_dataset
from .contract import MAX_TOKENS, PACKAGE, code_identity, load_sealed, seal_json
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


def text_dataset(tokenizer):
    from .native_text import QATextDataset
    return QATextDataset([], [], tokenizer, str(PACKAGE / "native_template.json"),
        TextPreprocessorPipeline([ToLowerCase(), RemoveExcessiveWhitespace(), RemoveNonLatin(),
                                  RemoveRepeatedSpecialChars()]), " answer: ",
        str(PACKAGE.parent / "samsone_stage1/prune_map.json"))


def encode_record(row, dataset):
    from samsone_s2_data_prepare.schema import validate_s2
    validate_s2(row)
    dataset.prompts, dataset.responses = [row["input"]], [row["answer"]]
    encoded = dataset[0]
    pre, post, response = encoded.pre_audio_tokens, encoded.post_audio_tokens, encoded.response_mask
    if pre or not post or not any(response) or len(post) != len(response):
        raise ValueError(f"invalid native text layout: {row['sample_key']}")
    start = response.index(1)
    if (post[-1] != 0 or post.count(0) != 1 or response != [0] * start + [1] * (len(post) - start)
            or len(pre) + 52 + len(post) > MAX_TOKENS):
        raise ValueError(f"native sequence/EOS/length failed, no truncation permitted: {row['sample_key']}")
    # Find the boundary after the FINAL appended cue colon using offsets of
    # the original whole prompt, never independently tokenize text fragments.
    prompt = dataset.text_preprocessor(row["input"]) + dataset.response_prefix
    if dataset.response_prefix != " answer: " or not prompt.endswith(" answer: "):
        raise ValueError("native answer cue changed")
    tokens = dataset.tokenizer(prompt, return_offsets_mapping=True)
    ids = [dataset.reverse_map[t] for t in tokens["input_ids"]]
    if ids != post[:start]:
        raise ValueError("full native prompt token identity changed: " + row["sample_key"])
    boundary = len(prompt)-1  # after the final colon, before the prompt's space
    offsets = tokens["offset_mapping"]
    if any(a < boundary < b for a, b in offsets):
        raise ValueError("BPE token crosses answer colon boundary: " + row["sample_key"])
    cut = sum(b <= boundary for a, b in offsets)
    # Confirm the actual final prompt token is precisely the original space,
    # and remains UNSUPERVISED. It predicts the first supervised answer token.
    if (not 0 < cut < start or start-cut != 1 or offsets[cut:] != [(boundary, len(prompt))]
            or dataset.tokenizer.decode(tokens["input_ids"][cut:], clean_up_tokenization_spaces=False) != " "):
        raise ValueError("post-colon predictor must be one native prompt space token: " + row["sample_key"])
    return {"sample_key": row["sample_key"], "source_dataset": row["source_dataset"],
            "metadata_sha256": digest(row), "pre": pre, "post": post, "response": response,
            "context": post[:cut], "answer_segment": post[cut:], "answer_response": response[cut:],
            "answer_start_in_segment": 1, "split_policy": "whole-prompt-final-colon-space-v1"}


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
    from samsone_stage1.common import file_sha
    data_dir = Path(data_dir).resolve()
    data = verify_dataset(data_dir)  # verifies artifact contents and stat, never decodes.
    tokenizer = native_tokenizer(text_dir)
    text_files = {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))}
    binding = {"training_data_format": FORMAT, "dataset_seal": data["seal_sha256"], "dataset_dir": str(data_dir),
               "tokenizer_files": text_files, "code": code_identity()}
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
        with (stage / "records.jsonl").open("wb") as records, (stage / "offsets.u64").open("wb") as offsets:
            for row in iter_rows(data_dir / "train.json"):
                item = encode_record(row, text)
                path = str(resolve_audio(row, paths))
                item.update(row_index=count, path=path, stat=stamps[path],
                            source_stage="s2", view="audiomcq_mcq" if row["source"] == "audiomcq" else "avqa_direct")
                offsets.write(struct.pack("<Q", records.tell()))
                records.write((canonical(item) + "\n").encode("utf-8"))
                sources[row["source_dataset"]] = sources.get(row["source_dataset"], 0) + 1
                probes.setdefault(row["source_dataset"] + ":s2:" + item["view"], count)
                maximum = max(maximum, 52 + len(item["post"]))
                count += 1
                if count % 10000 == 0:
                    print(f"[samsone-ft] indexed {count:,}/{data['rows']:,}; no audio decoding", flush=True)
            offsets.write(struct.pack("<Q", records.tell()))
            sync(records)
            sync(offsets)
        if count != data["rows"]:
            raise ValueError("index did not cover the sealed S2 rows")
        if verify_dataset(data_dir)["seal_sha256"] != data["seal_sha256"] or code_identity() != binding["code"]:
            raise ValueError("dataset/code changed while indexing")
        if {p.name: file_sha(p) for p in sorted(Path(text_dir).glob("*.json"))} != text_files:
            raise ValueError("tokenizer assets changed while indexing")
        seal_json(stage / "index.json", {"status": "PASS", "binding": binding, "rows": count,
            "max_sequence_tokens": maximum, "source_counts": sources, "probe_rows": probes,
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
            "context_ids": pad_sequence([torch.tensor(x["context"]) for x in rows], batch_first=True, padding_value=0),
            "context_lengths": torch.tensor([len(x["context"]) for x in rows]),
            "answer_ids": pad_sequence([torch.tensor(x["answer_segment"]) for x in rows], batch_first=True, padding_value=0),
            "answer_lengths": torch.tensor([len(x["answer_segment"]) for x in rows]),
            "answer_response": pad_sequence([torch.tensor(x["answer_response"]) for x in rows], batch_first=True, padding_value=0)}
