"""Sealed AURAL target tokens plus fixed prompt; no Parquet or audio decoding."""
from __future__ import annotations

from collections import Counter
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

from aural_data_prepare.prepare import (audio_path, exclusive_lock, load_json, read_jsonl, regular, reject_symlink)
from aural_data_prepare.text_view import VIEW_FORMAT, ASSET_SHA, Encoder, asset_binding, RESERVED
from samsone_speech_stage1_audio.materialize import relative_path
from .contract import MAX_TOKENS, TASKS, PROMPT, code_identity, digest, identity, load_sealed, seal_json, write_json


def native_tokenizer(path):
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from .initialization import validate_assets
    validate_assets(SimpleNamespace(text_model_dir=str(path)))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.chat_template or tokenizer.encode("", add_special_tokens=True):
        raise ValueError("native tokenizer must not add chat/BOS tokens")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
    if tokenizer.eos_token_id != 0 or tokenizer.pad_token_id != 0 or tokenizer.padding_side != "right":
        raise ValueError("native right-padding/EOS=0 contract differs")
    return tokenizer


def source_manifests(data_dir, audio_dir):
    assets = asset_binding(Path(audio_dir))
    view = load_json(Path(data_dir) / "manifest.json")
    if (view.get("format") != VIEW_FORMAT or view.get("status") != "PASS"
            or view.get("manifest_sha256") != digest({k: v for k, v in view.items() if k != "manifest_sha256"})
            or view["binding"]["asset_manifest_sha256"] != assets["manifest_sha256"]
            or view["binding"]["tokenizer_assets_sha256_lf"] != ASSET_SHA):
        raise ValueError("passed AURAL text view must match the sealed audio assets/tokenizer")
    required = {".view_state.json", "train.jsonl", "excluded.jsonl", "offsets.u64", "staging_audio.jsonl", "report.json"}
    if set(view["artifacts"]) != required:
        raise ValueError("unexpected AURAL text-view artifact inventory")
    for name, expected in view["artifacts"].items():
        if identity(Path(data_dir) / name) != expected:
            raise ValueError(f"AURAL text artifact changed: {name}")
    return view, assets


def prompt_tokens():
    encoder = Encoder()
    result = [encoder.reverse_map[token] for token in encoder.tokenizer.encode(PROMPT, add_special_tokens=False).ids]
    if not result or 0 in result:
        raise ValueError("fixed prompt has an invalid EOS boundary")
    return result


def encode_record(row, fixed_tokens):
    """Preserve all old target IDs; only replace the separately-tokenized prompt."""
    if row["dataset"] not in TASKS or row["sample_key"] != row["dataset"] + ":" + row["id"]:
        raise ValueError("unexpected Stage2 dataset/sample identity")
    values = row["normalized"]
    for field in ("reasoning", "response"):
        if not values[field] or values[field] != values[field].lower() or RESERVED.search(values[field]):
            raise ValueError(f"invalid normalized CoT/answer: {row['sample_key']}")
    expected = "<think>" + values["reasoning"] + "</think><answer>" + values["response"] + "</answer>"
    post, old_prompt, count, response = row["post_audio_tokens"], row["prompt_tokens"], row["target_tokens"], row["response_mask"]
    if (row["target"] != expected or row["pre_audio_tokens"] != [] or row["prompt"] != values["instruction"] + " answer: "
            or type(old_prompt) is not int or old_prompt <= 0 or type(count) is not int or count <= 0
            or len(post) != old_prompt + count or row["total_tokens"] != 52 + len(post)
            or any(type(token) is not int or not 0 <= token < 34111 for token in post)
            or post[-1] != 0 or post.count(0) != 1
            or response != [0] * old_prompt + [1] * count):
        raise ValueError(f"invalid sealed CoT/answer tokens/mask: {row['sample_key']}")
    target = post[old_prompt:]
    return {"sample_key": row["sample_key"], "candidate_key": row["sample_key"], "task": row["dataset"],
            "source": row["source"], "pre": [], "post": fixed_tokens + target,
            "response": [0] * len(fixed_tokens) + [1] * len(target),
            "prompt": PROMPT, "target": expected, "prompt_tokens": len(fixed_tokens),
            "target_tokens": len(target), "total_tokens": 52 + len(fixed_tokens) + len(target),
            "reasoning": values["reasoning"], "reply": values["response"],
            "original_instruction": row["original"]["instruction"], "source_row_sha256": digest(row)}


def verify_index(root, binding=None):
    root = Path(root)
    seal = load_sealed(root / "index.json")
    if seal.get("status") != "PASS" or seal.get("format") != "samsone356m_speech_stage2_l14_28x2_token_gate_index_v1":
        raise ValueError("invalid Stage2 index")
    if binding is not None and seal["binding"] != binding:
        raise ValueError("index belongs to another input/code/tokenizer")
    if set(seal["files"]) != {"records.jsonl", "offsets.u64", "staging_files.jsonl", "admission_report.json"}:
        raise ValueError("wrong Stage2 index artifact inventory")
    for name, expected in seal["files"].items():
        if identity(root / name) != expected:
            raise ValueError(f"index artifact changed: {name}")
    if regular(root / "offsets.u64").st_size != (seal["rows"] + 1) * 8:
        raise ValueError("wrong index offsets")
    return seal


def verify_sources(index_dir):
    seal = verify_index(index_dir)
    for entry in read_jsonl(Path(index_dir) / "staging_files.jsonl"):
        stamp = regular(Path(entry["path"]))
        if (stamp.st_size, stamp.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
            raise ValueError(f"source FLAC changed after indexing: {entry['path']}")
    return seal


def build_index(data_dir, audio_dir, text_dir, cache_root):
    data_dir, audio_dir = Path(data_dir), Path(audio_dir)
    view, assets = source_manifests(data_dir, audio_dir)
    native_tokenizer(text_dir)
    fixed = prompt_tokens()
    tokenizer_files = {p.name: identity(p)["sha256"] for p in sorted(Path(text_dir).glob("*.json"))}
    binding = {"text_view_manifest": view["manifest_sha256"], "audio_manifest": assets["manifest_sha256"],
               "tokenizer_files": tokenizer_files, "code": code_identity(), "fixed_prompt": PROMPT,
               "target_policy": "reuse exact saved target IDs including full labels and EOS; no text normalization", "max_tokens": MAX_TOKENS}
    cache = Path(cache_root).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / digest(binding)
    with exclusive_lock(target.with_name(target.name + ".lock")):
        if target.exists():
            verify_index(target, binding)
            verify_sources(target)
            return target
        stage = Path(tempfile.mkdtemp(prefix=target.name + ".building-", dir=cache))
        inventory, refs, file_refs = {}, Counter(), Counter()
        for entry in read_jsonl(data_dir / "staging_audio.jsonl"):
            sha = entry["sha256"]
            if sha in inventory or entry["path"] != audio_path(sha):
                raise ValueError("duplicate/noncanonical FLAC inventory")
            inventory[sha] = entry
        if (len(inventory) != view["summary"]["unique_staging_audio"]
                or sum(e["bytes"] for e in inventory.values()) != view["summary"]["staging_audio_bytes"]):
            raise ValueError("AURAL staging inventory totals differ")
        counts, maximum, probes, dropped, examples, seen = Counter(), 0, {}, Counter(), [], set()
        maximum_audio, input_count = 0., 0
        with (stage / "records.jsonl").open("wb") as records, (stage / "offsets.u64").open("wb") as offsets:
            for row in read_jsonl(data_dir / "train.jsonl"):
                key, audio = row["sample_key"], row["audio"]
                if key in seen:
                    raise ValueError("duplicate sample key in sealed view")
                seen.add(key)
                input_count += 1
                entry = inventory.get(audio["sha256"])
                if entry is None or audio != {k: v for k, v in entry.items() if k != "reference_rows"}:
                    raise ValueError(f"wrong FLAC reference: {key}")
                refs[audio["sha256"]] += 1
                encoded = encode_record(row, fixed)
                maximum_audio = max(maximum_audio, audio["duration_seconds"])
                reason = ("total_tokens_over1024" if encoded["total_tokens"] > MAX_TOKENS else
                          "audio_over30s" if not 0 < audio["duration_seconds"] <= 30 else None)
                if reason:
                    dropped[reason] += 1
                    if len(examples) < 6: examples.append({"sample_key": key, "reason": reason, "tokens": encoded["total_tokens"], "seconds": audio["duration_seconds"]})
                    continue
                path = audio_dir / relative_path(audio["path"])
                stamp = regular(path)
                if stamp.st_size != audio["bytes"]:
                    raise ValueError(f"FLAC size changed: {path}")
                number = sum(counts.values())
                encoded.update(row_index=number, path=str(path.resolve()), file_id=audio["sha256"],
                    stat={"bytes": stamp.st_size, "mtime_ns": stamp.st_mtime_ns},
                    staging_relative_path=audio["path"], duration_seconds=audio["duration_seconds"])
                offsets.write(struct.pack("<Q", records.tell()))
                records.write((json.dumps(encoded, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                counts[row["dataset"]] += 1
                file_refs[audio["sha256"]] += 1
                probes.setdefault(row["dataset"], number)
                longest = row["dataset"] + ":longest"
                if longest not in probes or encoded["total_tokens"] > probes[longest][0]:
                    probes[longest] = [encoded["total_tokens"], number]
                maximum = max(maximum, encoded["total_tokens"])
                if input_count % 50000 == 0:
                    print(json.dumps({"event": "STAGE2_INDEX_PROGRESS", "rows": input_count}), flush=True)
            offsets.write(struct.pack("<Q", records.tell()))
            for handle in (records, offsets):
                handle.flush(); os.fsync(handle.fileno())
        report = {"input_rows": input_count, "rows": sum(counts.values()), "dataset_rows": dict(counts),
                  "blocking_admission": dict(dropped), "examples": examples, "max_total_tokens": maximum,
                  "max_audio_seconds": maximum_audio, "prompt": PROMPT, "prompt_tokens": len(fixed),
                  "audio_content_read": False, "target_truncation": False}
        write_json(stage / "admission_report.json", report)
        if input_count != view["summary"]["retained_rows"] or any(refs[sha] != entry["reference_rows"] for sha, entry in inventory.items()):
            raise ValueError("source view audio/row coverage differs")
        if dropped:
            raise ValueError(f"Stage2 new prompt/duration admission blocked; no silent filtering: {report}; report={stage / 'admission_report.json'}")
        if dict(counts) != view["summary"]["dataset_rows"]:
            raise ValueError("Stage2 dataset counts differ from retained text view")
        total, files = 0, 0
        with (stage / "staging_files.jsonl").open("wb") as output:
            for sha in sorted(file_refs):
                entry = inventory[sha]
                path = audio_dir / relative_path(entry["path"])
                stamp = regular(path)
                saved = {**entry, "file_id": sha, "path": str(path.resolve()), "staging_relative_path": entry["path"], "mtime_ns": stamp.st_mtime_ns}
                output.write((json.dumps(saved, separators=(",", ":")) + "\n").encode())
                total += entry["bytes"]; files += 1
            output.flush(); os.fsync(output.fileno())
        after_view, after_assets = source_manifests(data_dir, audio_dir)
        if (after_view["manifest_sha256"] != view["manifest_sha256"] or after_assets["manifest_sha256"] != assets["manifest_sha256"]
                or code_identity() != binding["code"] or {p.name: identity(p)["sha256"] for p in sorted(Path(text_dir).glob("*.json"))} != tokenizer_files):
            raise ValueError("source/code/tokenizer changed during index creation")
        seal_json(stage / "index.json", {"status": "PASS", "format": "samsone356m_speech_stage2_l14_28x2_token_gate_index_v1", "binding": binding,
            "rows": sum(counts.values()), "max_sequence_tokens": maximum, "max_audio_seconds": maximum_audio,
            "source_counts": dict(counts), "probe_rows": {k: v[1] if isinstance(v, list) else v for k, v in probes.items()},
            "staging_files": files, "staging_total_bytes": total, "decode_status": "NOT_CHECKED",
            "files": {name: identity(stage / name) for name in ("records.jsonl", "offsets.u64", "staging_files.jsonl", "admission_report.json")}})
        verify_index(stage, binding)
        stage.rename(target)
        return target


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
        self.stage_root, self.local = Path(stage_root) if stage_root else None, bool(stage_root)

    def __getitem__(self, index):
        import torch
        from samsone_stage1.audio import load_audio
        item = self.records[index]
        path = self.stage_root / relative_path(item["staging_relative_path"]) if self.local else Path(item["path"])
        try:
            wave = load_audio(path, sample_rate=16000)
            if wave.shape[-1] > 480000:
                raise ValueError("decoded/resampled audio exceeds 30 seconds; no silent crop")
            wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
            wave, mask = self.instance.crop_or_pad(wave, mask)
            features = self.instance.feature_extractor(wave, mask)
            return item, features
        except Exception as error:
            raise RuntimeError(f"audio failed: draw_id={item['sample_key']} task={item['task']} row={index} path={path}: {error}") from error


def collate(items, tokenizer):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    rows, features = zip(*items)
    return {"audio_features_batch": {k: torch.cat([x[k] for x in features]) for k in features[0]},
            "metadata_batch": {AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.arange(len(rows))},
            "pre_audio_tokens_batch": tokenizer.pad([{"input_ids": x["pre"]} for x in rows], padding=True, return_tensors="pt"),
            "post_audio_tokens_batch": tokenizer.pad([{"input_ids": x["post"]} for x in rows], padding=True, return_tensors="pt"),
            "response_mask_batch": pad_sequence([torch.tensor(x["response"]) for x in rows], batch_first=True, padding_value=0),
            "task_ids": torch.tensor([TASKS.index(x["task"]) for x in rows])}
