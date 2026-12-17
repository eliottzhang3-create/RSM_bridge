"""Join sealed tokens and final audio mappings without re-tokenizing/decoding."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from itertools import zip_longest
import json
import mmap
import os
from pathlib import Path
import sqlite3
import struct
import tempfile

from aural_data_prepare.prepare import exclusive_lock, read_jsonl, regular
from samsone_speech_stage1_audio.materialize import (FORMAT as AUDIO_FORMAT, FILES as AUDIO_FILES,
    check_artifacts, final_path, load_source, relative_path, sealed_json)
from .contract import MAX_TOKENS, TASKS, code_identity, digest, identity, load_sealed, seal_json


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
    training, _ = load_source(Path(data_dir))
    audio = sealed_json(Path(audio_dir) / "manifest.json")
    if audio.get("format") != AUDIO_FORMAT or audio.get("status") != "PASS" or set(audio["artifacts"]) != set(AUDIO_FILES):
        raise ValueError("passed final audio materialization is required")
    check_artifacts(Path(audio_dir), audio)
    if (audio["binding"]["source_manifest_sha256"] != training["manifest_sha256"]
            or audio["binding"]["source_train_sha256"] != training["artifacts"]["train.jsonl"]["sha256"]
            or audio["summary"]["training_rows"] != training["summary"]["rows"]):
        raise ValueError("audio mapping belongs to another training manifest")
    return training, audio


def validate_tokens(row):
    pre, post, response = row["pre_audio_tokens"], row["post_audio_tokens"], row["response_mask"]
    prompt, target = row["prompt"], row["target"]
    if (row["task"] not in TASKS or pre != [] or not post or len(post) != len(response)
            or any(type(v) is not int or not 0 <= v < 34111 for v in post)
            or any(type(v) is not int or v not in (0, 1) for v in response) or 1 not in response):
        raise ValueError("invalid saved native token/mask layout")
    start = response.index(1)
    if (response != [0] * start + [1] * (len(post) - start) or post[-1] != 0 or post.count(0) != 1
            or 52 + len(post) > MAX_TOKENS or row["total_tokens"] != 52 + len(post)
            or row["target_tokens"] != sum(response) or not target or target != target.lower()
            or prompt != prompt.lower() or not prompt.endswith(" answer: ") or prompt.count("answer:") != 1
            or (row["task"] == "dailytalk" and prompt != "respond. answer: ")):
        raise ValueError("saved lowercase/EOS/answer-only/1024 contract differs; no online repair")
    return {"sample_key": row["draw_id"], "candidate_key": row["candidate_key"], "task": row["task"],
            "pre": pre, "post": post, "response": response}


def verify_index(root, binding=None):
    root = Path(root)
    seal = load_sealed(root / "index.json")
    if seal.get("status") != "PASS" or seal.get("format") != "samsone356m_speech_stage1_audio_last2_index_v1":
        raise ValueError("invalid speech Stage-1 index")
    if binding is not None and seal["binding"] != binding:
        raise ValueError("index belongs to another input/code/tokenizer")
    if set(seal["files"]) != {"records.jsonl", "offsets.u64", "staging_files.jsonl"}:
        raise ValueError("wrong index artifact inventory")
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
            raise ValueError(f"source audio changed since materialization: {entry['path']}")
    return seal


def build_index(data_dir, audio_dir, text_dir, cache_root):
    data_dir, audio_dir = Path(data_dir), Path(audio_dir)
    training, audio = source_manifests(data_dir, audio_dir)
    native_tokenizer(text_dir)
    tokenizer_files = {p.name: identity(p)["sha256"] for p in sorted(Path(text_dir).glob("*.json"))}
    binding = {"training_manifest": training["manifest_sha256"], "audio_manifest": audio["manifest_sha256"],
               "tokenizer_files": tokenizer_files, "code": code_identity()}
    cache = Path(cache_root).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / digest(binding)
    with exclusive_lock(target.with_name(target.name + ".lock")):
        if target.exists():
            verify_index(target, binding)
            verify_sources(target)
            return target
        stage = Path(tempfile.mkdtemp(prefix=target.name + ".building-", dir=cache))
        roots = json.loads((audio_dir / "roots.json").read_text(encoding="utf-8"))
        with closing(sqlite3.connect(str(stage / "join.sqlite"))) as db:
            db.executescript("CREATE TABLE files(fid TEXT PRIMARY KEY,refs INTEGER,seen INTEGER DEFAULT 0,record TEXT); CREATE TABLE maps(aid TEXT PRIMARY KEY,refs INTEGER,seen INTEGER DEFAULT 0,record TEXT);")
            file_bytes, file_count = 0, 0
            with (stage / "staging_files.jsonl").open("wb") as output:
                for entry in read_jsonl(audio_dir / "staging_files.jsonl"):
                    path = final_path(audio_dir.resolve(), entry, roots)
                    stamp = regular(path)
                    if (stamp.st_size, stamp.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
                        raise ValueError(f"audio source stat changed: {path}")
                    relative_path(entry["staging_relative_path"])
                    saved = dict(entry, path=str(path.resolve()))
                    encoded = json.dumps(saved, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    output.write((encoded + "\n").encode())
                    db.execute("INSERT INTO files(fid,refs,record) VALUES(?,?,?)", (entry["file_id"], entry["reference_rows"], encoded))
                    file_bytes += stamp.st_size
                    file_count += 1
                output.flush()
                os.fsync(output.fileno())
            for mapping in read_jsonl(audio_dir / "audio_map.jsonl"):
                if digest(mapping["original_audio"]) != mapping["audio_id"]:
                    raise ValueError("final audio identity differs")
                db.execute("INSERT INTO maps(aid,refs,record) VALUES(?,?,?)", (mapping["audio_id"], mapping["reference_rows"], json.dumps(mapping)))
            counts, maximum, probes = Counter(), 0, {}
            with (stage / "records.jsonl").open("wb") as records, (stage / "offsets.u64").open("wb") as offsets:
                for number, (row, mapped) in enumerate(zip_longest(read_jsonl(data_dir / "train.jsonl"), read_jsonl(audio_dir / "train_audio.jsonl"))):
                    if row is None or mapped is None or row["row_index"] != number:
                        raise ValueError("training/audio aligned row counts or order differ")
                    for key in ("row_index", "draw_id", "candidate_key", "audio_id"):
                        if row[key] != mapped[key]:
                            raise ValueError(f"aligned training/audio identity differs: {key}")
                    saved = db.execute("SELECT record FROM maps WHERE aid=?", (row["audio_id"],)).fetchone()
                    file = db.execute("SELECT record FROM files WHERE fid=?", (mapped["file_id"],)).fetchone()
                    if saved is None or file is None:
                        raise ValueError("missing audio/file reference")
                    mapping, file = json.loads(saved[0]), json.loads(file[0])
                    if (mapping["file_id"] != mapped["file_id"] or mapping["original_audio"] != row["audio"]
                            or mapping["task"] != row["task"] or file["task"] != row["task"]
                            or file["staging_relative_path"] != mapped["staging_relative_path"]
                            or mapping["staging_relative_path"] != mapped["staging_relative_path"]):
                        raise ValueError("final audio/file/row mapping differs")
                    item = validate_tokens(row)
                    item.update(row_index=number, path=file["path"], stat={"bytes": file["bytes"], "mtime_ns": file["mtime_ns"]},
                                file_id=file["file_id"], staging_relative_path=file["staging_relative_path"], duration_seconds=file["duration_seconds"])
                    offsets.write(struct.pack("<Q", records.tell()))
                    records.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                    db.execute("UPDATE maps SET seen=seen+1 WHERE aid=?", (row["audio_id"],))
                    db.execute("UPDATE files SET seen=seen+1 WHERE fid=?", (file["file_id"],))
                    counts[row["task"]] += 1
                    probes.setdefault(row["task"], number)
                    key = row["task"] + ":longest"
                    if key not in probes or row["total_tokens"] > probes[key][0]:
                        probes[key] = [row["total_tokens"], number]
                    maximum = max(maximum, row["total_tokens"])
                    if (number + 1) % 50000 == 0:
                        print(json.dumps({"event": "SPEECH_INDEX_PROGRESS", "rows": number + 1}), flush=True)
                rows = sum(counts.values())
                offsets.write(struct.pack("<Q", records.tell()))
                for handle in (records, offsets):
                    handle.flush()
                    os.fsync(handle.fileno())
            if (dict(counts) != training["summary"]["task_rows"] or rows != audio["summary"]["training_rows"]
                    or file_count != audio["summary"]["staging_files"] or file_bytes != audio["summary"]["staging_total_bytes"]
                    or db.execute("SELECT COUNT(*) FROM maps").fetchone()[0] != audio["summary"]["unique_audio_inputs"]
                    or db.execute("SELECT COUNT(*) FROM maps WHERE seen!=refs").fetchone()[0]
                    or db.execute("SELECT COUNT(*) FROM files WHERE seen!=refs").fetchone()[0]):
                raise ValueError("final training/audio/file quota or reference accounting differs")
            probes = {k: (v[1] if isinstance(v, list) else v) for k, v in probes.items()}
        (stage / "join.sqlite").unlink()
        after_training, after_audio = source_manifests(data_dir, audio_dir)
        if (after_training["manifest_sha256"] != training["manifest_sha256"] or after_audio["manifest_sha256"] != audio["manifest_sha256"]
                or code_identity() != binding["code"] or {p.name: identity(p)["sha256"] for p in sorted(Path(text_dir).glob("*.json"))} != tokenizer_files):
            raise ValueError("input/code/tokenizer changed during indexing")
        seal_json(stage / "index.json", {"status": "PASS", "format": "samsone356m_speech_stage1_audio_last2_index_v1", "binding": binding,
            "rows": rows, "max_sequence_tokens": maximum, "source_counts": dict(counts), "probe_rows": probes,
            "staging_files": file_count, "staging_total_bytes": file_bytes, "decode_status": "NOT_CHECKED",
            "files": {name: identity(stage / name) for name in ("records.jsonl", "offsets.u64", "staging_files.jsonl")}})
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
