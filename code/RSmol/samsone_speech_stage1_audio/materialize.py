"""Materialize exact SWBD PCM byte ranges and map every Stage-1 audio input.

Only Python's standard library is used. No waveform decoder, resampler, ML
package, GPU, or archives. Whole MP3/WAV inputs are hashed and reused in place.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import struct
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aural_data_prepare.prepare import (atomic_json, canonical, digest, emit, exclusive_lock,
                                       file_sha256, load_json, read_jsonl, regular, reject_symlink, walk_files)
from samsone_speech_stage1_prepare.audio_info import wav_info

FORMAT = "samsone_speech_stage1_materialized_audio_v1"
SOURCE_FORMAT = "samsone_speech_stage1_fixed_draws_v1"
HOME = Path("/hpc_stor03/sjtu_home/jinwei.zhang")
TASKS = ("swbd", "paraspeechcaps", "dailytalk")
ROOT_TASK = {"swbd": "swbd", "emilia": "paraspeechcaps", "dailytalk": "dailytalk"}
FILES = (".state.json", "roots.json", "audio_map.jsonl", "train_audio.jsonl",
         "train_audio.offsets.u64", "staging_files.jsonl", "summary.json")
POLICY = {"pcm_cut": "copy exact [start_frame,end_frame) interleaved PCM bytes; native format preserved",
          "wave_header": "canonical 44-byte integer PCM RIFF header; pad odd payload with one byte",
          "whole_audio": "hash and reuse original Para MP3 and DailyTalk WAV; no copy or conversion",
          "deduplication": "one staging file per materialized audio_id or original root+relative file; repeated training draws share it",
          "byte_accounting": "sum actual st_size of unique staging files including WAV headers; excludes metadata/inode overhead",
          "waveform_decode": False, "resample": False, "tar": False}


def write_row(stream, row):
    stream.write((canonical(row) + "\n").encode("utf-8"))


def source_identity(path):
    return {"bytes": regular(path).st_size, "sha256": file_sha256(path)}


def code_identity():
    here = Path(__file__).resolve().parent
    paths = [*here.glob("*.py"), here.parent / "aural_data_prepare/prepare.py",
             here.parent / "samsone_speech_stage1_prepare/audio_info.py"]
    return {p.relative_to(here.parent).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(paths)}


def sealed_json(path):
    manifest = load_json(path)
    if digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise ValueError(f"manifest checksum mismatch: {path}")
    return manifest


def check_artifacts(root, manifest):
    for name, expected in manifest["artifacts"].items():
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("invalid manifest artifact name")
        if source_identity(root / name) != expected:
            raise ValueError(f"artifact size/SHA mismatch: {name}")


def load_source(root):
    manifest = sealed_json(root / "manifest.json")
    if manifest.get("format") != SOURCE_FORMAT or manifest.get("status") != "PASS":
        raise ValueError("a completed Stage-1 training manifest is required")
    required = {"train.jsonl", "offsets.u64", "audio_plan.jsonl", "staging_sources.jsonl", "sampling_report.json"}
    if set(manifest["artifacts"]) != required:
        raise ValueError("unexpected Stage-1 artifact inventory")
    check_artifacts(root, manifest)
    audit = sealed_json(root / "audit_manifest.json")
    if (audit.get("status") != "PASS" or not audit["summary"]["ready_for_manifest"]
            or audit["manifest_sha256"] != manifest["audit_manifest_sha256"] or audit["binding"] != manifest["binding"]):
        raise ValueError("training manifest does not match a passed audit")
    if source_identity(root / "roots.json") != audit["artifacts"]["roots.json"]:
        raise ValueError("source roots changed since audit")
    return manifest, load_json(root / "roots.json")


def relative_path(value):
    if not isinstance(value, str) or not value or any(c in value for c in ("\\", ":", "\0")):
        raise ValueError("invalid relative path")
    p = PurePosixPath(value)
    if p.is_absolute() or any(x in (".", "..") for x in p.parts) or p.as_posix() != value:
        raise ValueError(f"unsafe relative path: {value}")
    return Path(*p.parts)


def source_path(source, roots):
    if source["root"] not in ROOT_TASK:
        raise ValueError("unknown original audio root")
    return Path(roots[source["root"]]) / relative_path(source["relative_path"])


def checked_stat(path, source):
    stamp = regular(path)
    if (stamp.st_size, stamp.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
        raise ValueError(f"audio changed since Stage-1 admission: {path}")
    return stamp


def pcm_header(source, payload_bytes):
    channels, rate, bits = source["channels"], source["sample_rate"], source["bits_per_sample"]
    align = channels * (bits // 8)
    if (type(rate) is not int or rate <= 0 or channels != 1 or bits not in (8, 16, 24, 32)
            or payload_bytes <= 0 or payload_bytes % align or payload_bytes + 37 >= 2**32):
        raise ValueError("invalid PCM output geometry")
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + payload_bytes + (payload_bytes & 1),
                       b"WAVE", b"fmt ", 16, 1, channels, rate, rate * align, align, bits, b"data", payload_bytes)


def final_path(output, entry, roots):
    if entry["task"] not in TASKS or entry["source_root"] != {"swbd": "materialized", "paraspeechcaps": "emilia", "dailytalk": "dailytalk"}[entry["task"]]:
        raise ValueError("wrong staging source root for task")
    root = output if entry["source_root"] == "materialized" else Path(roots[entry["source_root"]])
    path = root / relative_path(entry["relative_path"])
    if entry["source_root"] == "materialized":
        if entry["relative_path"] != entry["staging_relative_path"] or not entry["relative_path"].startswith("swbd/"):
            raise ValueError("invalid materialized clip path")
        for parent in path.parents:
            reject_symlink(parent)
            if parent == output:
                break
    return path


def check_clip_info(source, saved):
    for key in ("sample_rate", "channels", "bits_per_sample", "total_frames", "data_offset", "data_bytes", "block_align", "header_sha256"):
        if source.get(key) != saved.get(key):
            raise ValueError(f"PCM header changed after admission: {key}")


def store_clip(output, item, payload):
    audio, aid = item["audio"], item["audio_id"]
    source = audio["source"]
    start, end = audio["start_frame"], audio["end_frame"]
    count = end - start
    header = pcm_header(source, len(payload))
    encoded = header + payload + (b"\0" if len(payload) & 1 else b"")
    expected_sha = hashlib.sha256(encoded).hexdigest()
    rel = f"swbd/{aid[:2]}/{aid}.wav"
    path = output / relative_path(rel)
    for parent in (output / "swbd", path.parent):
        reject_symlink(parent)
        parent.mkdir(exist_ok=True)
    reused = path.exists() or path.is_symlink()
    if reused:
        if regular(path).st_size != len(encoded) or file_sha256(path) != expected_sha:
            raise ValueError(f"completed clip is corrupt; not overwritten: {path}")
    else:
        temporary = path.with_suffix(".wav.partial")
        reject_symlink(temporary)
        if temporary.exists():
            regular(temporary)
        with temporary.open("wb") as stream:
            stream.write(encoded)
        if regular(temporary).st_size != len(encoded) or file_sha256(temporary) != expected_sha:
            raise ValueError(f"short or changed output clip: {temporary}")
        os.replace(temporary, path)
    info = wav_info(path)
    if (info["total_frames"] != count or info["sample_rate"] != source["sample_rate"]
            or info["channels"] != source["channels"] or info["bits_per_sample"] != source["bits_per_sample"]
            or info["data_bytes"] != len(payload)):
        raise ValueError(f"output clip header/frame count differs: {path}")
    fid = digest(["pcm_clip", aid])
    entry = {"file_id": fid, "task": "swbd", "source_root": "materialized", "relative_path": rel,
             "staging_relative_path": rel, "bytes": regular(path).st_size,
             "sha256": expected_sha, "mtime_ns": regular(path).st_mtime_ns,
             "pcm_payload_sha256": hashlib.sha256(payload).hexdigest(),
             "sample_rate": info["sample_rate"], "channels": info["channels"],
             "bits_per_sample": info["bits_per_sample"], "total_frames": count,
             "duration_seconds": info["duration_seconds"], "reference_rows": item["reference_rows"]}
    return entry, reused


def process_group(output, roots, items):
    first = items[0]
    source = first["audio"]["source"]
    path = source_path(source, roots)
    checked_stat(path, source)
    if any(item["audio"]["source"] != source for item in items):
        raise ValueError("conflicting identity/header snapshots for one source file")
    result = []
    if first["audio"]["kind"] == "pcm_segment":
        actual = wav_info(path)
        check_clip_info(source, actual)
        with path.open("rb") as stream:
            for item in sorted(items, key=lambda x: (x["audio"]["start_frame"], x["audio"]["end_frame"], x["audio_id"])):
                audio = item["audio"]
                start, end = audio["start_frame"], audio["end_frame"]
                if (type(start) is not int or type(end) is not int or start < 0 or end <= start
                        or end > source["total_frames"] or end - start > 30 * source["sample_rate"]):
                    raise ValueError("invalid/outside/over30 PCM frame range")
                stream.seek(source["data_offset"] + start * source["block_align"])
                payload = stream.read((end - start) * source["block_align"])
                if len(payload) != (end - start) * source["block_align"]:
                    raise ValueError(f"short PCM slice read: {path}")
                entry, reused = store_clip(output, item, payload)
                result.append((item, entry, reused))
    else:
        if any(item["audio"]["kind"] != "whole_file" for item in items):
            raise ValueError("mixed segment/whole-file source group")
        if source["root"] == "swbd":
            raise ValueError("whole SWBD calls cannot replace utterance clips")
        if not 0 < source["duration_seconds"] <= 30:
            raise ValueError("whole-file duration is outside admission bound")
        fid = digest(["whole_file", source["root"], source["relative_path"]])
        task = ROOT_TASK[source["root"]]
        suffix = Path(source["relative_path"]).suffix.lower()
        if suffix not in (".wav", ".mp3"):
            raise ValueError("unexpected original whole-file audio extension")
        entry = {"file_id": fid, "task": task, "source_root": source["root"],
                 "relative_path": source["relative_path"],
                 "staging_relative_path": f"{task}/{fid[:2]}/{fid}{suffix}",
                 "bytes": source["bytes"], "sha256": file_sha256(path), "mtime_ns": source["mtime_ns"],
                 "sample_rate": source["sample_rate"], "channels": source["channels"],
                 "duration_seconds": source["duration_seconds"],
                 "reference_rows": sum(item["reference_rows"] for item in items)}
        for item in items:
            result.append((item, entry, True))
    checked_stat(path, source)
    return result


def open_work(path):
    # A killed process can leave SQLite rollback/WAL sidecars. Never attach a
    # stale journal to a rebuilt database. Only these exact owned scratch names
    # may be removed, after the caller has checked state and acquired the lock.
    scratch = [path.with_name(path.name + suffix) for suffix in ("", "-journal", "-wal", "-shm")]
    for temporary in scratch:
        reject_symlink(temporary)
        if temporary.exists():
            regular(temporary)
    for temporary in scratch:
        if temporary.exists():
            temporary.unlink()
    db = sqlite3.connect(str(path))
    db.executescript("""
      PRAGMA synchronous=NORMAL;
      CREATE TABLE plan (audio_id TEXT PRIMARY KEY, task TEXT NOT NULL, kind TEXT NOT NULL,
                         source_key TEXT NOT NULL, refs INTEGER NOT NULL, record TEXT NOT NULL);
      CREATE INDEX plan_source ON plan(kind,source_key,audio_id);
      CREATE TABLE files (file_id TEXT PRIMARY KEY, task TEXT NOT NULL, stage_path TEXT UNIQUE NOT NULL,
                          refs INTEGER NOT NULL, record TEXT NOT NULL);
      CREATE TABLE mapping (audio_id TEXT PRIMARY KEY, file_id TEXT NOT NULL, refs INTEGER NOT NULL, record TEXT NOT NULL);
    """)
    return db


def group_iterator(db, kind):
    cursor = db.execute("SELECT DISTINCT source_key FROM plan WHERE kind=? ORDER BY source_key", (kind,))
    for (key,) in cursor:
        yield [json.loads(row[0]) for row in db.execute("SELECT record FROM plan WHERE kind=? AND source_key=? ORDER BY audio_id", (kind, key))]


def add_result(db, results):
    clips, reused = 0, 0
    for item, entry, was_reused in results:
        existing = db.execute("SELECT record FROM files WHERE file_id=?", (entry["file_id"],)).fetchone()
        if existing is None:
            db.execute("INSERT INTO files VALUES(?,?,?,?,?)", (entry["file_id"], entry["task"], entry["staging_relative_path"], entry["reference_rows"], canonical(entry)))
        elif json.loads(existing[0]) != entry:
            raise ValueError("conflicting staging file metadata")
        mapping = {"audio_id": item["audio_id"], "file_id": entry["file_id"], "task": entry["task"],
                   "reference_rows": item["reference_rows"], "staging_relative_path": entry["staging_relative_path"],
                   "original_audio": item["audio"]}
        db.execute("INSERT INTO mapping VALUES(?,?,?,?)", (item["audio_id"], entry["file_id"], item["reference_rows"], canonical(mapping)))
        if entry["task"] == "swbd":
            clips += 1
            reused += int(was_reused)
    return clips, reused


def summarize(db, training_rows, original_bytes):
    by_task = {}
    for task in TASKS:
        files, refs = db.execute("SELECT COUNT(*),COALESCE(SUM(refs),0) FROM files WHERE task=?", (task,)).fetchone()
        total = 0
        for (value,) in db.execute("SELECT record FROM files WHERE task=?", (task,)):
            total += json.loads(value)["bytes"]
        by_task[task] = {"files": files, "training_rows": refs, "bytes": total,
                         "GB": round(total / 10**9, 6), "GiB": round(total / 1024**3, 6)}
    total = sum(row["bytes"] for row in by_task.values())
    return {"training_rows": training_rows, "unique_audio_inputs": db.execute("SELECT COUNT(*) FROM mapping").fetchone()[0],
            "staging_files": sum(row["files"] for row in by_task.values()), "staging_total_bytes": total,
            "staging_total_GB": round(total / 10**9, 6), "staging_total_GiB": round(total / 1024**3, 6),
            "by_task": by_task, "source_bytes_before_swbd_cut": original_bytes,
            "audio_decoding_performed": False, "resampling_performed": False, "archives_created": False,
            "byte_count_basis": "actual unique file st_size including WAV headers; metadata/page/inode overhead excluded"}


def verify(output_dir, *, progress_every=50000):
    output = Path(output_dir)
    reject_symlink(output)
    output = output.resolve(strict=True)
    with exclusive_lock(output.with_name(output.name + ".lock")):
        return _verify(output, progress_every=progress_every)


def _verify(output_dir, *, progress_every=50000):
    output = Path(output_dir)
    reject_symlink(output)
    output = output.resolve(strict=True)
    manifest = sealed_json(output / "manifest.json")
    if manifest.get("format") != FORMAT or manifest.get("status") != "PASS" or set(manifest["artifacts"]) != set(FILES):
        raise ValueError("incomplete or unexpected materialized-audio manifest")
    check_artifacts(output, manifest)
    roots = load_json(output / "roots.json")
    counts, task_bytes, task_refs, total_bytes, materialized = Counter(), Counter(), Counter(), 0, set()
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("CREATE TABLE files (fid TEXT PRIMARY KEY,stage TEXT UNIQUE,refs INTEGER,task TEXT); CREATE TABLE maps (aid TEXT PRIMARY KEY,fid TEXT,refs INTEGER,seen INTEGER DEFAULT 0); CREATE INDEX map_files ON maps(fid);")
        for index, entry in enumerate(read_jsonl(output / "staging_files.jsonl"), 1):
            path = final_path(output, entry, roots)
            stamp = regular(path)
            if stamp.st_size != entry["bytes"]:
                raise ValueError(f"staging audio size mismatch: {path}")
            if file_sha256(path) != entry["sha256"]:
                raise ValueError(f"staging audio SHA mismatch: {path}")
            relative_path(entry["staging_relative_path"])
            if entry["source_root"] == "materialized":
                materialized.add(entry["relative_path"])
                info = wav_info(path)
                if any(info[k] != entry[k] for k in ("sample_rate", "channels", "bits_per_sample", "total_frames")):
                    raise ValueError("materialized PCM geometry differs")
            if type(entry["reference_rows"]) is not int or entry["reference_rows"] <= 0 or not re_hash(entry["file_id"]):
                raise ValueError("invalid staging file identity/reference count")
            db.execute("INSERT INTO files VALUES(?,?,?,?)", (entry["file_id"], entry["staging_relative_path"], entry["reference_rows"], entry["task"]))
            counts[entry["task"]] += 1
            task_bytes[entry["task"]] += stamp.st_size
            task_refs[entry["task"]] += entry["reference_rows"]
            total_bytes += stamp.st_size
            if progress_every and index % progress_every == 0:
                emit("VERIFY_AUDIO", checked_files=index, full_sha256=True)
        for row in read_jsonl(output / "audio_map.jsonl"):
            if digest(row["original_audio"]) != row["audio_id"]:
                raise ValueError("audio-map original identity differs")
            saved = db.execute("SELECT stage,task FROM files WHERE fid=?", (row["file_id"],)).fetchone()
            if saved is None or saved != (row["staging_relative_path"], row["task"]):
                raise ValueError("audio map has missing/changed staging file reference")
            db.execute("INSERT INTO maps(aid,fid,refs) VALUES(?,?,?)", (row["audio_id"], row["file_id"], row["reference_rows"]))
        rows, previous = 0, 0
        with (output / "train_audio.offsets.u64").open("rb") as offsets, (output / "train_audio.jsonl").open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    raise ValueError("partial training-audio mapping row")
                offset = offsets.read(8)
                if len(offset) != 8 or struct.unpack("<Q", offset)[0] != previous:
                    raise ValueError("training-audio offset mismatch")
                row = json.loads(line)
                saved = db.execute("SELECT m.fid,f.stage FROM maps m JOIN files f ON m.fid=f.fid WHERE aid=?", (row["audio_id"],)).fetchone()
                if row["row_index"] != rows or saved is None or saved != (row["file_id"], row["staging_relative_path"]):
                    raise ValueError("training-audio row identity/reference mismatch")
                db.execute("UPDATE maps SET seen=seen+1 WHERE aid=?", (row["audio_id"],))
                previous += len(line)
                rows += 1
            final = offsets.read(8)
            if len(final) != 8 or struct.unpack("<Q", final)[0] != previous or offsets.read(1):
                raise ValueError("final training-audio offset mismatch")
        if db.execute("SELECT COUNT(*) FROM maps WHERE seen!=refs").fetchone()[0]:
            raise ValueError("audio reference count differs from training mapping")
        for fid, expected in db.execute("SELECT fid,refs FROM files"):
            actual = db.execute("SELECT COALESCE(SUM(refs),0) FROM maps WHERE fid=?", (fid,)).fetchone()[0]
            if expected != actual:
                raise ValueError("staging-file reference count differs")
        if (total_bytes != manifest["summary"]["staging_total_bytes"] or rows != manifest["summary"]["training_rows"]
                or sum(counts.values()) != manifest["summary"]["staging_files"]
                or db.execute("SELECT COUNT(*) FROM maps").fetchone()[0] != manifest["summary"]["unique_audio_inputs"]):
            raise ValueError("summary byte/file/row totals differ")
        for task in TASKS:
            expected = manifest["summary"]["by_task"][task]
            if (counts[task], task_bytes[task], task_refs[task]) != (expected["files"], expected["bytes"], expected["training_rows"]):
                raise ValueError("per-task file/byte/reference totals differ")
    if (output / "swbd").exists():
        paths = set()
        for path in walk_files(output / "swbd"):
            regular(path)
            paths.add(path.relative_to(output).as_posix())
        if paths != materialized:
            raise ValueError("missing/unreferenced files in materialized SWBD directory")
    return manifest["summary"]


def materialize(input_dir, output_dir, *, workers=4, progress_every=50000):
    if workers <= 0 or progress_every <= 0:
        raise ValueError("workers and progress interval must be positive")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    reject_symlink(input_dir)
    reject_symlink(output_dir)
    input_dir, output_dir = input_dir.resolve(strict=True), output_dir.resolve()
    if input_dir == output_dir or input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("input and output must not overlap")
    emit("CHECK_SOURCE_MANIFEST", message="Verify sealed training plan and metadata hashes; no candidate-database scan")
    original, roots = load_source(input_dir)
    if any(Path(p).resolve() == output_dir or Path(p).resolve() in output_dir.parents or output_dir in Path(p).resolve().parents
           for p in roots.values()):
        raise ValueError("output overlaps original audio/metadata roots")
    binding = {"source_manifest_sha256": original["manifest_sha256"], "source_train_sha256": original["artifacts"]["train.jsonl"]["sha256"],
               "code": code_identity(), "policy": POLICY}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with exclusive_lock(output_dir.with_name(output_dir.name + ".lock")):
        state = {"format": FORMAT, "binding": binding}
        if output_dir.exists():
            if not (output_dir / ".state.json").is_file() or load_json(output_dir / ".state.json") != state:
                raise ValueError("output is unowned or belongs to another plan/code; use a new directory")
            if (output_dir / "manifest.json").exists():
                summary = _verify(output_dir, progress_every=progress_every)
                emit("STAGE1_AUDIO_READY", reused=True, output=str(output_dir), **summary)
                return summary
            emit("RESUME_AUDIO", message="Rebuild mappings; compare existing clips with original PCM byte ranges")
        else:
            output_dir.mkdir()
            atomic_json(output_dir / ".state.json", state)
        atomic_json(output_dir / "roots.json", {"emilia": roots["emilia"], "dailytalk": roots["dailytalk"], "materialized": "."})
        scratch = output_dir / ".work.sqlite"
        db = open_work(scratch)
        new_bytes, estimated_files = 0, 0
        try:
            for item in read_jsonl(input_dir / "audio_plan.jsonl"):
                audio, aid = item["audio"], item["audio_id"]
                if aid != digest(audio) or not re_hash(aid) or type(item["reference_rows"]) is not int or item["reference_rows"] <= 0:
                    raise ValueError("invalid original audio plan identity/reference count")
                source = audio["source"]
                relative_path(source["relative_path"])
                task = ROOT_TASK[source["root"]]
                if audio["kind"] not in ("pcm_segment", "whole_file") or (audio["kind"] == "pcm_segment") != (task == "swbd"):
                    raise ValueError("wrong audio kind for task")
                key = digest([source["root"], source["relative_path"]])
                db.execute("INSERT INTO plan VALUES(?,?,?,?,?,?)", (aid, task, audio["kind"], key, item["reference_rows"], canonical(item)))
                if task == "swbd":
                    nbytes = (audio["end_frame"] - audio["start_frame"]) * source["block_align"]
                    if nbytes <= 0:
                        raise ValueError("empty planned PCM segment")
                    new_bytes += 44 + nbytes + (nbytes & 1)
                    estimated_files += 1
            db.commit()
            count, refs = db.execute("SELECT COUNT(*),SUM(refs) FROM plan").fetchone()
            if count != original["summary"]["unique_audio_inputs"] or refs != original["summary"]["rows"]:
                raise ValueError("audio plan coverage differs from sealed training summary")
            existing_bytes, existing_files = 0, 0
            if (output_dir / "swbd").exists():
                for path in walk_files(output_dir / "swbd"):
                    stamp = regular(path)
                    if path.suffix == ".wav":
                        existing_bytes += stamp.st_size
                        existing_files += 1
            metadata_budget = 4 * original["artifacts"]["audio_plan.jsonl"]["bytes"] + original["artifacts"]["train.jsonl"]["bytes"] + 256 * 1024**2
            if shutil.disk_usage(output_dir).free < max(0, new_bytes - existing_bytes) + metadata_budget:
                raise RuntimeError("insufficient output space for PCM clips plus metadata margin")
            if hasattr(os, "statvfs"):
                fs = os.statvfs(output_dir)
                if fs.f_files and fs.f_favail < max(0, estimated_files - existing_files) + 1024:
                    raise RuntimeError("insufficient filesystem inodes for planned clips")
            emit("PCM_PLAN", clips=estimated_files, new_pcm_file_bytes=new_bytes,
                 metadata_and_working_space_budget=metadata_budget, unique_audio_inputs=count, training_rows=refs, workers=workers)
            processed, reused_clips = Counter(), 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for kind in ("pcm_segment", "whole_file"):
                    groups = iter(group_iterator(db, kind))
                    while True:
                        batch = list(islice(groups, workers * 4))
                        if not batch:
                            break
                        for results in pool.map(lambda group: process_group(output_dir, roots, group), batch):
                            clips, reused = add_result(db, results)
                            reused_clips += reused
                            old = processed[kind]
                            processed[kind] += len(results)
                            if old // progress_every != processed[kind] // progress_every:
                                emit("AUDIO_PROGRESS", kind=kind, checked_inputs=processed[kind], reused_pcm_clips=reused_clips)
                    db.commit()
                    emit("AUDIO_KIND_DONE", kind=kind, checked_inputs=processed[kind])
            names = ("audio_map.jsonl", "train_audio.jsonl", "train_audio.offsets.u64", "staging_files.jsonl")
            handles = {}
            actual_refs = Counter()
            try:
                for name in names:
                    path = output_dir / (name + ".partial")
                    reject_symlink(path)
                    handles[name] = path.open("wb")
                for (value,) in db.execute("SELECT record FROM mapping ORDER BY audio_id"):
                    write_row(handles["audio_map.jsonl"], json.loads(value))
                for (value,) in db.execute("SELECT record FROM files ORDER BY file_id"):
                    write_row(handles["staging_files.jsonl"], json.loads(value))
                rows = 0
                for index, row in enumerate(read_jsonl(input_dir / "train.jsonl")):
                    match = db.execute("SELECT m.record,p.record FROM mapping m JOIN plan p ON p.audio_id=m.audio_id WHERE m.audio_id=?", (row["audio_id"],)).fetchone()
                    if match is None or row["row_index"] != index:
                        raise ValueError("training row has no matching final audio")
                    mapping, plan = map(json.loads, match)
                    if plan["audio"] != row["audio"] or row["audio_id"] != digest(row["audio"]) or mapping["task"] != row["task"]:
                        raise ValueError("training audio differs from sealed audio plan")
                    actual_refs[row["audio_id"]] += 1
                    handles["train_audio.offsets.u64"].write(struct.pack("<Q", handles["train_audio.jsonl"].tell()))
                    write_row(handles["train_audio.jsonl"], {"row_index": index, "draw_id": row["draw_id"],
                              "candidate_key": row["candidate_key"], "audio_id": row["audio_id"],
                              "file_id": mapping["file_id"], "staging_relative_path": mapping["staging_relative_path"]})
                    rows += 1
                handles["train_audio.offsets.u64"].write(struct.pack("<Q", handles["train_audio.jsonl"].tell()))
                for handle in handles.values():
                    handle.flush()
                    os.fsync(handle.fileno())
            finally:
                for handle in handles.values():
                    handle.close()
            if rows != original["summary"]["rows"] or any(actual_refs[aid] != expected for aid, expected in db.execute("SELECT audio_id,refs FROM plan")):
                raise ValueError("training/audio reference accounting differs")
            if db.execute("SELECT COUNT(*) FROM mapping").fetchone()[0] != count:
                raise ValueError("not all planned audio inputs were materialized/mapped")
            summary = summarize(db, rows, original["summary"]["source_bytes_if_staged_before_swbd_cut"])
            for task in TASKS:
                if summary["by_task"][task]["training_rows"] != original["summary"]["task_rows"][task]:
                    raise ValueError("per-task training reference counts differ")
            summary["reused_pcm_clips"] = reused_clips
            summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
            # All output clip bytes and original whole files were SHA-verified
            # during processing. Recheck original manifest and metadata identity.
            check_artifacts(input_dir, original)
            if sealed_json(input_dir / "manifest.json")["manifest_sha256"] != original["manifest_sha256"] or code_identity() != binding["code"]:
                raise ValueError("training input or materialization code changed during execution")
            expected_clips = {json.loads(v)["relative_path"] for (v,) in db.execute("SELECT record FROM files WHERE task='swbd'")}
            if expected_clips:
                actual = {p.relative_to(output_dir).as_posix() for p in walk_files(output_dir / "swbd")}
                if actual != expected_clips:
                    raise ValueError("unexpected/missing/partial SWBD output files")
            for name in names:
                reject_symlink(output_dir / name)
                os.replace(output_dir / (name + ".partial"), output_dir / name)
        finally:
            db.close()
        regular(scratch)
        scratch.unlink()  # Only this run's exact scratch database, inside the owned output.
        atomic_json(output_dir / "summary.json", {"status": "PASS", "format": FORMAT, "summary": summary,
                    "binding": binding, "source_directory_hint": str(input_dir),
                    "verification": "each clip compared against exact original PCM range and read-back SHA; each reused whole file full SHA; all training/reference counts checked; no waveform decode"})
        manifest = {"format": FORMAT, "status": "PASS", "binding": binding, "summary": summary,
                    "artifacts": {name: source_identity(output_dir / name) for name in FILES}}
        manifest["manifest_sha256"] = digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        emit("STAGE1_AUDIO_READY", reused=False, output=str(output_dir), **summary)
        return summary


def re_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=HOME / "data/SamsoneSpeech/stage1_400k_v3")
    p.add_argument("--output-dir", type=Path, default=HOME / "data/SamsoneSpeech/stage1_audio_v1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--progress-every", type=int, default=50000)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--check-args", action="store_true")
    args = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.workers <= 0 or args.progress_every <= 0:
            raise ValueError("workers and progress interval must be positive")
        if args.check_args:
            emit("ARGS", input_dir=str(args.input_dir), output_dir=str(args.output_dir), workers=args.workers,
                 audio_decoding_performed=False, archives_created=False)
        elif args.verify_only:
            summary = verify(args.output_dir, progress_every=args.progress_every)
            emit("STAGE1_AUDIO_VERIFIED", **summary)
        else:
            materialize(args.input_dir, args.output_dir, workers=args.workers, progress_every=args.progress_every)
    except Exception as exc:
        emit("FAILED", error=f"{type(exc).__name__}: {exc}", output=str(args.output_dir))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
