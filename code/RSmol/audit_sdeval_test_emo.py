#!/usr/bin/env python3
"""Offline CPU audit of SD-Eval test-emo against the user's three mirrors.

Reads ROOT/{1,2,3,test-emo.json}. Writes reports only to a NEW output folder.
Never downloads, extracts TARs to disk, modifies inputs, loads models or calls APIs.
Python >=3.10; numpy, soundfile, pyarrow; ffmpeg and ffprobe for MEAD M4A.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

EXPECTED_ROWS = 1289
SOURCES = ("RAVDESS", "JL-Corpus", "MEAD")
MAX_SECONDS = 30.0
MAX_ENCODED_BYTES = 64 * 1024 * 1024


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def emit(event, **value):
    print(json.dumps({"event": event, **value}, ensure_ascii=False, allow_nan=False), flush=True)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=pairs)


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def stat_id(path):
    stat = path.stat()
    if not path.is_file() or stat.st_size <= 0:
        raise ValueError(f"missing/empty/nonregular input: {path}")
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def safe_parts(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"invalid POSIX path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or ":" in value:
        raise ValueError(f"unsafe POSIX path: {value!r}")
    return path.parts


def classify(row):
    parts = safe_parts(row["wav_path"])
    if parts[0] == "RAVDESS-Speech" and len(parts) == 3:
        stem = PurePosixPath(parts[-1]).stem
        fields = stem.split("-")
        if (len(fields) != 7 or not all(x.isdigit() for x in fields)
                or fields[:2] != ["03", "01"] or parts[1] != f"Actor_{fields[-1]}"
                or parts[-1] != stem + ".wav" or row["utt_id"] != stem):
            raise ValueError("RAVDESS recording ID/actor/speech identity differs")
        return "RAVDESS", parts[-1]
    if parts[0].lower() == "jl_corpus" and len(parts) == 2 and parts[-1].endswith(".wav"):
        return "JL-Corpus", PurePosixPath(parts[-1]).stem
    if (parts[:2] == ("MEAD", "MEAD_wav") and len(parts) == 7
            and parts[3] == "audio" and parts[-1].endswith(".wav")):
        actor = parts[2]
        if len(actor) != 4 or actor[0] not in "MW" or not actor[1:].isdigit():
            raise ValueError("MEAD actor identity differs")
        # Keep actor/emotion/intensity/clip identity; only source extension changes.
        member = str(PurePosixPath(*parts[3:]).with_suffix(".m4a"))
        return "MEAD", (actor, member)
    raise ValueError(f"unrecognized official wav_path: {row['wav_path']}")


def validate_metadata(rows, expected=EXPECTED_ROWS):
    if not isinstance(rows, list) or len(rows) != expected:
        raise ValueError(f"expected {expected} metadata rows, got {len(rows) if isinstance(rows, list) else type(rows).__name__}")
    ids, counts, records = set(), collections.Counter(), []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"metadata row {index} is not an object")
        for key in ("utt_id", "wav_path", "transcript", "info", "dataset_name"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"metadata row {index} missing {key}")
        if row["utt_id"] in ids or row["info"].casefold() not in {"sad", "angry", "fear", "disgust", "happy"}:
            raise ValueError(f"duplicate ID/invalid emotion at metadata row {index}")
        if not isinstance(row.get("target"), list) or len(row["target"]) != 5:
            raise ValueError(f"metadata row {index} requires five original references")
        if any(not isinstance(x, dict) or not isinstance(x.get("reply"), str) or not x["reply"].strip()
               for x in row["target"]):
            raise ValueError(f"metadata row {index} invalid reference reply")
        ids.add(row["utt_id"])
        source, key = classify(row)
        counts[source] += 1
        records.append({"row_index": index, "utt_id": row["utt_id"], "source": source,
                        "official_wav_path": row["wav_path"], "emotion": row["info"],
                        "metadata_record_sha256": digest_bytes(json.dumps(row, ensure_ascii=False,
                            sort_keys=True, separators=(",", ":")).encode()), "key": key})
    if set(counts) != set(SOURCES):
        raise ValueError(f"metadata must include all three corpora: {dict(counts)}")
    return records, counts


def inventory(folder):
    files, counts = [], collections.Counter()
    if not folder.is_dir():
        raise ValueError(f"source directory missing: {folder}")
    def fail(error):
        raise error
    for current, dirs, names in os.walk(folder, onerror=fail, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".cache", "__pycache__"})
        for name in sorted(names):
            path = Path(current) / name
            counts[path.suffix.lower() or "(none)"] += 1
            files.append(path)
    return files, dict(sorted(counts.items()))


def decode_encoded(encoded, scratch, np, sf, ffmpeg, ffprobe, timeout):
    if not encoded or len(encoded) > MAX_ENCODED_BYTES:
        raise ValueError("empty or unexpectedly large encoded audio")
    try:
        waveform, rate = sf.read(io.BytesIO(encoded), dtype="float32", always_2d=True)
        backend = "soundfile"
        subtype = sf.info(io.BytesIO(encoded)).subtype
    except Exception:
        # MP4/M4A needs a seekable input; scratch is under the new report folder.
        path = scratch / "current_audio.m4a"
        path.write_bytes(encoded)
        try:
            probe = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)],
                                   capture_output=True, check=True, timeout=timeout)
            streams = [x for x in json.loads(probe.stdout)["streams"] if x.get("codec_type") == "audio"]
            if len(streams) != 1:
                raise ValueError(f"expected one audio stream, got {len(streams)}")
            rate, channels = int(streams[0]["sample_rate"]), int(streams[0]["channels"])
            if not 1000 <= rate <= 384000 or not 1 <= channels <= 8:
                raise ValueError("unexpected sample rate/channels")
            duration = streams[0].get("duration")
            if duration is not None and (not math.isfinite(float(duration)) or float(duration) > 31):
                raise ValueError(f"M4A duration exceeds 30s admission: {duration}")
            # The 31s cap prevents corrupt files allocating unbounded output;
            # anything longer than 30s fails admission below, never passes cropped.
            result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-xerror",
                "-i", str(path), "-map", "0:a:0", "-vn", "-t", "31", "-f", "f32le",
                "-acodec", "pcm_f32le", "pipe:1"], capture_output=True, check=True, timeout=timeout)
            waveform = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, channels)
            backend, subtype = "ffmpeg_native_rate_no_normalization", streams[0].get("codec_name")
        finally:
            path.unlink(missing_ok=True)
    if waveform.ndim != 2 or not waveform.shape[0] or not 1 <= waveform.shape[1] <= 8:
        raise ValueError("empty/invalid decoded waveform")
    if not 1000 <= rate <= 384000 or not np.isfinite(waveform).all():
        raise ValueError("invalid sample rate or NaN/Inf in decoded waveform")
    seconds = waveform.shape[0] / rate
    if not 0 < seconds <= MAX_SECONDS:
        raise ValueError(f"decoded audio exceeds 30s input admission: {seconds:.9f}s; not cropped")
    pcm = np.asarray(waveform, dtype="<f4", order="C")
    return {"encoded_bytes": len(encoded), "encoded_sha256": digest_bytes(encoded),
            "sample_rate": rate, "channels": waveform.shape[1], "decoded_frames": waveform.shape[0],
            "duration_seconds": seconds, "decode_backend": backend, "encoding": subtype,
            "decoded_float32_sha256": digest_bytes(pcm.tobytes()),
            "peak_abs": float(np.abs(waveform).max()),
            "rms": float(np.sqrt(np.mean(waveform.astype("float64") ** 2))),
            "all_zero": bool(not np.any(waveform)), "finite": True}


def run_audit(root, metadata, out, *, expected=EXPECTED_ROWS, ffmpeg="ffmpeg", ffprobe="ffprobe", timeout=90,
              expected_sha256=None):
    started = time.monotonic()
    root, metadata = root.resolve(strict=True), metadata.resolve(strict=True)
    out = out.resolve()
    sources = [(root / x).resolve() for x in ("1", "2", "3")]
    if out == root or any(out == p or p in out.parents or out in p.parents for p in sources):
        raise ValueError("report output must not overlap source directories or contain the source root")
    if out.exists():
        raise ValueError(f"output must be a new directory: {out}")
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "FAILED", "audit_format": 1, "scope": "offline_CPU_selected_test_emo_audio_admission",
        "root": str(root), "metadata": str(metadata), "output_dir": str(out),
        "script_sha256": digest_bytes(Path(__file__).read_bytes()), "expected_rows": expected,
        "model_loaded": False, "network_used": False, "source_modified": False,
        "permanent_audio_materialized": False, "sample_equivalence_to_original_release": "NOT_PROVEN",
        "notes": ["Mirrors are matched to the supplied SD-Eval metadata; corpus byte equivalence is not claimed.",
                  "Decoded SHA depends on recorded decoder version; no audio resampling, normalization, or denoising.",
                  "Container stat checks plus selected encoded audio SHA; TARs are not fully content-hashed."]}
    records, containers, errors = [], {}, []
    outputs = {}
    def track(path):
        if str(path) not in containers:
            containers[str(path)] = stat_id(path)
    def failure(record, message):
        item = {"row_index": record["row_index"], "utt_id": record["utt_id"],
                "source": record["source"], "error": message}
        errors.append(item)
        outputs[record["row_index"]] = {**{k: v for k, v in record.items() if k != "key"},
                                         "status": "FAIL", "error": message}
    try:
        track(metadata)
        raw = metadata.read_bytes()
        actual_sha = digest_bytes(raw)
        if expected_sha256 and actual_sha != expected_sha256.lower():
            raise ValueError("metadata SHA256 differs from explicitly expected SHA256")
        records, counts = validate_metadata(read_json(metadata), expected)
        report.update(metadata_sha256=actual_sha, metadata_rows=len(records), expected_by_source=dict(counts),
                      metadata_origin_verified=bool(expected_sha256))
        inventories = [inventory(p) for p in sources]
        report["source_file_counts"] = {str(i+1): v[1] for i, v in enumerate(inventories)}
        emit("METADATA_AND_INVENTORY", rows=len(records), expected_by_source=dict(counts),
             metadata_sha256=actual_sha, source_file_counts=report["source_file_counts"])
        import numpy as np
        import soundfile as sf
        import pyarrow as pa
        import pyarrow.parquet as pq
        for command in (ffmpeg, ffprobe):
            if not shutil.which(command):
                raise RuntimeError(f"required decoder executable unavailable: {command}; no installation performed")
        report["dependencies"] = {"python": sys.version, "numpy": np.__version__, "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__, "pyarrow": pa.__version__}
        for name, command in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
            version = subprocess.run([command, "-version"], capture_output=True, check=True, timeout=20)
            report["dependencies"][name] = version.stdout.decode(errors="replace").splitlines()[0]
        with tempfile.TemporaryDirectory(prefix="decode-", dir=out) as scratch_name:
            scratch = Path(scratch_name)
            def accept(record, encoded, locator, **extra):
                try:
                    info = decode_encoded(encoded, scratch, np, sf, ffmpeg, ffprobe, timeout)
                    if info["all_zero"]:
                        raise ValueError("entire waveform is zero")
                    outputs[record["row_index"]] = {**{k: v for k, v in record.items() if k != "key"},
                        "status": "PASS", "locator": locator, "audio": info, **extra}
                except Exception as exc:
                    failure(record, f"decode/admission: {type(exc).__name__}: {str(exc)[:1200]}")
                if len(outputs) % 100 == 0:
                    emit("PROGRESS", completed=len(outputs), required=len(records), errors=len(errors))
            # RAVDESS uses exact complete recording filenames, ignoring mirror splits.
            rav_index = collections.defaultdict(list)
            for path in inventories[0][0]:
                if path.suffix.lower() == ".wav":
                    rav_index[path.name].append(path)
            for record in (x for x in records if x["source"] == "RAVDESS"):
                choices = rav_index[record["key"]]
                if len(choices) != 1:
                    failure(record, f"expected one exact RAVDESS filename, found {len(choices)}")
                    continue
                path = choices[0]
                try:
                    track(path)
                    accept(record, path.read_bytes(), {"kind": "file", "path": str(path)})
                except Exception as exc:
                    failure(record, f"read: {type(exc).__name__}: {exc}")
            emit("SOURCE_DONE", source="RAVDESS", completed=len(outputs), errors=len(errors))
            # JL-Corpus: preserve the encoded bytes; no HF automatic decoding/resampling.
            wanted = collections.defaultdict(list)
            for record in (x for x in records if x["source"] == "JL-Corpus"):
                wanted[record["key"]].append(record)
            seen = collections.Counter()
            parquet_files = sorted(p for p in inventories[1][0] if p.suffix.lower() == ".parquet")
            for path in parquet_files:
                track(path)
                pf = pq.ParquetFile(path)
                if not {"index", "audio"} <= set(pf.schema_arrow.names):
                    raise ValueError(f"JL Parquet missing index/audio columns: {path}")
                columns = [x for x in ("index", "audio", "audio_len") if x in pf.schema_arrow.names]
                offset = 0
                for batch in pf.iter_batches(batch_size=16, columns=columns):
                    for item in batch.to_pylist():
                        index = item["index"]
                        if index in wanted:
                            seen[index] += 1
                            for record in wanted[index]:
                                if seen[index] > 1:
                                    failure(record, "duplicate exact JL index across Parquet rows")
                                    continue
                                audio = item["audio"]
                                data = audio.get("bytes") if isinstance(audio, dict) else None
                                if not isinstance(data, bytes) or not data:
                                    failure(record, "JL audio.bytes missing/empty; no path fallback")
                                    continue
                                # Stored audio_len is supplementary; decoded frames are authoritative.
                                length = item.get("audio_len")
                                length = float(length) if isinstance(length, (float, int)) and math.isfinite(length) else None
                                accept(record, data, {"kind": "parquet_bytes", "path": str(path),
                                    "row": offset, "index": index}, mirror_audio_len_seconds=length)
                        offset += 1
            for index, required in wanted.items():
                if not seen[index]:
                    for record in required:
                        failure(record, "exact JL index missing from all Parquet files")
            report["jl_total_parquet_files"] = len(parquet_files)
            emit("SOURCE_DONE", source="JL-Corpus", completed=len(outputs), errors=len(errors))
            # MEAD: scan only required actor audio.tar; never extract a TAR path.
            archives = collections.defaultdict(list)
            for path in inventories[2][0]:
                if path.name == "audio.tar":
                    archives[path.parent.name].append(path)
            actors = collections.defaultdict(list)
            for record in (x for x in records if x["source"] == "MEAD"):
                actors[record["key"][0]].append(record)
            for actor, required in sorted(actors.items()):
                choices = archives[actor]
                if len(choices) != 1:
                    for record in required:
                        failure(record, f"expected one {actor}/audio.tar, found {len(choices)}")
                    continue
                path = choices[0]
                try:
                    track(path)
                    with tarfile.open(path, "r:*") as archive:
                        members = collections.defaultdict(list)
                        targets = {x["key"][1] for x in required}
                        for member in archive:
                            parts = safe_parts(member.name)
                            normalized = str(PurePosixPath(*parts))
                            if normalized in targets:
                                members[normalized].append(member)
                        for record in required:
                            matches = members[record["key"][1]]
                            if len(matches) != 1 or not matches[0].isfile():
                                failure(record, "exact MEAD actor/emotion/level/clip member missing, duplicate or nonregular")
                                continue
                            member = matches[0]
                            if not 0 < member.size <= MAX_ENCODED_BYTES:
                                failure(record, "invalid MEAD encoded member size")
                                continue
                            with archive.extractfile(member) as stream:
                                encoded = stream.read(MAX_ENCODED_BYTES + 1)
                            if len(encoded) != member.size:
                                failure(record, "incomplete MEAD TAR member read")
                                continue
                            accept(record, encoded, {"kind": "tar_member", "path": str(path),
                                "actor": actor, "member": member.name, "offset_data": member.offset_data})
                except Exception as exc:
                    for record in required:
                        failure(record, f"archive read: {type(exc).__name__}: {str(exc)[:1000]}")
            emit("SOURCE_DONE", source="MEAD", completed=len(outputs), errors=len(errors))
        changed = [path for path, identity in containers.items() if stat_id(Path(path)) != identity]
        if changed:
            raise ValueError(f"source stat changed during audit: {changed[:10]}")
        if len(outputs) != len(records):
            raise ValueError("internal audit coverage differs from metadata")
        report["passed_by_source"] = dict(collections.Counter(x["source"] for x in outputs.values() if x["status"] == "PASS"))
        report["failed_by_source"] = dict(collections.Counter(x["source"] for x in outputs.values() if x["status"] != "PASS"))
        good = [x["audio"] for x in outputs.values() if x["status"] == "PASS"]
        report["audio_summary"] = {"sample_rates": dict(collections.Counter(str(x["sample_rate"]) for x in good)),
            "channels": dict(collections.Counter(str(x["channels"]) for x in good)),
            "duration_min": min((x["duration_seconds"] for x in good), default=None),
            "duration_max": max((x["duration_seconds"] for x in good), default=None),
            "decoded_seconds_total": sum(x["duration_seconds"] for x in good)}
        report["status"] = "AUDIT_READY" if not errors else "REVIEW_REQUIRED"
        report["next_action"] = ("prepare selected persistent WAV/FLAC mapping; MEAD conversion still required before model inference"
                                 if not errors else "resolve reported missing/ambiguous/invalid audio; do not start GPU generation")
    except Exception as exc:
        report["fatal_error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
    finally:
        report.update(rows_checked=len(outputs), rows_passed=sum(x["status"] == "PASS" for x in outputs.values()),
            error_count=len(errors), errors=errors[:30], elapsed_seconds=round(time.monotonic()-started, 3))
        report["input_files_stat"] = containers
        records_path = out / "records.jsonl"
        with records_path.open("x", encoding="utf-8", newline="\n") as stream:
            for index in sorted(outputs):
                stream.write(json.dumps(outputs[index], ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        report["records_sha256"] = digest_bytes(records_path.read_bytes())
        with (out / "issues.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for item in errors:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        atomic_json(out / "summary.json", report)
        emit("FINAL", **{k: v for k, v in report.items() if k not in {"input_files_stat", "dependencies", "notes"}})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval"))
    parser.add_argument("--metadata", type=Path, help="default: ROOT/test-emo.json")
    parser.add_argument("--output-dir", type=Path, help="must be NEW; default under ROOT/audit_reports/")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--decode-timeout", type=int, default=90)
    parser.add_argument("--expected-metadata-sha256", help="optional independently verified official metadata SHA256")
    args = parser.parse_args(argv)
    if args.decode_timeout <= 0:
        parser.error("decode-timeout must be positive")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir or args.root / "audit_reports" / ("test_emo_" + stamp)
    try:
        result = run_audit(args.root, args.metadata or args.root / "test-emo.json", output,
            ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, timeout=args.decode_timeout,
            expected_sha256=args.expected_metadata_sha256)
        return 0 if result["status"] == "AUDIT_READY" else 2
    except Exception as exc:
        emit("SETUP_FAILED", error=f"{type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
