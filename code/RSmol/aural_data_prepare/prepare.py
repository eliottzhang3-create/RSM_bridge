"""Export embedded FLAC bytes without decoding, filtering, or text normalization.

Only the standard library and PyArrow are needed. Run this file directly from
the repository root; neither the existing training packages nor ML libraries
are imported. A valid manifest.json is the completion marker, written last.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import stat
import sys
import time


FORMAT = "aural_embedded_flac_assets_v1"
BASE = Path("/hpc_stor03/sjtu_home/jinwei.zhang/data")
TEXT_FIELDS = ("id", "instruction", "transcript", "reasoning", "response", "language", "source")
DATASETS = ("EmotionCOT", "HumanSpeech_en", "LIME")
EXPECTED = {
    "EmotionCOT": {"files": 5, "rows": 17840, "bytes": 1303346865,
                   "inventory_sha256": "7038cd8c7534fcb355fb43566fda5c88bc21aa7302fdd149985b025c56a62de2"},
    "HumanSpeech_en": {"files": 18, "rows": 27007, "bytes": 2525459336,
                       "inventory_sha256": "f7381bd6b549b01ddb27b0f28b40062169c45c6ef82afe1a644964b645a0fe74"},
    "LIME": {"files": 49, "rows": 120549, "bytes": 9719267649,
             "inventory_sha256": "a97721662398ae82e15866dc982a509e24e79b33306b0f8727b673d50461b9d7"},
}
ARTIFACTS = (".prepare_state.json", "source_inventory.json", "metadata.jsonl",
             "audio_manifest.jsonl", "audit_report.json")
HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file (symlinks are not accepted): {path}")
    return info


def file_sha256(path):
    before = regular(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    after = regular(path)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"file changed while hashing: {path}")
    return h.hexdigest()


def reject_symlink(path):
    if path.is_symlink():
        raise ValueError(f"symlink is not accepted: {path}")


def atomic_json(path, value):
    reject_symlink(path)
    temporary = path.with_name(path.name + ".partial")
    reject_symlink(temporary)
    with temporary.open("wb") as stream:
        stream.write((canonical(value) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path):
    regular(path)
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys)


def read_jsonl(path):
    regular(path)
    with path.open(encoding="utf-8", newline="") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith("\n") or not line.strip():
                raise ValueError(f"incomplete or empty JSONL line: {path}:{number}")
            value = json.loads(line, object_pairs_hook=no_duplicate_keys)
            if not isinstance(value, dict):
                raise ValueError(f"non-object JSONL line: {path}:{number}")
            yield value


@contextmanager
def exclusive_lock(path):
    """Kernel lock; process exit releases it. The small sidecar is retained."""
    reject_symlink(path)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        locked = False
        try:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                raise RuntimeError(f"another preparation/verification owns {path}") from exc
            yield
        finally:
            if locked:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_UN)


def walk_files(root):
    reject_symlink(root)
    if not root.is_dir():
        raise ValueError(f"missing directory: {root}")

    def failed(error):
        raise error

    for folder, dirs, names in os.walk(root, followlinks=False, onerror=failed):
        for name in dirs:
            reject_symlink(Path(folder) / name)
        for name in names:
            yield Path(folder) / name


def inventory_digest(entries):
    h = hashlib.sha256()
    for item in sorted(entries, key=lambda x: Path(x["parquet"]).name):
        h.update(f"{Path(item['parquet']).name}\t{item['bytes']}\t{item['sha256']}\n".encode("utf-8"))
    return h.hexdigest()


def scan_sources(source_root, expected, *, announce=True):
    import pyarrow as pa
    import pyarrow.parquet as pq

    wanted_schema = pa.schema([
        ("id", pa.string()), ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        *[(name, pa.string()) for name in TEXT_FIELDS[1:]],
    ])
    if set(expected) != set(DATASETS):
        raise ValueError("exactly EmotionCOT, HumanSpeech_en and LIME are required")
    result = {}
    for name in DATASETS:
        root = source_root / name
        files = sorted((p for p in walk_files(root) if p.suffix == ".parquet"), key=lambda p: p.name)
        if not files or len({p.name for p in files}) != len(files) or len({p.parent for p in files}) != 1:
            raise ValueError(f"{name}: require one Parquet directory and unique filenames")
        if announce:
            emit("CHECK_SOURCE", dataset=name, files=len(files))
        entries = []
        for p in files:
            before = regular(p)
            sha = file_sha256(p)
            with pq.ParquetFile(p) as parquet:
                schema = parquet.schema_arrow
                if not schema.equals(wanted_schema, check_metadata=False):
                    raise ValueError(f"unexpected eight-column schema: {p}")
                rows = parquet.metadata.num_rows
                schema_metadata = [[base64.b64encode(k).decode("ascii"), base64.b64encode(v).decode("ascii")]
                                   for k, v in sorted((schema.metadata or {}).items())]
            after = regular(p)
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"source changed during inventory: {p}")
            entries.append({"parquet": p.relative_to(source_root).as_posix(), "bytes": before.st_size,
                            "rows": rows, "sha256": sha, "schema_metadata_base64": schema_metadata})
        actual = {"files": len(entries), "rows": sum(x["rows"] for x in entries),
                  "bytes": sum(x["bytes"] for x in entries), "inventory_sha256": inventory_digest(entries)}
        if actual != expected[name]:
            raise ValueError(f"{name}: source differs from audited snapshot; expected={expected[name]}, actual={actual}")
        result[name] = {**actual, "parquet_dir": files[0].parent.relative_to(source_root).as_posix(),
                        "entries": entries}
    return result


def flac_header(data):
    if (len(data) < 42 or data[:4] != b"fLaC" or data[4] & 127 != 0
            or int.from_bytes(data[5:8], "big") != 34):
        raise ValueError("missing/invalid FLAC STREAMINFO header")
    value = int.from_bytes(data[18:26], "big")
    rate, channels = value >> 44, ((value >> 41) & 7) + 1
    bits, samples = ((value >> 36) & 31) + 1, value & ((1 << 36) - 1)
    if rate != 16000 or channels != 1 or bits != 16 or samples <= 0:
        raise ValueError(f"unexpected FLAC header: rate={rate}, channels={channels}, bits={bits}, samples={samples}")
    return {"sample_rate": rate, "channels": channels, "bits_per_sample": bits,
            "total_samples": samples, "duration_seconds": samples / rate}


def audio_path(sha):
    if not isinstance(sha, str) or not HASH_RE.fullmatch(sha):
        raise ValueError("invalid audio SHA-256")
    return f"audio/{sha[:2]}/{sha}.flac"


def validate_text(row):
    for name in TEXT_FIELDS:
        if not isinstance(row[name], str):
            raise ValueError(f"non-string field {name}: {row.get('id')}")
    for name in ("id", "reasoning", "response", "source"):
        if not row[name].strip():
            raise ValueError(f"empty required field {name}: {row.get('id')}")
    if row["language"] != "en":
        raise ValueError(f"non-English language field: {row['id']}")


def metadata_digest(row):
    return digest({**{name: row[name] for name in TEXT_FIELDS}, "audio_path": row["origin"]["audio_path"]})


def save_audio(root, data, sha, header):
    relative = audio_path(sha)
    path = root / relative
    for parent in (root / "audio", path.parent):
        reject_symlink(parent)
        parent.mkdir(exist_ok=True)
    if path.exists() or path.is_symlink():
        if regular(path).st_size != len(data) or file_sha256(path) != sha:
            raise ValueError(f"previously exported audio is corrupt; not overwritten: {path}")
    else:
        temporary = path.with_suffix(".flac.partial")
        reject_symlink(temporary)
        if temporary.exists():
            regular(temporary)
        with temporary.open("wb") as stream:
            stream.write(data)
        if regular(temporary).st_size != len(data) or file_sha256(temporary) != sha:
            raise ValueError(f"exported audio differs from embedded bytes: {temporary}")
        os.replace(temporary, path)
    return {"path": relative, "sha256": sha, "bytes": len(data), **header}


def expected_origins(inventory):
    for name in DATASETS:
        for item in inventory[name]["entries"]:
            for index in range(item["rows"]):
                yield name, item["parquet"], index


def verify_content(root, inventory, *, progress_every=50000):
    """Read every exported byte; verify exact row coverage and all references."""
    audios = {}
    audio_bytes = 0
    for entry in read_jsonl(root / "audio_manifest.jsonl"):
        sha = entry["sha256"]
        if entry["path"] != audio_path(sha) or sha in audios:
            raise ValueError("duplicate or invalid audio inventory entry")
        path = root / entry["path"]
        for parent in (root / "audio", path.parent):
            reject_symlink(parent)
        size = regular(path).st_size
        if size != entry["bytes"] or file_sha256(path) != sha:
            raise ValueError(f"exported audio size/SHA mismatch: {path}")
        with path.open("rb") as stream:
            header = flac_header(stream.read(42))
        if any(entry.get(k) != v for k, v in header.items()):
            raise ValueError(f"exported header differs from inventory: {path}")
        if type(entry["reference_rows"]) is not int or entry["reference_rows"] <= 0:
            raise ValueError("invalid audio reference count")
        audios[sha] = entry
        audio_bytes += size
        if progress_every and len(audios) % progress_every == 0:
            emit("VERIFY_AUDIO", files=len(audios))
    actual_paths = set()
    for path in walk_files(root / "audio"):
        regular(path)
        relative = path.relative_to(root).as_posix()
        if relative != audio_path(path.stem) or path.stem not in audios:
            raise ValueError(f"unreferenced or unexpected audio file: {path}")
        actual_paths.add(relative)
    if len(actual_paths) != len(audios):
        raise ValueError("audio directory coverage differs from inventory")

    references, ids = Counter(), set()
    sources = {name: Counter() for name in DATASETS}
    counts, languages = Counter(), Counter()
    cjk_rows, cjk_examples = 0, []
    encoded_bytes_by_rows, seconds_by_rows = 0, 0.0
    for row, origin in zip_longest(read_jsonl(root / "metadata.jsonl"), expected_origins(inventory)):
        if row is None or origin is None:
            raise ValueError("metadata row count differs from Parquet footer coverage")
        name, parquet, index = origin
        if (row["dataset"], row["origin"]["parquet"], row["origin"]["row"]) != origin:
            raise ValueError(f"metadata origin/order mismatch: expected {origin}")
        validate_text(row)
        if row["sample_key"] != name + ":" + row["id"] or row["sample_key"] in ids:
            raise ValueError(f"duplicate/invalid sample identity: {row.get('sample_key')}")
        if row["original_metadata_sha256"] != metadata_digest(row):
            raise ValueError(f"metadata text/origin checksum mismatch: {row['sample_key']}")
        audio = row["audio"]
        saved = audios.get(audio["sha256"])
        if saved is None or audio != {k: v for k, v in saved.items() if k != "reference_rows"}:
            raise ValueError(f"metadata audio reference differs: {row['sample_key']}")
        ids.add(row["sample_key"])
        references[audio["sha256"]] += 1
        counts[name] += 1
        sources[name][row["source"]] += 1
        languages[row["language"]] += 1
        encoded_bytes_by_rows += audio["bytes"]
        seconds_by_rows += audio["duration_seconds"]
        if CJK_RE.search(row["response"]):
            cjk_rows += 1
            if len(cjk_examples) < 20:
                cjk_examples.append(row["sample_key"])
    if any(references[sha] != entry["reference_rows"] for sha, entry in audios.items()):
        raise ValueError("unreferenced audio or incorrect reference count")
    rows = sum(counts.values())
    return {"rows": rows, "dataset_rows": dict(counts), "source_counts": {k: dict(v) for k, v in sources.items()},
            "language_counts": dict(languages), "unique_audio_files": len(audios),
            "duplicate_audio_reference_rows": rows - len(audios), "unique_audio_bytes": audio_bytes,
            "encoded_audio_bytes_by_rows": encoded_bytes_by_rows,
            "hours_by_rows": round(seconds_by_rows / 3600, 6),
            "cjk_response_rows_preserved": cjk_rows, "cjk_response_examples": cjk_examples}


def verify_dataset(output_dir, *, progress_every=50000):
    root = Path(output_dir)
    reject_symlink(root)
    root = root.resolve(strict=True)
    manifest = load_json(root / "manifest.json")
    seal = manifest.pop("manifest_sha256", None)
    if manifest.get("format") != FORMAT or manifest.get("status") != "PASS" or digest(manifest) != seal:
        raise ValueError("invalid/incomplete dataset completion manifest")
    if set(manifest["artifacts"]) != set(ARTIFACTS):
        raise ValueError("unexpected manifest artifact inventory")
    for name, item in manifest["artifacts"].items():
        path = root / name
        if regular(path).st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError(f"changed metadata artifact: {path}")
    source = load_json(root / "source_inventory.json")
    state = load_json(root / ".prepare_state.json")
    if source["format"] != FORMAT or digest(source) != state["source_inventory_sha256"]:
        raise ValueError("source inventory/state binding mismatch")
    if state["code_sha256"] != manifest["preparation_code_sha256"]:
        raise ValueError("preparation source identity differs")
    result = verify_content(root, source["datasets"], progress_every=progress_every)
    if result != manifest["summary"] or result != load_json(root / "audit_report.json")["summary"]:
        raise ValueError("export verification summary differs from completion report")
    return result


def prepare(source_root, output_dir, *, expected=None, batch_size=64, progress_every=50000):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if type(batch_size) is not int or batch_size <= 0 or progress_every < 0:
        raise ValueError("batch-size must be positive; progress-every must be nonnegative")
    source_root = Path(source_root)
    output_dir = Path(output_dir)
    reject_symlink(source_root)
    reject_symlink(output_dir)
    source_root, output_dir = source_root.resolve(strict=True), output_dir.resolve()
    if source_root == output_dir or source_root in output_dir.parents or output_dir in source_root.parents:
        raise ValueError("output and original source directories must not overlap")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED if expected is None else expected
    started, code = time.monotonic(), code_sha256()
    with exclusive_lock(output_dir.with_name(output_dir.name + ".lock")):
        datasets = scan_sources(source_root, expected)
        source = {"format": FORMAT, "expected": expected, "datasets": datasets}
        state = {"format": FORMAT, "code_sha256": code, "source_inventory_sha256": digest(source)}
        if output_dir.exists():
            if (not output_dir.is_dir() or not (output_dir / ".prepare_state.json").is_file()
                    or load_json(output_dir / ".prepare_state.json") != state):
                raise ValueError("output is unowned or belongs to another input/code snapshot; use a new directory")
            if (output_dir / "manifest.json").exists():
                summary = verify_dataset(output_dir, progress_every=progress_every)
                emit("AURAL_AUDIO_READY", reused=True, **summary)
                return summary
            emit("RESUME", message="Rebuild metadata; hash-check and reuse complete audio files")
        else:
            output_dir.mkdir()
            atomic_json(output_dir / ".prepare_state.json", state)
        atomic_json(output_dir / "source_inventory.json", source)

        import pyarrow.parquet as pq
        audio_entries, sample_keys = {}, set()
        count = 0
        temporary = output_dir / "metadata.jsonl.partial"
        reject_symlink(temporary)
        with temporary.open("wb") as metadata:
            for name in DATASETS:
                dataset_rows = 0
                for item in datasets[name]["entries"]:
                    p = source_root / item["parquet"]
                    row_index = 0
                    with pq.ParquetFile(p) as parquet:
                        for batch in parquet.iter_batches(batch_size=batch_size):
                            for original in batch.to_pylist():
                                validate_text(original)
                                key = name + ":" + original["id"]
                                if key in sample_keys:
                                    raise ValueError(f"duplicate sample identity: {key}")
                                sample_keys.add(key)
                                audio = original["audio"]
                                if not isinstance(audio, dict) or not isinstance(audio.get("bytes"), bytes) or not audio["bytes"]:
                                    raise ValueError(f"missing embedded audio bytes: {key}")
                                if audio.get("path") is not None and not isinstance(audio["path"], str):
                                    raise ValueError(f"invalid original audio.path: {key}")
                                data = audio["bytes"]
                                try:
                                    header = flac_header(data)
                                except ValueError as exc:
                                    raise ValueError(f"{key} at {item['parquet']}:{row_index}: {exc}") from exc
                                sha = hashlib.sha256(data).hexdigest()
                                if sha not in audio_entries:
                                    audio_entries[sha] = {**save_audio(output_dir, data, sha, header), "reference_rows": 0}
                                entry = audio_entries[sha]
                                entry["reference_rows"] += 1
                                row = {**{k: original[k] for k in TEXT_FIELDS}, "dataset": name, "sample_key": key,
                                       "audio": {k: v for k, v in entry.items() if k != "reference_rows"},
                                       "origin": {"parquet": item["parquet"], "row": row_index, "audio_path": audio.get("path")}}
                                row["original_metadata_sha256"] = metadata_digest(row)
                                metadata.write((canonical(row) + "\n").encode("utf-8"))
                                row_index += 1
                                count += 1
                                dataset_rows += 1
                                if progress_every and count % progress_every == 0:
                                    emit("EXPORT_PROGRESS", rows=count, unique_audio=len(audio_entries))
                    if row_index != item["rows"]:
                        raise ValueError(f"Parquet footer/read row mismatch: {p}")
                emit("DATASET_EXPORTED", dataset=name, rows=dataset_rows)
            metadata.flush()
            os.fsync(metadata.fileno())
        reject_symlink(output_dir / "metadata.jsonl")
        os.replace(temporary, output_dir / "metadata.jsonl")

        temporary = output_dir / "audio_manifest.jsonl.partial"
        reject_symlink(temporary)
        with temporary.open("wb") as stream:
            for sha in sorted(audio_entries):
                stream.write((canonical(audio_entries[sha]) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        reject_symlink(output_dir / "audio_manifest.jsonl")
        os.replace(temporary, output_dir / "audio_manifest.jsonl")
        del audio_entries, sample_keys

        emit("VERIFY_EXPORT", message="Read all output audio bytes and verify metadata coverage")
        summary = verify_content(output_dir, datasets, progress_every=progress_every)
        emit("RECHECK_SOURCE", message="Rehash original Parquet files before completion")
        if scan_sources(source_root, expected, announce=False) != datasets or code_sha256() != code:
            raise ValueError("source data or preparation code changed during export")
        report = {"format": FORMAT, "status": "PASS", "summary": summary,
                  "created_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": round(time.monotonic() - started, 3),
                  "audio_decoding_performed": False, "text_normalization_performed": False,
                  "sample_filtering_performed": False, "archives_created": False,
                  "gpu_used": False, "all_original_parquet_sha256_rechecked": True,
                  "training_preprocessing_status": "NOT_APPLIED",
                  "decode_status": "NOT_CHECKED; FLAC STREAMINFO header and encoded bytes verified"}
        atomic_json(output_dir / "audit_report.json", report)
        manifest = {"format": FORMAT, "status": "PASS", "preparation_code_sha256": code, "summary": summary,
                    "artifacts": {name: {"bytes": regular(output_dir / name).st_size,
                                         "sha256": file_sha256(output_dir / name)} for name in ARTIFACTS}}
        manifest["manifest_sha256"] = digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        emit("AURAL_AUDIO_READY", reused=False, output=str(output_dir), **summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=BASE / "AURAL")
    parser.add_argument("--output-dir", type=Path, default=BASE / "AURAL_prepared/v1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=50000)
    parser.add_argument("--verify-only", action="store_true", help="read-only verification; original Parquet not required")
    parser.add_argument("--check-args", action="store_true", help="print arguments without reading inputs or writing outputs")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.check_args:
            emit("ARGS", source_root=str(args.source_root), output_dir=str(args.output_dir),
                 batch_size=args.batch_size, verify_only=args.verify_only,
                 audio_decoding_performed=False, archives_created=False)
        elif args.verify_only:
            summary = verify_dataset(args.output_dir, progress_every=args.progress_every)
            emit("AURAL_AUDIO_VERIFIED", **summary)
        else:
            prepare(args.source_root, args.output_dir, batch_size=args.batch_size, progress_every=args.progress_every)
    except Exception as exc:
        emit("FAILED", error=f"{type(exc).__name__}: {exc}", output=str(args.output_dir),
             message="No inputs deleted or changed. No completion marker is created for an incomplete export.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
