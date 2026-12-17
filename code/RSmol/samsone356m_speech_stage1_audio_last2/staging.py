"""Job-owned copy of unique individual audio files, SHA verified before train."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import time

from aural_data_prepare.prepare import read_jsonl, regular, reject_symlink, walk_files
from samsone_speech_stage1_audio.materialize import relative_path
from .contract import write_json


def validate_root(root):
    root = Path(root)
    if not root.is_absolute() or not root.name.startswith("samsone_speech356m_audio_last2_") or root.resolve() != root:
        raise ValueError("expected absolute owned samsone_speech356m_audio_last2_<job-token> staging root")
    for parent in (root, *root.parents):
        reject_symlink(parent)
    return root


def cleanup(root, token):
    root = validate_root(root)
    if not root.exists():
        return
    expected = {"root": str(root), "token": token}
    if json.loads((root / ".owner.json").read_text()) != expected:
        raise ValueError("staging ownership differs; refusing cleanup")
    # Verify the resolved target/ownership and refuse nested symlinks before
    # recursively removing only this exact job-created root.
    for path in walk_files(root):
        regular(path)
    shutil.rmtree(root)


def remaining_memory():
    for limit, usage in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            value = Path(limit).read_text().strip()
            if value != "max":
                return max(0, int(value) - int(Path(usage).read_text()))
        except (OSError, ValueError):
            pass
    return None


def capacity_required(encoded_bytes, files, block_size):
    return encoded_bytes + files * max(0, block_size - 1) + 1024**3


def stage(index_dir, root, token, workers=4):
    if workers <= 0:
        raise ValueError("stage workers must be positive")
    from .data import verify_index
    seal = verify_index(index_dir)
    root = validate_root(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()  # Never reuse an unverified previous job directory.
    write_json(root / ".owner.json", {"root": str(root), "token": token})
    fs = os.statvfs(root) if hasattr(os, "statvfs") else None
    block = fs.f_frsize if fs else 4096
    required = capacity_required(seal["staging_total_bytes"], seal["staging_files"], block)
    if shutil.disk_usage(root).free < required:
        raise RuntimeError(f"insufficient staging filesystem space: required={required}")
    if fs and fs.f_files and fs.f_favail < seal["staging_files"] + 2048:
        raise RuntimeError("insufficient staging inodes")
    # /dev/shm consumes the same cgroup memory as the model/data workers.
    memory = remaining_memory()
    if Path("/dev/shm") in root.parents and memory is not None and required + 32 * 1024**3 > memory:
        raise RuntimeError(f"insufficient tmpfs/cgroup capacity: files_budget={required}, training_reserve=32GiB, available={memory}")
    start = time.monotonic()
    print(json.dumps({"event": "STAGING_START", "files": seal["staging_files"],
                      "encoded_bytes": seal["staging_total_bytes"], "allocation_budget": required, "workers": workers}), flush=True)

    def copy(entry):
        source = Path(entry["path"])
        before = regular(source)
        if (before.st_size, before.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
            raise ValueError(f"source stat changed before staging: {source}")
        target = root / relative_path(entry["staging_relative_path"])
        for parent in reversed(target.parents):
            if parent == root or root in parent.parents:
                reject_symlink(parent)
                parent.mkdir(exist_ok=True)
        reject_symlink(target)
        temporary = target.with_suffix(target.suffix + ".partial")
        reject_symlink(temporary)
        if target.exists() or temporary.exists():
            raise ValueError(f"duplicate staging target: {target}")
        sha, copied = hashlib.sha256(), 0
        with source.open("rb") as inp, temporary.open("xb") as out:
            for block in iter(lambda: inp.read(1024 * 1024), b""):
                out.write(block)
                sha.update(block)
                copied += len(block)
        after = regular(source)
        if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                or copied != entry["bytes"] or sha.hexdigest() != entry["sha256"]):
            raise ValueError(f"source content changed / short staging copy: {source}")
        # Read the destination, rather than trusting only the source-stream SHA.
        check = hashlib.sha256()
        with temporary.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                check.update(block)
        if regular(temporary).st_size != copied or check.hexdigest() != entry["sha256"]:
            raise ValueError(f"staged SHA mismatch: {temporary}")
        temporary.replace(target)
        return copied

    count, total = 0, 0
    entries = iter(read_jsonl(Path(index_dir) / "staging_files.jsonl"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            batch = list(islice(entries, workers * 32))
            if not batch:
                break
            for copied in pool.map(copy, batch):
                count += 1
                total += copied
                if count % 50000 == 0:
                    print(json.dumps({"event": "STAGING_PROGRESS", "files": count, "bytes": total}), flush=True)
    if count != seal["staging_files"] or total != seal["staging_total_bytes"]:
        raise ValueError("staged file/byte totals differ from sealed index")
    report = {"status": "PASS", "files": count, "bytes": total, "index_seal": seal["seal_sha256"],
              "sha256_verified": True, "elapsed_seconds": round(time.monotonic() - start, 3)}
    write_json(root / ".complete.json", report)
    print(json.dumps({"event": "STAGING_READY", **report}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleanup", action="store_true", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--token", required=True)
    args = parser.parse_args()
    cleanup(args.root, args.token)
