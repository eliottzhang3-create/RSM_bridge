"""Job-owned background raw-byte copying; switch only after the entire copy."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import threading

from samsone_s2_data_prepare.audio import AudioAuditor
from .contract import write_json


def local_name(path):
    return hashlib.sha256(path.encode()).hexdigest() + Path(path).suffix


def validate_root(root):
    root = Path(root)
    if (root.parent != Path("/dev/shm") or not root.name.startswith("samsone356m_acoustic_bodylast_qnorm_s2_")
            or root.is_symlink() or root.resolve() != root):
        raise ValueError("expected owned /dev/shm/samsone356m_acoustic_bodylast_qnorm_s2_<id>")
    return root


def cleanup(root, token):
    root = validate_root(root)
    if not root.exists():
        return
    if json.loads((root / ".owner.json").read_text()) != {"root": str(root), "token": token}:
        raise ValueError("staging ownership differs; refusing cleanup")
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


class Stager:
    def __init__(self, records, root, token, workers=4):
        self.root = validate_root(root)
        self.root.mkdir()
        write_json(self.root / ".owner.json", {"root": str(self.root), "token": token})
        self.entries = {}
        for i in range(len(records)):
            item = records[i]
            old = self.entries.setdefault(item["path"], item["stat"])
            if old != item["stat"]:
                raise ValueError("conflicting source file stat")
        self.measured_missing_stats = 0
        for path, stamp in self.entries.items():
            if stamp is None:
                # v4 is intentionally metadata-only. Obtain file size/mtime
                # here as part of staging, never decode or measure duration.
                _, stamp = AudioAuditor.stat(path)
                self.entries[path] = stamp
                self.measured_missing_stats += 1
        required = sum(x["bytes"] for x in self.entries.values())
        memory = remaining_memory()
        available = min(shutil.disk_usage(self.root).free, memory if memory is not None else 2**63)
        if required + 32 * 1024**3 > available:
            raise RuntimeError(f"insufficient tmpfs/cgroup capacity: raw={required}, reserve=32GiB, available={available}")
        write_json(self.root / "staging_plan.json", {"unique_audio_files": len(self.entries),
                   "audio_bytes": required, "measured_missing_stats": self.measured_missing_stats,
                   "audio_decode": "NOT_RUN", "audio_duration_audit": "NOT_RUN"})
        self.stop = threading.Event()
        self.complete, self.error, self.copied, self.workers = False, None, 0, workers
        self.thread = threading.Thread(target=self.run, name="samsone-raw-copy")
        self.thread.start()

    def copy(self, entry):
        path, stamp = entry
        if self.stop.is_set():
            return
        before = AudioAuditor.verify_saved_stat(path, stamp, context="source stat changed before copy")
        target = self.root / local_name(path)
        temporary = target.with_suffix(target.suffix + ".partial")
        shutil.copyfile(path, temporary)
        after = AudioAuditor.verify_saved_stat(path, stamp, context="source stat changed during copy")
        if temporary.stat().st_size != stamp["bytes"] or before != after:
            raise ValueError(f"source changed/short raw copy: {path}; before={before}; after={after}")
        temporary.replace(target)

    def run(self):
        try:
            entries = list(self.entries.items())
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for offset in range(0, len(entries), 128):
                    if self.stop.is_set():
                        return
                    batch = entries[offset:offset+128]
                    list(pool.map(self.copy, batch))
                    self.copied += len(batch)
                    if offset % 1024 == 0:
                        print(f"[samsone-ft] raw copied {self.copied:,}/{len(entries):,}", flush=True)
            self.complete = True
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"

    def close(self):
        self.stop.set()
        self.thread.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cleanup", action="store_true", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--token", required=True)
    a = p.parse_args()
    cleanup(a.root, a.token)
