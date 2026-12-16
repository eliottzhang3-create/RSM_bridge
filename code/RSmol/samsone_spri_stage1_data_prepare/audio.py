"""Audio paths and file metadata only: never open or decode audio content."""
from __future__ import annotations

import json
from pathlib import Path
import stat


class AuditInputChanged(RuntimeError):
    """A changing source file invalidates the dataset being prepared."""


class AudioAuditor:
    def __init__(self):
        self.cache = {}
        self.request_cache = {}
        self.initial_stat_calls = 0
        self.cache_hits = 0
        self.policy = {"mode": "regular_nonempty_file_stat_only", "decode_status": "NOT_CHECKED",
                       "audio_content_read": False, "waveform_processing": "NOT_RUN"}

    @staticmethod
    def stat(path):
        path = Path(path).resolve(strict=True)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError("audio is not a regular nonempty file")
        return path, {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                      "device": info.st_dev, "inode": info.st_ino}

    @staticmethod
    def verify_saved_stat(path, saved, *, context="retained audio identity changed"):
        """Compare a persisted stamp across mounts, without reading audio.

        device/inode describe a filesystem client/mount and are provenance only
        across jobs or nodes. Keep full stamps for same-process change checks.
        """
        if (not isinstance(saved, dict) or type(saved.get("bytes")) is not int or saved["bytes"] <= 0
                or type(saved.get("mtime_ns")) is not int):
            raise ValueError(f"invalid saved audio file stat: {path}: {saved}")
        resolved, current = AudioAuditor.stat(path)
        differences = [name for name in ("bytes", "mtime_ns") if current[name] != saved[name]]
        if differences:
            details = {"changed_fields": differences, "expected": saved, "actual": current,
                       "checked_fields": ["bytes", "mtime_ns"], "mount_local_provenance": ["device", "inode"]}
            raise ValueError(f"{context}: {resolved}; {json.dumps(details, sort_keys=True)}")
        return current

    def check(self, path):
        requested = str(Path(path))
        if requested in self.request_cache:
            self.cache_hits += 1
            return self.cache[self.request_cache[requested]]
        self.initial_stat_calls += 1
        resolved, stamp = self.stat(path)
        key = str(resolved)
        self.request_cache[requested] = key
        if key in self.cache:
            if self.cache[key]["stat"] != stamp:
                raise AuditInputChanged(f"audio file metadata changed during audit: {resolved}")
            return self.cache[key]
        result = {"resolved_path": key, "stat": stamp, "check_type": self.policy["mode"],
                  "decode_status": "NOT_CHECKED", "audio_content_read": False}
        self.cache[key] = result
        return result

    def recheck(self):
        for path, result in self.cache.items():
            if self.stat(path)[1] != result["stat"]:
                raise AuditInputChanged(f"audio file metadata changed before publication: {path}")
