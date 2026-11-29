"""Audio paths and file metadata only: never open or decode audio content."""
from __future__ import annotations

from pathlib import Path
import stat


class AuditInputChanged(RuntimeError):
    """A changing source file invalidates the dataset being prepared."""


class AudioAuditor:
    def __init__(self):
        self.cache = {}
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

    def check(self, path):
        resolved, stamp = self.stat(path)
        key = str(resolved)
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
