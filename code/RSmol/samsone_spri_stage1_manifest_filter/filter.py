"""Remove AudioMCQ CoT-origin rows from an existing sealed v2; never access audio."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import uuid

from samsone_spri_stage1_data_prepare.audit import Summary
from samsone_spri_stage1_data_prepare.io_utils import (
    canonical, digest, loads, publish, sha256_file, sync, write_json,
)
from samsone_spri_stage1_data_prepare.schema import (
    BASE, FILES as PARENT_FILES, FORMAT as PARENT_FORMAT, POLICY as PARENT_POLICY,
)

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
FORMAT = "samsone134m_spri_stage1_mcq_single_recording_no_cot_v3"
REASON = "audiomcq_original_cot_view"
TSV_FIELDS = ("sample_key", "source_row_index", "source_dataset", "raw_field", "raw_path", "resolved_path")
STREAM_FILES = ("train.jsonl", "train.offsets.u64", "audio_path_map.jsonl", "resolved_paths.tsv",
                "provenance.jsonl", "excluded.jsonl", "issues.jsonl", "audio_audit.jsonl")
FILES = STREAM_FILES + ("dataset_report.json", "choice_distribution.json", "token_length_report.json")
BOUNDARY = {"audio_content_read": False, "audio_stat_run": False, "decode_status": "NOT_CHECKED",
            "waveform_processing": "NOT_RUN", "tokenization": "REUSED_PARENT_AUDIT"}
POLICY = {
    "input": "sealed SPRI Stage 1 v2 retained records only; no historical-candidate rescan",
    "exclude": "all and only original_view=audiomcq_cot, cross-checked with original metadata and conversion flag",
    "preserve": "retained train and audio-map lines byte-for-byte in parent order, including sample identity, prompt, answer, choices, gold, permutation, token audit and original metadata",
    "other_filters": "none; no deduplication, prompt rewriting, option reshuffling or retokenization",
    "audio": "copy saved mappings/stat metadata for retained references; never open, stat, hash, decode or copy an audio file",
    "provenance": "one decision per parent train row; original source_row_index remains unchanged",
    "offsets": "N+1 little-endian uint64 byte offsets into train.jsonl, including final EOF offset",
}


def emit(event, **values):
    print(canonical({"event": event, **values}), flush=True)


def source_identity():
    paths = [*PACKAGE.glob("*.py"), ROOT / "filter_samsone_spri_stage1_manifest.sh",
             *(ROOT / "samsone_spri_stage1_data_prepare" / n for n in ("__init__.py", "io_utils.py", "audit.py", "schema.py"))]
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n").hex())
            for p in sorted(paths)}


def _json(root, name):
    path = root / name
    if path.is_symlink():
        raise ValueError("metadata symlinks are not accepted: " + str(path))
    return loads(path.read_text(encoding="utf-8"))


def _check_files(root, seal, names):
    if set(seal.get("files", {})) != set(names):
        raise ValueError("sealed metadata file list differs")
    snapshots = {}
    for name in names:
        path, expected = root / name, seal["files"][name]
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing/nonregular metadata artifact: " + name)
        before = path.stat()
        if before.st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError("sealed metadata artifact changed: " + name)
        snapshots[name] = (before.st_size, before.st_mtime_ns, before.st_ino)
    _unchanged(root, snapshots)
    return snapshots


def _unchanged(root, snapshots):
    for name, saved in snapshots.items():
        path = root / name
        now = path.stat()
        if path.is_symlink() or (now.st_size, now.st_mtime_ns, now.st_ino) != saved:
            raise ValueError("metadata changed during filtering/verification: " + name)


def _load_parent(root):
    seal = _json(root, "manifest.json")
    if (seal.get("format") != PARENT_FORMAT or seal.get("status") != "PASS"
            or seal.get("policy") != PARENT_POLICY or seal.get("audio_content_read") is not False
            or seal.get("decode_status") != "NOT_CHECKED"
            or seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"})):
        raise ValueError("input must be a successfully sealed SPRI Stage 1 v2 manifest")
    snapshots = _check_files(root, seal, PARENT_FILES)
    report = _json(root, "dataset_report.json")
    if (report.get("status") != "PASS" or report.get("blocked_rows") != 0
            or report.get("rows") != seal["rows"] or report.get("binding") != seal["binding"]
            or (root / "issues.jsonl").stat().st_size):
        raise ValueError("parent report contradicts its seal")
    return seal, report, snapshots


class Streams:
    """Same expected stream is either written or compared with a published output."""

    def __init__(self, root, stack, verify):
        self.verify = verify
        self.handles = {n: stack.enter_context((root / n).open("rb" if verify else "xb")) for n in STREAM_FILES}

    def write(self, name, data):
        handle = self.handles[name]
        if self.verify:
            if handle.read(len(data)) != data:
                raise ValueError("filtered artifact differs from exact parent selection: " + name)
        else:
            handle.write(data)

    def json(self, name, value):
        self.write(name, (canonical(value) + "\n").encode("utf-8"))

    def finish(self):
        for name, handle in self.handles.items():
            if self.verify:
                if handle.read(1):
                    raise ValueError("extra bytes in filtered artifact: " + name)
            else:
                sync(handle)


def _tsv_bytes(values):
    handle = io.StringIO(newline="")
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(values)
    return handle.getvalue().encode("utf-8")


def _scan(parent, output, parent_seal, parent_report, expected_input, expected_removed, progress_every, *, verify=False):
    summary, used, input_views = Summary(), set(), {}
    offset, previous_origin, input_rows = 0, -1, 0
    started = time.monotonic()
    with ExitStack() as stack:
        streams = Streams(output, stack, verify)
        train = stack.enter_context((parent / "train.jsonl").open("rb"))
        maps = stack.enter_context((parent / "audio_path_map.jsonl").open("rb"))
        th = stack.enter_context((parent / "resolved_paths.tsv").open(encoding="utf-8", newline=""))
        reader = csv.DictReader(th, delimiter="\t")
        if reader.fieldnames != list(TSV_FIELDS):
            raise ValueError("invalid parent resolved-path columns")
        streams.write("resolved_paths.tsv", _tsv_bytes(TSV_FIELDS))
        for index, raw_line in enumerate(train):
            if not raw_line.strip() or not raw_line.endswith(b"\n"):
                raise ValueError("invalid/unterminated parent training line")
            row = loads(raw_line)
            raw = row["original_metadata"]
            view = row["original_view"]
            origin = row["origin"]["source_row_index"]
            if (row.get("schema_version") != PARENT_FORMAT or type(origin) is not int or origin <= previous_origin
                    or view != raw.get("stageE_variant") or row["source"] != raw["source"]):
                raise ValueError("invalid parent row schema/origin/view")
            previous_origin = origin
            is_audio = raw["source"] == "audiomcq"
            if (is_audio and view not in {"audiomcq_mcq", "audiomcq_cot"}) or (not is_audio and raw["source"] != "reasonaqa_oneaudio"):
                raise ValueError("unregistered parent source/view")
            remove = is_audio and view == "audiomcq_cot"
            if row.get("cot_target_replaced_with_direct_answer") is not remove:
                raise ValueError("parent CoT view and conversion flag disagree")
            if row["view"] != ("audiomcq_mcq" if is_audio else row["view"]) or (not is_audio and row["view"] not in {"reasonaqa_mcq", "reasonaqa_yes_no"}):
                raise ValueError("invalid parent training view")
            map_line = maps.readline()
            mapping = loads(map_line)
            row_hash = digest(row)
            if mapping != {"sample_key": row["sample_key"], "audio_reference": row["audio_reference"],
                           "resolved_path": row["resolved_path"], "row_sha256": row_hash}:
                raise ValueError("parent train and audio map disagree")
            tsv = {"sample_key": row["sample_key"], "source_row_index": str(origin), "source_dataset": row["source_dataset"],
                   "raw_field": row["audio_reference"]["field"], "raw_path": row["audio_reference"]["raw_path"],
                   "resolved_path": row["resolved_path"]}
            if next(reader, None) != tsv:
                raise ValueError("parent train and resolved-path TSV disagree")
            decision = {"parent_train_row_index": index, "source_row_index": origin,
                        "sample_key": row["sample_key"], "row_sha256": row_hash,
                        "action": "excluded" if remove else "retained"}
            if remove:
                decision["reason"] = REASON
                streams.json("excluded.jsonl", {**decision, "row": row})
            else:
                streams.write("train.offsets.u64", struct.pack("<Q", offset))
                streams.write("train.jsonl", raw_line)
                offset += len(raw_line)
                streams.write("audio_path_map.jsonl", map_line)
                streams.write("resolved_paths.tsv", _tsv_bytes(tsv[k] for k in TSV_FIELDS))
                used.add(row["resolved_path"])
            streams.json("provenance.jsonl", decision)
            summary.add(raw, decision["action"], None if remove else row, REASON if remove else None)
            input_views[view] = input_views.get(view, 0) + 1
            input_rows = index + 1
            if progress_every and input_rows % progress_every == 0:
                emit("SPRI_S1_FILTER_PROGRESS", input_rows=input_rows, retained=summary.actions["retained"],
                     removed=summary.actions["excluded"], elapsed_seconds=round(time.monotonic()-started, 2))
        if maps.read(1) or next(reader, None) is not None:
            raise ValueError("extra parent mapping rows")
        streams.write("train.offsets.u64", struct.pack("<Q", offset))
        snapshot = summary.snapshot()
        if (input_rows != expected_input or input_rows != parent_seal["rows"]
                or snapshot["excluded_rows"] != expected_removed or snapshot["rows"] != expected_input-expected_removed
                or snapshot["rows"] <= 0 or input_views != parent_report["retained_original_view_counts"]
                or snapshot["input_source_counts"] != parent_report["retained_source_counts"]
                or snapshot["retained_original_view_counts"].get("audiomcq_cot", 0)
                or snapshot["audiomcq_cot_rows_retained_with_direct_target"]):
            raise ValueError(f"input/removal/retained accounting differs: {snapshot}")
        seen, audio_bytes = set(), 0
        with (parent / "audio_audit.jsonl").open("rb") as handle:
            for raw_line in handle:
                audio = loads(raw_line)
                path = audio["resolved_path"]
                if path in seen:
                    raise ValueError("duplicate parent audio inventory path")
                seen.add(path)
                if path in used:
                    if audio.get("audio_content_read") is not False or audio.get("decode_status") != "NOT_CHECKED":
                        raise ValueError("invalid parent audio inventory boundary")
                    streams.write("audio_audit.jsonl", raw_line)
                    audio_bytes += audio["stat"]["bytes"]
        if not used <= seen or len(seen) != parent_report["unique_audio_files"]:
            raise ValueError("saved parent audio inventory does not cover training references")
        streams.finish()
    result = {**snapshot, "unique_audio_files": len(used), "unique_audio_bytes": audio_bytes,
              "inherited_parent_excluded_rows": parent_report["excluded_rows"],
              "parent_warnings_not_reaudited": parent_report.get("warnings", {}),
              "cross_record_annotation_check": "INHERITED_PARENT_NOT_RERUN"}
    limit = parent_seal["binding"]["invocation"]["max_sequence_tokens"]
    return result, summary.choice_report(), summary.length_report(limit)


def _binding(parent, seal, expected_input, expected_removed):
    return {"parent_dir": str(parent), "parent_seal_sha256": seal["seal_sha256"],
            "parent_format": seal["format"], "parent_binding": seal["binding"],
            "expected_input_rows": expected_input, "expected_removed_rows": expected_removed,
            "code": source_identity()}


def verify_dataset(output_dir, input_dir=None, *, progress_every=100000):
    output = Path(output_dir).resolve(strict=True)
    seal = _json(output, "manifest.json")
    if (seal.get("format") != FORMAT or seal.get("status") != "PASS" or seal.get("policy") != POLICY
            or seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"})
            or any(seal.get(k) != v for k, v in BOUNDARY.items())):
        raise ValueError("invalid filtered manifest seal/policy")
    child_snapshots = _check_files(output, seal, FILES)
    binding = seal["binding"]
    if binding["code"] != source_identity():
        raise ValueError("filter implementation changed since publication")
    parent = Path(input_dir or binding["parent_dir"]).resolve(strict=True)
    parent_seal, parent_report, snapshots = _load_parent(parent)
    expected = _binding(parent, parent_seal, binding["expected_input_rows"], binding["expected_removed_rows"])
    # Parent path is resolution provenance: allow shared-storage mount aliases.
    if {k: v for k, v in binding.items() if k != "parent_dir"} != {k: v for k, v in expected.items() if k != "parent_dir"}:
        raise ValueError("filtered manifest belongs to another parent or policy")
    result, choices, lengths = _scan(parent, output, parent_seal, parent_report,
                                    binding["expected_input_rows"], binding["expected_removed_rows"], progress_every, verify=True)
    report = {"status": "PASS", "binding": binding, "policy": POLICY, **BOUNDARY, **result,
              "duplicates_removed": 0, "training_adapter_implemented": False,
              "existing_training_loader_compatible": False}
    if (_json(output, "dataset_report.json") != report or _json(output, "choice_distribution.json") != choices
            or _json(output, "token_length_report.json") != lengths or seal["rows"] != result["rows"]):
        raise ValueError("filtered reports/row count differ from actual parent selection")
    _unchanged(parent, snapshots)
    _unchanged(output, child_snapshots)
    if _json(parent, "manifest.json") != parent_seal or _json(output, "manifest.json") != seal:
        raise ValueError("manifest changed while verifying")
    return seal


def build(input_dir, output_dir, *, expected_input_rows=1075473, expected_removed_rows=149877, progress_every=100000):
    if (type(expected_input_rows) is not int or type(expected_removed_rows) is not int
            or not 0 < expected_removed_rows < expected_input_rows or progress_every <= 0):
        raise ValueError("require positive expected counts, a nonempty retained set, and progress interval >0")
    parent = Path(input_dir).resolve(strict=True)
    output = Path(output_dir).resolve()
    if parent == output or parent in output.parents or output in parent.parents or ROOT == output or ROOT in output.parents:
        raise ValueError("output must be separate from input and code directories")
    if Path(output_dir).is_symlink():
        raise ValueError("output symlink is not accepted")
    if output.exists():
        seal = verify_dataset(output, parent, progress_every=progress_every)
        if (seal["binding"]["expected_input_rows"], seal["binding"]["expected_removed_rows"]) != (expected_input_rows, expected_removed_rows):
            raise ValueError("existing output uses different expected counts")
        emit("SPRI_S1_FILTER_REUSED", rows=seal["rows"], output=str(output), **BOUNDARY)
        return seal
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".filter.lock")
    token = uuid.uuid4().hex
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    owner = os.fstat(fd)
    try:
        os.write(fd, token.encode())
    finally:
        os.close(fd)
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
        emit("SPRI_S1_FILTER_START", input=str(parent), output=str(output), diagnostics=str(stage), **BOUNDARY)
        parent_seal, parent_report, snapshots = _load_parent(parent)
        binding = _binding(parent, parent_seal, expected_input_rows, expected_removed_rows)
        if parent_seal["rows"] != expected_input_rows or parent_report["retained_original_view_counts"].get("audiomcq_cot") != expected_removed_rows:
            raise ValueError("parent counts differ from requested production counts")
        emit("SPRI_S1_FILTER_PARENT_METADATA_CHECKED", rows=parent_seal["rows"], **BOUNDARY)
        result, choices, lengths = _scan(parent, stage, parent_seal, parent_report,
                                        expected_input_rows, expected_removed_rows, progress_every)
        report = {"status": "PASS", "binding": binding, "policy": POLICY, **BOUNDARY, **result,
                  "duplicates_removed": 0, "training_adapter_implemented": False,
                  "existing_training_loader_compatible": False}
        write_json(stage / "dataset_report.json", report)
        write_json(stage / "choice_distribution.json", choices)
        write_json(stage / "token_length_report.json", lengths)
        seal = {"format": FORMAT, "status": "PASS", "rows": result["rows"], "binding": binding,
                "policy": POLICY, **BOUNDARY,
                "files": {n: {"bytes": (stage / n).stat().st_size, "sha256": sha256_file(stage / n)} for n in FILES}}
        seal["seal_sha256"] = digest(seal)
        write_json(stage / "manifest.json", seal)
        _unchanged(parent, snapshots)
        if _json(parent, "manifest.json") != parent_seal or source_identity() != binding["code"]:
            raise ValueError("parent seal or implementation changed during filtering")
        publish(stage, output)
        emit("SPRI_S1_FILTER_PASS", rows=result["rows"], removed=result["excluded_rows"], output=str(output),
             retained_view_counts=result["retained_view_counts"], **BOUNDARY)
        return seal
    except BaseException as error:
        if stage is not None and stage.exists():
            write_json(stage / "failure.json", {"status": "FAILED", "error": type(error).__name__ + ": " + str(error),
                                               "output_not_published": True})
        raise
    finally:
        if lock.exists():
            current = lock.stat()
            if (current.st_dev, current.st_ino) == (owner.st_dev, owner.st_ino) and lock.read_text() == token:
                lock.unlink()


def iter_training_records(output_dir, input_dir=None):
    verify_dataset(output_dir, input_dir)
    with (Path(output_dir) / "train.jsonl").open("rb") as handle:
        for raw_line in handle:
            yield loads(raw_line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_mcq_single_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3"))
    parser.add_argument("--expected-input-rows", type=int, default=1075473)
    parser.add_argument("--expected-removed-rows", type=int, default=149877)
    parser.add_argument("--progress-every", type=int, default=100000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--check-args", action="store_true")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.progress_every <= 0 or not 0 < args.expected_removed_rows < args.expected_input_rows:
            raise ValueError("invalid expected counts or progress interval")
        if args.check_args:
            emit("SPRI_S1_FILTER_ARGUMENTS", input=str(args.input_dir), output=str(args.output_dir),
                 expected_input_rows=args.expected_input_rows, expected_removed_rows=args.expected_removed_rows,
                 expected_retained_rows=args.expected_input_rows-args.expected_removed_rows, **BOUNDARY)
        elif args.verify_only:
            seal = verify_dataset(args.output_dir, args.input_dir, progress_every=args.progress_every)
            if (seal["binding"]["expected_input_rows"], seal["binding"]["expected_removed_rows"]) != (args.expected_input_rows, args.expected_removed_rows):
                raise ValueError("verification expected counts differ from sealed counts")
            emit("SPRI_S1_FILTER_VERIFIED", rows=seal["rows"], output=str(args.output_dir), **BOUNDARY)
        else:
            build(args.input_dir, args.output_dir, expected_input_rows=args.expected_input_rows,
                  expected_removed_rows=args.expected_removed_rows, progress_every=args.progress_every)
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
