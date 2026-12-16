"""CPU-only single-recording MCQ manifest audit, filtering and publication."""
from __future__ import annotations

import argparse
from collections import Counter
from collections import Counter
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import traceback
import time
import uuid

from .audio import AudioAuditor
from .audit import Summary
from .io_utils import canonical, digest, identity, iter_rows, publish, sha256_file, sync, write_json
from .schema import BASE, FILES, FORMAT, POLICY, S1_COUNTS, Excluded, origin, transform
from .text import NativeTextAudit

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
TSV_FIELDS = ("sample_key", "source_row_index", "source_dataset", "raw_field", "raw_path", "resolved_path")


def source_identity():
    paths = [*PACKAGE.glob("*.py"), PACKAGE / "copied_sources.json", ROOT / "prepare_samsone_spri_stage1_data.sh"]
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n").hex())
            for p in sorted(paths)}


def line(handle, value):
    handle.write(canonical(value) + "\n")


def records(path):
    return iter_rows(path) if Path(path).stat().st_size else iter(())


def identity_unchanged(saved):
    # Metadata bytes identify the source across shared-storage mount aliases;
    # identity().path is local resolution provenance, not a content field.
    current = identity(saved["path"])
    return all(current[k] == saved[k] for k in ("bytes", "sha256"))


def portable_invocation(value):
    def portable(item):
        if isinstance(item, str):
            for prefix in ("/hpc_stor03/sjtu_home/jinwei.zhang/", "/mnt/cloudstorfs/sjtu_home/jinwei.zhang/"):
                if item.startswith(prefix):
                    return "<jinwei_shared_home>/" + item[len(prefix):]
        return item
    return {k: portable(v) for k, v in value.items()}


def mapping_entry(row, row_hash=None):
    return {"sample_key": row["sample_key"], "audio_reference": row["audio_reference"],
            "resolved_path": row["resolved_path"], "row_sha256": row_hash if row_hash is not None else digest(row)}


def tsv_entry(row):
    return {"sample_key": row["sample_key"], "source_row_index": str(row["origin"]["source_row_index"]),
            "source_dataset": row["source_dataset"], "raw_field": row["audio_reference"]["field"],
            "raw_path": row["audio_reference"]["raw_path"], "resolved_path": row["resolved_path"]}


def event(raw, index, action, *, row=None, reason=None, row_hash=None):
    value = {**origin(raw, index), "action": action}
    if row is not None and action == "retained":
        value.update(sample_key=row["sample_key"], row_sha256=row_hash if row_hash is not None else digest(row))
    if reason is not None:
        value["reason"] = reason
    return value


def audit_paths(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"field", "raw_path", "status", "resolved_path"} <= set(reader.fieldnames or ()):
            raise ValueError("historical audit needs field/raw_path/status/resolved_path columns")
        for item in reader:
            if item["field"] in {"audio_path", "filepath1_original"} and item["status"] == "exists":
                # Match the previous production trainer's successful-resolution
                # semantics. Historical unsuccessful observations are not an
                # alternative successful recording.
                result.setdefault((item["field"], item["raw_path"]), set()).add((item["status"], item["resolved_path"]))
    return result


def resolve_reference(reference, mappings):
    key = reference["field"], reference["raw_path"]
    entries = mappings.get(key, set())
    if len(entries) != 1:
        raise ValueError("missing/conflicting historical mapping: " + repr(key))
    status, path = next(iter(entries))
    if status != "exists" or not path or not Path(path).is_absolute():
        raise ValueError("unsuccessful/nonabsolute historical mapping: " + repr(key))
    return path


def error_kind(error):
    message = str(error)
    if "missing/conflicting historical mapping" in message:
        return "historical_mapping_missing_or_multiple_successes"
    if "historical mapping" in message:
        return "historical_mapping_invalid_path"
    if isinstance(error, FileNotFoundError):
        return "mapped_path_not_found_on_current_mount"
    if isinstance(error, PermissionError):
        return "mapped_path_permission_denied"
    if "regular nonempty" in message:
        return "mapped_path_nonregular_or_empty"
    return type(error).__name__


def diagnose_issues(issues_path, historical_audit):
    """Replay only failed references; stdout report, no tokenizer or publication."""
    mappings, audio = audit_paths(historical_audit), AudioAuditor()
    from collections import Counter
    old, old_kinds, current, by_source, by_subtype = Counter(), Counter(), Counter(), Counter(), Counter()
    examples, sampled = [], set()
    for record in records(issues_path):
        raw = record["original_metadata"]
        source = raw.get("source_dataset") or raw.get("source")
        by_source[str(source)] += 1
        by_subtype[str(raw.get("subtype") or raw.get("stageE_variant"))] += 1
        original_error = record.get("error", "")
        old[": ".join(original_error.split(": ")[:2])] += 1
        old_kinds["cross_record_gold_or_recording_check" if "same original question has conflicting recording or gold" in original_error
                  else "historical_mapping" if "historical mapping" in original_error
                  else original_error.split(":", 1)[0]] += 1
        field = "filepath1_original" if raw.get("source") == "reasonaqa_oneaudio" else "audio_path"
        reference = {"field": field, "raw_path": str(raw.get(field, "")).strip()}
        mapped = None
        try:
            mapped = resolve_reference(reference, mappings)
            info = audio.check(mapped)
            current["resolved_stat_ok"] += 1
        except (ValueError, OSError) as error:
            kind = error_kind(error)
            current[kind] += 1
            sample_key = kind, field, reference["raw_path"]
            if len(examples) < 12 and sample_key not in sampled:
                sampled.add(sample_key)
                examples.append({"source_row_index": record.get("source_row_index"), "source": source,
                                 "subtype": raw.get("subtype"),
                                 "reference": reference, "mapped_path": mapped,
                                 "original_error": original_error, "current_error": str(error), "error_kind": kind})
    result = {"event": "SPRI_S1_MAPPING_DIAGNOSIS", "rows": sum(current.values()), "old_errors": dict(old), "old_error_kinds": dict(old_kinds),
              "current_results": dict(current), "source_counts": dict(by_source), "subtype_counts": dict(by_subtype), "examples": examples,
              "unique_initial_stat_calls": audio.initial_stat_calls, "cached_stat_hits": audio.cache_hits,
              "audio_content_read": False, "decode_status": "NOT_CHECKED", "tokenization": "NOT_RUN"}
    print(canonical(result), flush=True)
    return result


class PreviousTokens:
    """Reuse text audits from a completed failed build, with source/tokenizer binding."""
    def __init__(self, root, inputs):
        self.root, self.hits = Path(root).resolve(strict=True), 0
        report_path = self.root / "dataset_report.json"
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if not (self.root / "failure.json").is_file() or ".building-" not in self.root.name:
            raise ValueError("reuse requires a completed failed .building-* directory")
        lock = self.root.with_name(self.root.name.split(".building-", 1)[0] + ".prepare.lock")
        if lock.exists():
            raise ValueError("previous preparation still owns its lock; cannot reuse a running build")
        if old.get("blocked_rows", 0) <= 0 or old.get("expected_source_counts_match") is not True:
            raise ValueError("previous build lacks completed source-count admission")
        if old.get("policy", {}).get("native_text") != POLICY["native_text"]:
            raise ValueError("previous native tokenization policy differs")
        self.expected_rows = old.get("rows")
        if type(self.expected_rows) is not int or self.expected_rows < 0:
            raise ValueError("previous build has invalid retained count")
        self.read_rows = 0
        old_inputs = old["binding"]["inputs"]
        token_keys = {k for k in inputs if k.startswith("tokenizer:")}
        if token_keys != {k for k in old_inputs if k.startswith("tokenizer:")}:
            raise ValueError("previous tokenizer asset inventory differs")
        for key in {"s1_manifest"} | token_keys:
            if any(inputs[key][part] != old_inputs[key][part] for part in ("bytes", "sha256")):
                raise ValueError("previous source/tokenizer identity differs: " + key)
        self.identities = {n: identity(self.root / n) for n in ("dataset_report.json", "failure.json", "train.jsonl", "audio_path_map.jsonl")}
        self.rows, self.maps = iter(records(self.root / "train.jsonl")), iter(records(self.root / "audio_path_map.jsonl"))
        self.last = -1
        self.next = self._read()

    def _read(self):
        row, mapped = next(self.rows, None), next(self.maps, None)
        if row is None:
            if mapped is not None:
                raise ValueError("previous train/map coverage differs")
            if self.read_rows != self.expected_rows:
                raise ValueError("previous retained row count differs from completed report")
            return None
        index = row["origin"]["source_row_index"]
        if (type(index) is not int or index <= self.last or mapped is None
                or mapped.get("sample_key") != row["sample_key"] or mapped.get("row_sha256") != digest(row)):
            raise ValueError("previous token-cache row/map checksum or order differs")
        self.last = index
        self.read_rows += 1
        return row

    def get(self, index, raw, selected):
        while self.next is not None and self.next["origin"]["source_row_index"] < index:
            self.next = self._read()
        if self.next is None or self.next["origin"]["source_row_index"] != index:
            return None
        previous = self.next
        if previous["origin"] != origin(raw, index) or previous["original_metadata"] != raw:
            raise ValueError("previous token-cache original metadata changed")
        if previous["input"] != selected["input"] or previous["answer"] != selected["answer"]:
            return None
        value = previous["text_audit"]
        if (value.get("audio_sep_prefix_tokens") != 52 or any(type(value.get(k)) is not int or value[k] <= 0 for k in
                ("prompt_tokens", "answer_tokens_including_eos", "sequence_tokens"))
                or value["sequence_tokens"] != 52 + value["prompt_tokens"] + value["answer_tokens_including_eos"]):
            raise ValueError("previous token-cache audit is invalid")
        self.hits += 1
        return dict(value)

    def recheck(self):
        while self.next is not None:
            self.next = self._read()
        if any(not identity_unchanged(value) for value in self.identities.values()):
            raise ValueError("previous build changed while reusing token audits")

    def close(self):
        for stream in (self.rows, self.maps):
            if hasattr(stream, "close"):
                stream.close()


def question_consistency(db, row):
    """Keep original cross-record annotation disagreement; report it, never relabel."""
    signature = row["question_key"]
    value = (row["resolved_path"], row["shuffle"]["original_gold_option_index"])
    old = db.execute("SELECT path,gold FROM questions WHERE key=?", (signature,)).fetchone()
    if old is not None and old[0] != value[0]:
        raise ValueError("same original question maps to a different original recording")
    db.execute("INSERT OR IGNORE INTO questions VALUES (?,?,?)", (signature, *value))
    return old is not None and old[1] != value[1]


def prepare(s1_manifest, historical_audit, text_dir, output_dir, *, seed=1234, max_sequence_tokens=500,
            progress_every=10000, expected_s1_counts=None, reuse_building=None, work_dir=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if type(seed) is not int or seed < 0 or type(max_sequence_tokens) is not int or max_sequence_tokens <= 52 or progress_every <= 0:
        raise ValueError("nonnegative seed, positive progress interval and token limit >52 required")
    s1_manifest, historical_audit, text_dir = [Path(p).resolve(strict=True) for p in (s1_manifest, historical_audit, text_dir)]
    if not any(s1_manifest.name.endswith(s) for s in (".json", ".jsonl", ".json.gz", ".jsonl.gz")) or historical_audit.suffix != ".tsv":
        raise ValueError("metadata inputs must be JSON/JSONL(.gz) and a TSV audit")
    output = Path(output_dir).absolute()
    resolved = output.resolve()
    for p in (s1_manifest, historical_audit, text_dir, PACKAGE):
        if resolved == p or p.is_relative_to(resolved) or (p.is_dir() and resolved.is_relative_to(p)):
            raise ValueError("output overlaps an input or code directory")
    expected = dict(S1_COUNTS if expected_s1_counts is None else expected_s1_counts)
    requested = {"s1_manifest": str(s1_manifest), "historical_audit": str(historical_audit), "text_dir": str(text_dir),
                 "seed": seed, "max_sequence_tokens": max_sequence_tokens, "expected_s1_counts": expected}
    code = source_identity()
    from .verify import verify_dataset
    if output.exists() or output.is_symlink():
        old = verify_dataset(output, check_inputs=True)
        if portable_invocation(old["binding"]["invocation"]) != portable_invocation(requested) or old["binding"]["code"] != code:
            raise ValueError("existing dataset uses other inputs/seed/code/policy; use a new directory")
        print(canonical({"event": "SPRI_S1_MANIFEST_REUSED", "rows": old["rows"], "output": str(output)}), flush=True)
        return old
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".prepare.lock")
    token = uuid.uuid4().hex
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    owner = os.fstat(fd)
    os.write(fd, token.encode())
    os.close(fd)
    stage, db, previous, workspace = None, None, None, None
    try:
        stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
        print(f"[spri-s1] metadata/stat only; no audio content reads; diagnostics={stage}", flush=True)
        tokenizer = NativeTextAudit(text_dir)
        inputs = {"s1_manifest": identity(s1_manifest), "historical_audit": identity(historical_audit),
                  **{"tokenizer:" + k: v for k, v in tokenizer.inputs.items()}}
        binding = {"invocation": requested, "inputs": inputs, "code": code}
        previous = PreviousTokens(reuse_building, inputs) if reuse_building else None
        mappings, audio, summary, used = audit_paths(historical_audit), AudioAuditor(), Summary(), set()
        workspace = tempfile.TemporaryDirectory(prefix="spri-s1-work-", dir=work_dir)
        db = sqlite3.connect(str(Path(workspace.name) / "questions.sqlite"))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE questions (key TEXT PRIMARY KEY, path TEXT, gold INTEGER)")
        names = ("train.jsonl", "audio_path_map.jsonl", "provenance.jsonl", "excluded.jsonl", "issues.jsonl")
        with ExitStack() as stack:
            handles = {n: stack.enter_context((stage / n).open("w", encoding="utf-8", newline="\n")) for n in names}
            th = stack.enter_context((stage / "resolved_paths.tsv").open("w", encoding="utf-8", newline=""))
            writer = csv.DictWriter(th, fieldnames=TSV_FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            started = time.monotonic()
            phases = Counter()
            for index, raw in enumerate(iter_rows(s1_manifest)):
                row, reason, phase, disagreement = None, None, "selection_or_supervision", False
                try:
                    begin = time.monotonic()
                    selected = transform(raw, seed)
                    phases["selection_seconds"] += time.monotonic() - begin
                    phase = "historical_mapping_or_audio_stat"
                    begin = time.monotonic()
                    path = resolve_reference(selected["audio_reference"], mappings)
                    info = audio.check(path)
                    if Path(info["resolved_path"]).is_relative_to(resolved):
                        raise ValueError("output overlaps referenced original audio")
                    row = {"schema_version": FORMAT, "sample_key": f"s1:{raw['source']}:{index}",
                           **selected, "audio_mode": "single_original_recording_stat_only",
                           "resolved_path": info["resolved_path"], "origin": origin(raw, index), "original_metadata": raw}
                    phase = "original_recording_identity"
                    disagreement = question_consistency(db, row)
                    phases["mapping_stat_sqlite_seconds"] += time.monotonic() - begin
                    phase = "native_text_or_length"
                    begin = time.monotonic()
                    cached = previous.get(index, raw, selected) if previous else None
                    row["text_audit"] = cached if cached is not None else dict(tokenizer.check(row["input"], row["answer"]))
                    phases["native_text_or_cache_seconds"] += time.monotonic() - begin
                    if row["text_audit"]["sequence_tokens"] > max_sequence_tokens:
                        raise ValueError(f"complete sequence {row['text_audit']['sequence_tokens']} exceeds {max_sequence_tokens}; truncation forbidden")
                    action = "retained"
                    begin = time.monotonic()
                    row_hash = digest(row)
                    line(handles["train.jsonl"], row)
                    line(handles["audio_path_map.jsonl"], mapping_entry(row, row_hash))
                    writer.writerow(tsv_entry(row))
                    used.add(row["resolved_path"])
                    item = event(raw, index, action, row=row, row_hash=row_hash)
                    phases["serialization_write_seconds"] += time.monotonic() - begin
                except Excluded as error:
                    action, reason = "excluded", error.reason
                    item = event(raw, index, action, reason=reason)
                    line(handles["excluded.jsonl"], {**item, "original_metadata": raw})
                except (ValueError, KeyError, TypeError, OSError) as error:
                    action, reason = "blocked", phase
                    item = event(raw, index, action, reason=reason)
                    line(handles["issues.jsonl"], {**item, "error": type(error).__name__ + ": " + str(error),
                                                  "error_kind": error_kind(error), "original_metadata": raw, "candidate": row})
                line(handles["provenance.jsonl"], item)
                summary.add(raw, action, row, reason, annotation_disagreement=disagreement)
                if (index + 1) % progress_every == 0:
                    db.commit()
                    elapsed = time.monotonic() - started
                    print(canonical({"event": "SPRI_S1_PROGRESS", **summary.snapshot(), "elapsed_seconds": round(elapsed, 2),
                                     "rows_per_second": round((index+1)/max(elapsed, .001), 2),
                                     "phase_seconds": {k: round(v, 2) for k, v in phases.items()},
                                     "unique_initial_stat_calls": audio.initial_stat_calls, "stat_cache_hits": audio.cache_hits,
                                     "reused_token_audits": previous.hits if previous else 0}), flush=True)
            for handle in (*handles.values(), th):
                sync(handle)
        snapshot = summary.snapshot()
        mismatch = snapshot["input_source_counts"] != expected
        report = {"status": "BLOCKED" if snapshot["blocked_rows"] or mismatch or not snapshot["rows"] else "PASS",
                  "binding": binding, "policy": POLICY, **snapshot,
                  "expected_source_counts_match": not mismatch, "duplicates_removed": 0,
                  "unique_audio_files": len(used), "unique_audio_bytes": sum(audio.cache[p]["stat"]["bytes"] for p in used),
                  "audio_content_read": False, "decode_status": "NOT_CHECKED", "waveform_processing": "NOT_RUN",
                  "training_adapter_implemented": False, "existing_training_loader_compatible": False}
        report["performance"] = {"phase_seconds": dict(phases), "scan_seconds": time.monotonic()-started,
                                 "unique_initial_stat_calls": audio.initial_stat_calls, "stat_cache_hits": audio.cache_hits,
                                 "reused_token_audits": previous.hits if previous else 0}
        report["previous_token_cache"] = {"path": str(previous.root), "inputs": previous.identities} if previous else None
        write_json(stage / "dataset_report.json", report)
        write_json(stage / "choice_distribution.json", summary.choice_report())
        write_json(stage / "token_length_report.json", summary.length_report(max_sequence_tokens))
        with (stage / "audio_audit.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for path in sorted(used):
                line(handle, audio.cache[path])
            sync(handle)
        if mismatch:
            raise ValueError(f"historical source counts differ: {snapshot['input_source_counts']} != {expected}; see {stage}")
        if snapshot["blocked_rows"] or not snapshot["rows"]:
            raise ValueError(f"{snapshot['blocked_rows']} rows blocked or no eligible rows; not published; see {stage / 'issues.jsonl'}")
        audio.recheck()
        tokenizer.recheck()
        if previous:
            previous.recheck()
        for saved in inputs.values():
            if not identity_unchanged(saved):
                raise ValueError("source metadata/tokenizer changed: " + saved["path"])
        if source_identity() != code:
            raise ValueError("preparation code changed during execution")
        db.close()
        db = None
        seal = {"format": FORMAT, "status": "PASS", "rows": snapshot["rows"], "binding": binding, "policy": POLICY,
                "audio_content_read": False, "decode_status": "NOT_CHECKED", "waveform_processing": "NOT_RUN",
                "files": {n: {"bytes": (stage / n).stat().st_size, "sha256": sha256_file(stage / n)} for n in FILES}}
        seal["seal_sha256"] = digest(seal)
        write_json(stage / "manifest.json", seal)
        verify_dataset(stage)
        audio.recheck()
        tokenizer.recheck()
        if any(not identity_unchanged(saved) for saved in inputs.values()) or source_identity() != code:
            raise ValueError("source metadata/tokenizer/code changed before publication")
        publish(stage, output)
        print(canonical({"event": "SPRI_S1_MANIFEST_PASS", "rows": snapshot["rows"], "excluded": snapshot["excluded_rows"],
                         "output": str(output), "audio_content_read": False, "decode_status": "NOT_CHECKED"}), flush=True)
        return seal
    except BaseException:
        original_traceback = traceback.format_exc()
        if stage is not None:
            try:
                write_json(stage / "failure.json", {"status": "FAILED", "traceback": original_traceback, "output_not_published": True})
            except Exception as diagnostic_error:
                print(f"failure diagnostics could not be written: {diagnostic_error}", file=sys.stderr)
        raise
    finally:
        if db is not None:
            db.close()
        if workspace is not None:
            workspace.cleanup()
        if previous is not None:
            previous.close()
        if lock.exists():
            current = lock.stat()
            if (current.st_dev, current.st_ino) == (owner.st_dev, owner.st_ino) and lock.read_text() == token:
                lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-manifest", type=Path, default=Path(BASE + "/data/Mizar/s1_stage1_hybrid_filtered.json"))
    parser.add_argument("--historical-audit", type=Path, default=Path(BASE + "/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv"))
    parser.add_argument("--text-model-dir", type=Path, default=Path(BASE + "/models/SmolLM2"))
    parser.add_argument("--output-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_mcq_single_v2"))
    parser.add_argument("--reuse-building", type=Path, help="reuse unchanged text audits from a completed failed build")
    parser.add_argument("--work-dir", type=Path, help="local directory for the temporary SQLite work index; defaults to TMPDIR")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-sequence-tokens", type=int, default=500)
    parser.add_argument("--progress-every", type=int, default=10000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-args", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--diagnose-issues", type=Path, help="replay only failed mapping/stat records; no full scan/tokenization")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.seed < 0 or args.max_sequence_tokens <= 52 or args.progress_every <= 0:
            raise ValueError("seed >=0, token limit >52 and progress interval >0 required")
        if args.check_args:
            print(canonical({"mode": "CPU_ONLY", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                             "policy": POLICY, "audio_content_read": False, "no_model_weights": True}))
        elif args.diagnose_issues:
            diagnose_issues(args.diagnose_issues, args.historical_audit)
        elif args.verify_only:
            from .verify import verify_dataset
            seal = verify_dataset(args.output_dir, check_inputs=True)
            print(canonical({"event": "SPRI_S1_MANIFEST_VERIFIED", "rows": seal["rows"], "output": str(args.output_dir),
                             "audio_content_read": False, "decode_status": "NOT_CHECKED"}))
        else:
            prepare(args.s1_manifest, args.historical_audit, args.text_model_dir, args.output_dir,
                    seed=args.seed, max_sequence_tokens=args.max_sequence_tokens, progress_every=args.progress_every,
                    reuse_building=args.reuse_building, work_dir=args.work_dir)
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
