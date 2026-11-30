"""CPU-only exact AudioMCQ/S2 union, with blocking diagnostics and native token audit."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import traceback

from mizar_s3_data_prepare.io_utils import canonical, digest, identity, iter_rows, publish, sha256_file, sync, write_json
from samsone_s2_data_prepare.audio import AudioAuditor
from samsone_s2_data_prepare.prepare import resolve_audio, verify_dataset as verify_s2
from .schema import BASE, FILES, FORMAT, POLICY, S1_COUNTS, fields, origin, signatures, validate_s1
from .text import NativeTextAudit
from .verify import TSV_FIELDS, mapping_entry, tsv_entry, verify_dataset

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent


def source_identity():
    paths = [*PACKAGE.glob("*.py"), ROOT / "prepare_samsone_ac_avqa_data.sh",
             *(ROOT / "samsone_s2_data_prepare").glob("*.py"),
             *(ROOT / "mizar_s3_data_prepare").glob("*.py"), ROOT / "scripts/audit_mizar_s1_raw_audio.py"]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(paths)}


def line(handle, value):
    handle.write(canonical(value) + "\n")


def audit_paths(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"field", "raw_path", "status", "resolved_path"} <= set(reader.fieldnames or ()):
            raise ValueError("invalid historical resolved_paths.tsv")
        for item in reader:
            if item["field"] == "audio_path":
                result.setdefault(item["raw_path"], set()).add((item["status"], item["resolved_path"]))
    return result


def prepare(s1_manifest, historical_audit, s2_dir, text_dir, output_dir, *, max_sequence_tokens=500,
            progress_every=10000, expected_s1_counts=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 52 or progress_every <= 0:
        raise ValueError("positive progress interval and sequence limit greater than 52 required")
    s1_manifest, historical_audit, s2_dir, text_dir = [Path(p).resolve(strict=True) for p in
                                                   (s1_manifest, historical_audit, s2_dir, text_dir)]
    output = Path(output_dir).absolute()
    resolved = output.resolve()
    for p in (s1_manifest, historical_audit, s2_dir, text_dir, PACKAGE):
        if resolved == p or p.is_relative_to(resolved) or (p.is_dir() and resolved.is_relative_to(p)):
            raise ValueError("output overlaps an input/code directory")
    requested = {"s1_manifest": str(s1_manifest), "historical_audit": str(historical_audit),
                 "s2_dir": str(s2_dir), "text_dir": str(text_dir), "max_sequence_tokens": max_sequence_tokens}
    expected = S1_COUNTS if expected_s1_counts is None else expected_s1_counts
    requested["expected_s1_counts"] = dict(expected)
    code = source_identity()
    if output.exists() or output.is_symlink():
        old = verify_dataset(output, check_inputs=True)
        if old["binding"]["invocation"] != requested or old["binding"]["code"] != code:
            raise ValueError("existing output uses other inputs/code/policy; use a new output directory")
        print(canonical({"event": "MERGED_MANIFEST_REUSED", "output": str(output), "rows": old["rows"]}), flush=True)
        return old
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".prepare.lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    owner = os.fstat(fd)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    stage, db = None, None
    try:
        stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
        print("[ac-avqa] verifying filtered S2 seal/mappings/file stats; audio decoding NOT_CHECKED", flush=True)
        s2 = verify_s2(s2_dir)
        tokenizer = NativeTextAudit(text_dir)
        inputs = {"s1_manifest": identity(s1_manifest), "historical_audit": identity(historical_audit),
                  "s2_manifest": identity(s2_dir / "manifest.json")}
        inputs.update({"tokenizer:" + k: v for k, v in tokenizer.inputs.items()})
        binding = {"invocation": requested, "inputs": inputs, "code": code, "source_s2_seal": s2["seal_sha256"],
                   "max_sequence_tokens": max_sequence_tokens, "native_text": "empty system; exact Samsone normalization; ' answer: '; separate complete answer+EOS; pruned34111; audio/SEP52"}
        resolutions = audit_paths(historical_audit)
        s2_mapping = json.loads((s2_dir / "audio_path_map.json").read_text(encoding="utf-8"))
        auditor = AudioAuditor()
        db = sqlite3.connect(str(stage / ".work.sqlite"))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("CREATE TABLE views (fp TEXT PRIMARY KEY, key TEXT, hash TEXT)")
        db.execute("CREATE TABLE questions (identity TEXT PRIMARY KEY, path TEXT, gold TEXT)")
        counts, by_stage, kept, views, issues, histogram = [Counter() for _ in range(6)]
        s1_counts = Counter()
        stats = {"duplicates": 0, "rows": 0, "candidate_index": 0, "over_limit_candidates": 0,
                 "token_errors": 0, "candidate_max_sequence_tokens": 0}
        used = set()
        names = ("train.jsonl", "audio_path_map.jsonl", "provenance.jsonl", "duplicates.jsonl", "issues.jsonl")
        from contextlib import ExitStack
        with ExitStack() as stack:
            handles = {n: stack.enter_context((stage / n).open("w", encoding="utf-8", newline="\n")) for n in names}
            tsv_handle = stack.enter_context((stage / "resolved_paths.tsv").open("w", encoding="utf-8", newline=""))
            writer = csv.DictWriter(tsv_handle, fieldnames=TSV_FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()

            def candidate(raw, source_stage, index):
                source = origin(source_stage, index, raw)
                record = {"candidate_index": stats["candidate_index"], "origin": source, "original_metadata": raw}
                stats["candidate_index"] += 1
                counts[source_stage] += 1
                row = None
                try:
                    if source_stage == "s1":
                        validate_s1(raw)
                        entries = resolutions.get(raw["audio_path"], set())
                        if len(entries) != 1 or next(iter(entries))[0] != "exists" or not next(iter(entries))[1]:
                            raise ValueError("missing/conflicting/unsuccessful historical audio reference: " + raw["audio_path"])
                        path = next(iter(entries))[1]
                    else:
                        path = resolve_audio(raw, s2_mapping)
                    info = auditor.check(path)
                    if Path(info["resolved_path"]).is_relative_to(resolved):
                        raise ValueError("output contains a referenced audio input")
                    key = f"s1:audiomcq:{index}" if source_stage == "s1" else "s2:" + raw["sample_key"]
                    row = {"schema_version": FORMAT, "sample_key": key, "id": key,
                           **fields(raw, source_stage), "audio_mode": "single_verified_original_recording",
                           "resolved_path": info["resolved_path"], "origin": source, "original_metadata": raw}
                    fp, question, gold = signatures(row)
                    previous = db.execute("SELECT path,gold FROM questions WHERE identity=?", (question,)).fetchone()
                    if previous and previous != (row["resolved_path"], gold):
                        raise ValueError("same source question/options has conflicting recording or gold: " + str(previous))
                    db.execute("INSERT OR IGNORE INTO questions VALUES (?,?,?)", (question, row["resolved_path"], gold))
                    try:
                        row["text_audit"] = dict(tokenizer.check(raw["input"], raw["answer"]))
                    except (ValueError, KeyError) as error:
                        stats["token_errors"] += 1
                        raise ValueError("native text tokenization failed: " + str(error)) from error
                    length = row["text_audit"]["sequence_tokens"]
                    stats["candidate_max_sequence_tokens"] = max(stats["candidate_max_sequence_tokens"], length)
                    if length > max_sequence_tokens:
                        stats["over_limit_candidates"] += 1
                        raise ValueError(f"native sequence {length} exceeds {max_sequence_tokens}; no truncation permitted")
                    row["dedup_key"] = fp
                    prior = db.execute("SELECT key,hash FROM views WHERE fp=?", (fp,)).fetchone()
                    record["candidate"] = row
                    if source_stage == "s1" and prior:
                        record.update(action="duplicate", target_sample_key=prior[0], target_row_sha256=prior[1])
                        stats["duplicates"] += 1
                        line(handles["duplicates.jsonl"], record)
                    else:
                        row_hash = digest(row)
                        line(handles["train.jsonl"], row)
                        line(handles["audio_path_map.jsonl"], mapping_entry(row))
                        writer.writerow(tsv_entry(row))
                        db.execute("INSERT OR IGNORE INTO views VALUES (?,?,?)", (fp, key, row_hash))
                        record.update(action="retained", target_sample_key=key, target_row_sha256=row_hash)
                        by_stage[source_stage] += 1
                        kept[row["source_dataset"]] += 1
                        views[row["view"]] += 1
                        histogram[str(length)] += 1
                        used.add(row["resolved_path"])
                        stats["rows"] += 1
                except (ValueError, OSError, KeyError, TypeError) as error:
                    message = type(error).__name__ + ": " + str(error)
                    if "exceeds" in message and "no truncation permitted" in message:
                        kind = "native_sequence_over_limit"
                    elif "native text tokenization failed" in message:
                        kind = "native_text_error"
                    elif "historical audio reference" in message:
                        kind = "historical_mapping_error"
                    elif "conflicting recording or gold" in message:
                        kind = "recording_or_gold_conflict"
                    elif isinstance(error, OSError) or "regular nonempty file" in message:
                        kind = "audio_file_stat_error"
                    else:
                        kind = "metadata_error"
                    record.update(action="blocked", issue_kind=kind, error=message)
                    if row is not None:
                        record["candidate"] = row
                    issues[kind] += 1
                    line(handles["issues.jsonl"], record)
                line(handles["provenance.jsonl"], record)

            for index, raw in enumerate(iter_rows(s2_dir / "train.json")):
                candidate(raw, "s2", index)
                if (index + 1) % progress_every == 0:
                    print(f"[ac-avqa] S2 {index+1:,}/{s2['rows']:,}", flush=True)
            for index, raw in enumerate(iter_rows(s1_manifest)):
                label = raw.get("source_dataset") or raw.get("source")
                s1_counts[label] += 1
                if raw.get("source") == "audiomcq":
                    candidate(raw, "s1", index)
                elif raw.get("source") != "reasonaqa_oneaudio" or label != "reasonaqa_oneaudio":
                    raise ValueError(f"unregistered historical S1 source at row {index}: {label}")
                if (index + 1) % progress_every == 0:
                    db.commit()
                    print(f"[ac-avqa] S1 scanned {index+1:,}; AC={counts['s1']:,}; novel={by_stage['s1']:,}; duplicate={stats['duplicates']:,}", flush=True)
            for handle in (*handles.values(), tsv_handle):
                sync(handle)
        lengths = {"status": "PASS" if not stats["over_limit_candidates"] and not stats["token_errors"] else "BLOCKED",
                   "max_sequence_tokens": max_sequence_tokens, "over_limit_candidates": stats["over_limit_candidates"],
                   "token_errors": stats["token_errors"], "candidate_max_sequence_tokens": stats["candidate_max_sequence_tokens"],
                   "retained_max_sequence_tokens": max(map(int, histogram), default=0), "retained_histogram": dict(histogram),
                   "truncated_rows": 0, "scope": "all candidate rows checked unless mapping/metadata/conflict failed first"}
        write_json(stage / "token_length_report.json", lengths)
        blocked = sum(issues.values())
        report = {"status": "PASS" if not blocked else "BLOCKED", "binding": binding, "policy": POLICY,
                  "rows": stats["rows"], "input_s2_rows": s2["rows"], "input_s1_audiomcq_rows": counts["s1"],
                  "input_s1_counts": dict(s1_counts), "candidate_by_stage": dict(counts), "retained_by_stage": dict(by_stage),
                  "source_counts": dict(kept), "view_counts": dict(views), "duplicates": stats["duplicates"],
                  "blocked_candidates": blocked, "blocked_by_reason": dict(issues), "unique_audio_files": len(used),
                  "unique_audio_bytes": sum(auditor.cache[p]["stat"]["bytes"] for p in used),
                  "decode_status": "NOT_CHECKED", "audio_content_read": False, "training_adapter_implemented": False,
                  "current_s2_only_loader_compatible": False, "reasonaqa_rows_retained": 0}
        write_json(stage / "dataset_report.json", report)
        if s1_counts != Counter(expected):
            raise ValueError(f"historical S1 source counts differ: {dict(s1_counts)} != {dict(expected)}")
        if counts["s2"] != s2["rows"] or counts["s1"] + s1_counts["reasonaqa_oneaudio"] != sum(s1_counts.values()):
            raise ValueError("source candidate denominator differs")
        if stats["rows"] + stats["duplicates"] + blocked != sum(counts.values()):
            raise ValueError("candidate accounting differs")
        if blocked or not stats["rows"]:
            raise ValueError(f"{blocked} candidates blocked; no dataset published; see {stage / 'issues.jsonl'}")
        auditor.recheck()
        tokenizer.recheck()
        if verify_s2(s2_dir)["seal_sha256"] != binding["source_s2_seal"]:
            raise ValueError("source S2 dataset changed")
        for item in inputs.values():
            if identity(item["path"]) != item:
                raise ValueError("source input changed: " + item["path"])
        if source_identity() != code:
            raise ValueError("preparation code changed")
        with (stage / "audio_audit.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for path in sorted(used):
                line(handle, auditor.cache[path])
            sync(handle)
        db.close()
        db = None
        (stage / ".work.sqlite").unlink()
        seal = {"format": FORMAT, "status": "PASS", "rows": stats["rows"], "binding": binding, "policy": POLICY,
                "decode_status": "NOT_CHECKED", "audio_content_read": False,
                "files": {name: {"bytes": (stage / name).stat().st_size, "sha256": sha256_file(stage / name)} for name in FILES}}
        seal["seal_sha256"] = digest(seal)
        write_json(stage / "manifest.json", seal)
        verify_dataset(stage)
        publish(stage, output)
        print(canonical({"event": "MERGED_MANIFEST_PASS", "output": str(output), "rows": stats["rows"],
                         "duplicates": stats["duplicates"], "audio_decode": "NOT_CHECKED", "training_adapter": "REQUIRED"}), flush=True)
        return seal
    except BaseException:
        if stage is not None and stage.exists():
            original_traceback = traceback.format_exc()
            try:
                report_path = stage / "dataset_report.json"
                if report_path.is_file():
                    failed = json.loads(report_path.read_text(encoding="utf-8"))
                    failed.update(status="FAILED", output_not_published=True)
                    write_json(report_path, failed)
                write_json(stage / "failure.json", {"status": "FAILED", "traceback": original_traceback, "output_not_published": True})
            except Exception as diagnostic_error:
                print(f"failure diagnostics could not be written: {diagnostic_error}", file=sys.stderr)
        raise
    finally:
        if db is not None:
            db.close()
        if lock.exists():
            current = lock.stat()
            if (current.st_dev, current.st_ino) == (owner.st_dev, owner.st_ino):
                lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-manifest", type=Path, default=Path(BASE + "/data/Mizar/s1_stage1_hybrid_filtered.json"))
    parser.add_argument("--historical-audit", type=Path, default=Path(BASE + "/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv"))
    parser.add_argument("--s2-dir", type=Path, default=Path(BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"))
    parser.add_argument("--text-model-dir", type=Path, default=Path(BASE + "/models/SmolLM2"))
    parser.add_argument("--output-dir", type=Path, default=Path(BASE + "/data/Mizar/ac_full_avqa_merged_v1"))
    parser.add_argument("--max-sequence-tokens", type=int, default=500)
    parser.add_argument("--progress-every", type=int, default=10000)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-args", action="store_true")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.check_args:
        print(canonical({"mode": "CPU_ONLY", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         "policy": POLICY, "decoding": "NOT_CHECKED", "no_model_weights": True}))
        return 0
    try:
        if args.verify_only:
            seal = verify_dataset(args.output_dir, check_inputs=True)
            print(canonical({"event": "MERGED_MANIFEST_VERIFIED", "rows": seal["rows"], "output": str(args.output_dir)}))
        else:
            prepare(args.s1_manifest, args.historical_audit, args.s2_dir, args.text_model_dir, args.output_dir,
                    max_sequence_tokens=args.max_sequence_tokens, progress_every=args.progress_every)
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
