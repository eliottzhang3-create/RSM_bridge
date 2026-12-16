"""Streaming semantic verification; no tokenizer, model or audio-content imports."""
from __future__ import annotations

import csv
from itertools import zip_longest
from pathlib import Path
import re
import sqlite3
import tempfile

from .audio import AudioAuditor
from .audit import Summary
from .io_utils import digest, identity, iter_rows, loads, sha256_file
from .schema import FILES, FORMAT, POLICY, Excluded, transform, validate_envelope


def verify_dataset(root, *, check_inputs=False):
    from .prepare import (TSV_FIELDS, event, mapping_entry, question_consistency, records,
                          source_identity, tsv_entry, audit_paths, resolve_reference, identity_unchanged)
    root = Path(root).resolve(strict=True)
    seal = loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (seal.get("format") != FORMAT or seal.get("status") != "PASS" or seal.get("policy") != POLICY
            or seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"})
            or set(seal.get("files", {})) != set(FILES) or seal.get("audio_content_read") is not False
            or seal.get("decode_status") != "NOT_CHECKED" or seal.get("waveform_processing") != "NOT_RUN"):
        raise ValueError("invalid SPRI Stage 1 manifest/seal/policy")
    for name, saved in seal["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != saved["bytes"] or sha256_file(path) != saved["sha256"]:
            raise ValueError("prepared artifact changed: " + name)
    binding = seal["binding"]
    invocation = binding["invocation"]
    seed, limit = invocation["seed"], invocation["max_sequence_tokens"]
    if type(seed) is not int or seed < 0 or type(limit) is not int or limit <= 52:
        raise ValueError("invalid sealed seed/token limit")
    report = loads((root / "dataset_report.json").read_text(encoding="utf-8"))
    choices = loads((root / "choice_distribution.json").read_text(encoding="utf-8"))
    lengths = loads((root / "token_length_report.json").read_text(encoding="utf-8"))
    if (report.get("status") != "PASS" or report.get("binding") != binding or report.get("policy") != POLICY
            or report.get("audio_content_read") is not False or report.get("decode_status") != "NOT_CHECKED"
            or report.get("waveform_processing") != "NOT_RUN" or report.get("blocked_rows") != 0
            or report.get("duplicates_removed") != 0 or report.get("expected_source_counts_match") is not True
            or report.get("training_adapter_implemented") is not False or report.get("existing_training_loader_compatible") is not False
            or (root / "issues.jsonl").stat().st_size):
        raise ValueError("reports contradict successful metadata-only publication")
    mappings, originals = None, None
    if check_inputs:
        if source_identity() != binding["code"]:
            raise ValueError("preparation code changed since publication")
        for saved in binding["inputs"].values():
            if not identity_unchanged(saved):
                raise ValueError("original metadata/tokenizer input changed: " + saved["path"])
        mappings = audit_paths(invocation["historical_audit"])
        originals = iter(iter_rows(invocation["s1_manifest"]))
    audio = {}
    for item in records(root / "audio_audit.jsonl"):
        path = item["resolved_path"]
        if (path in audio or not Path(path).is_absolute() or item.get("audio_content_read") is not False
                or item.get("decode_status") != "NOT_CHECKED" or item.get("check_type") != "regular_nonempty_file_stat_only"):
            raise ValueError("invalid/duplicate stat-only original-audio audit")
        AudioAuditor.verify_saved_stat(path, item["stat"])
        audio[path] = item
    summary, used = Summary(), set()
    retained = iter(records(root / "train.jsonl"))
    excluded = iter(records(root / "excluded.jsonl"))
    map_rows = iter(records(root / "audio_path_map.jsonl"))
    with tempfile.TemporaryDirectory(prefix="spri-s1-verify-") as temp:
        db = sqlite3.connect(str(Path(temp) / "questions.sqlite"))
        try:
            db.execute("CREATE TABLE questions (key TEXT PRIMARY KEY, path TEXT, gold INTEGER)")
            db.execute("CREATE TABLE samples (key TEXT PRIMARY KEY)")
            with (root / "resolved_paths.tsv").open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if reader.fieldnames != list(TSV_FIELDS):
                    raise ValueError("invalid resolved-path TSV columns")
                for index, provenance in enumerate(records(root / "provenance.jsonl")):
                    if provenance.get("source_row_index") != index:
                        raise ValueError("input provenance must cover every original row once, in order")
                    action = provenance["action"]
                    row, reason, disagreement = None, None, False
                    if action == "retained":
                        row = next(retained, None)
                        if row is None:
                            raise ValueError("missing retained row")
                        validate_envelope(row, seed)
                        raw = row["original_metadata"]
                        if provenance != event(raw, index, action, row=row) or row["origin"]["source_row_index"] != index:
                            raise ValueError("retained origin/provenance changed")
                        if next(map_rows, None) != mapping_entry(row) or next(reader, None) != tsv_entry(row):
                            raise ValueError("train/map/TSV identity or coverage differs")
                        path = row["resolved_path"]
                        if path not in audio:
                            raise ValueError("retained row lacks an original-audio stat audit")
                        if mappings is not None:
                            resolved = Path(resolve_reference(row["audio_reference"], mappings)).resolve(strict=True)
                            if resolved != Path(path).resolve(strict=True):
                                raise ValueError("retained recording differs from original historical mapping")
                        used.add(path)
                        disagreement = question_consistency(db, row)
                        try:
                            db.execute("INSERT INTO samples VALUES (?)", (row["sample_key"],))
                        except sqlite3.IntegrityError as error:
                            raise ValueError("duplicate original sample identity") from error
                        token = row["text_audit"]
                        for name in ("prompt_tokens", "answer_tokens_including_eos", "sequence_tokens"):
                            if type(token.get(name)) is not int or token[name] <= 0:
                                raise ValueError("invalid native token counts")
                        if (token.get("audio_sep_prefix_tokens") != 52 or token["sequence_tokens"] != 52 + token["prompt_tokens"] + token["answer_tokens_including_eos"]
                                or token["sequence_tokens"] > limit
                                or any(not isinstance(token.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", token[name])
                                       for name in ("prompt_token_ids_sha256", "answer_token_ids_sha256"))):
                            raise ValueError("invalid native text audit/length bound")
                    elif action == "excluded":
                        entry = next(excluded, None)
                        if entry is None:
                            raise ValueError("missing exclusion provenance")
                        raw, reason = entry["original_metadata"], entry["reason"]
                        if entry != {**provenance, "original_metadata": raw} or provenance != event(raw, index, action, reason=reason):
                            raise ValueError("excluded original metadata/provenance differs")
                        try:
                            transform(raw, seed)
                        except Excluded as error:
                            if error.reason != reason:
                                raise ValueError("exclusion reason differs from actual selection") from error
                        else:
                            raise ValueError("eligible original row was improperly excluded")
                    else:
                        raise ValueError("blocked/unknown action in a published dataset")
                    if originals is not None and next(originals, None) != raw:
                        raise ValueError("candidate coverage differs from actual original metadata")
                    summary.add(raw, action, row, reason, annotation_disagreement=disagreement)
                    if index and index % 10000 == 0:
                        db.commit()
                if any(next(stream, None) is not None for stream in (retained, excluded, map_rows, reader)):
                    raise ValueError("extra retained/excluded/map/TSV rows")
                if originals is not None and next(originals, None) is not None:
                    raise ValueError("actual input has additional unaccounted rows")
        finally:
            db.close()
    snapshot = summary.snapshot()
    if (any(report.get(k) != value for k, value in snapshot.items()) or snapshot["rows"] != seal["rows"] or snapshot["rows"] <= 0
            or snapshot["input_rows"] != snapshot["rows"] + snapshot["excluded_rows"]
            or snapshot["input_source_counts"] != invocation["expected_s1_counts"]
            or choices != summary.choice_report() or lengths != summary.length_report(limit)
            or used != set(audio) or report.get("unique_audio_files") != len(audio)
            or report.get("unique_audio_bytes") != sum(v["stat"]["bytes"] for v in audio.values())):
        raise ValueError("row accounting, label distributions, token reports or audio inventory differ")
    if check_inputs:
        for saved in binding["inputs"].values():
            if not identity_unchanged(saved):
                raise ValueError("source metadata/tokenizer changed while verifying")
    return seal


def iter_training_records(root):
    """New-format adapter boundary; does not make old trainers compatible."""
    verify_dataset(root)
    yield from iter_rows(Path(root) / "train.jsonl")
