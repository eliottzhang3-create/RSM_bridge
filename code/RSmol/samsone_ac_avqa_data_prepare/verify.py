"""Streaming metadata/provenance verification without tokenizer, model or audio reads."""
from __future__ import annotations

from collections import Counter
import csv
from itertools import zip_longest
from pathlib import Path
import sqlite3
import tempfile

from mizar_s3_data_prepare.io_utils import digest, identity, iter_rows, loads, sha256_file
from samsone_s2_data_prepare.audio import AudioAuditor
from .schema import FILES, FORMAT, POLICY, signatures, validate_envelope

TSV_FIELDS = ("sample_key", "source_stage", "source_row_index", "source_dataset", "resolved_path")


def mapping_entry(row):
    return {"sample_key": row["sample_key"], "resolved_path": row["resolved_path"],
            "audio_mode": row["audio_mode"], "row_sha256": digest(row)}


def tsv_entry(row):
    return {"sample_key": row["sample_key"], "source_stage": row["origin"]["stage"],
            "source_row_index": str(row["origin"]["source_row_index"]),
            "source_dataset": row["source_dataset"], "resolved_path": row["resolved_path"]}


def records(path):
    return iter_rows(path) if Path(path).stat().st_size else iter(())


def verify_dataset(root, *, check_audio=True, check_inputs=False):
    root = Path(root).resolve(strict=True)
    seal = loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (seal.get("format") != FORMAT or seal.get("status") != "PASS" or seal.get("policy") != POLICY
            or seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"})
            or set(seal.get("files", {})) != set(FILES) or seal.get("decode_status") != "NOT_CHECKED"
            or seal.get("audio_content_read") is not False):
        raise ValueError("invalid merged manifest/seal/policy")
    for name, expected in seal["files"].items():
        p = root / name
        if not p.is_file() or p.stat().st_size != expected["bytes"] or sha256_file(p) != expected["sha256"]:
            raise ValueError("merged artifact changed: " + name)
    report = loads((root / "dataset_report.json").read_text(encoding="utf-8"))
    lengths = loads((root / "token_length_report.json").read_text(encoding="utf-8"))
    if (report.get("status") != "PASS" or report.get("binding") != seal["binding"] or report.get("policy") != POLICY
            or report.get("rows") != seal["rows"] or report.get("blocked_candidates") != 0
            or report.get("decode_status") != "NOT_CHECKED" or report.get("audio_content_read") is not False
            or lengths.get("over_limit_candidates") != 0 or lengths.get("token_errors") != 0
            or (root / "issues.jsonl").stat().st_size):
        raise ValueError("merged reports contradict publication")
    if check_inputs:
        for item in seal["binding"]["inputs"].values():
            if identity(item["path"]) != item:
                raise ValueError("original input changed: " + item["path"])
        from samsone_s2_data_prepare.prepare import verify_dataset as verify_s2
        original_s2 = verify_s2(seal["binding"]["invocation"]["s2_dir"], check_audio=False)
        if original_s2["seal_sha256"] != seal["binding"]["source_s2_seal"]:
            raise ValueError("original filtered S2 seal changed")
    audio = {}
    for item in records(root / "audio_audit.jsonl"):
        path = item["resolved_path"]
        if (path in audio or not Path(path).is_absolute() or item.get("decode_status") != "NOT_CHECKED"
                or item.get("audio_content_read") is not False or item.get("check_type") != "regular_nonempty_file_stat_only"):
            raise ValueError("invalid/duplicate audio file metadata")
        if check_audio:
            AudioAuditor.verify_saved_stat(path, item["stat"])
        audio[path] = item
    kept, stages, views, histogram, used = Counter(), Counter(), Counter(), Counter(), set()
    with tempfile.TemporaryDirectory(prefix="merged-manifest-verify-") as temp:
        db = sqlite3.connect(str(Path(temp) / "verify.sqlite"))
        try:
            db.execute("CREATE TABLE rows (key TEXT PRIMARY KEY, hash TEXT, origin TEXT, dedup TEXT, raw TEXT, path TEXT, gold TEXT)")
            db.execute("CREATE TABLE questions (identity TEXT PRIMARY KEY, path TEXT, gold TEXT)")
            db.execute("CREATE TABLE origins (stage TEXT, idx INTEGER, PRIMARY KEY(stage,idx))")
            with (root / "resolved_paths.tsv").open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if reader.fieldnames != list(TSV_FIELDS):
                    raise ValueError("invalid merged TSV schema")
                last = {"s2": -1, "s1": -1}
                saw_s1 = False
                for row, mapped, tsv in zip_longest(records(root / "train.jsonl"), records(root / "audio_path_map.jsonl"), reader):
                    if row is None or mapped is None or tsv is None:
                        raise ValueError("train/map/TSV row coverage differs")
                    validate_envelope(row)
                    stage, idx = row["origin"]["stage"], row["origin"]["source_row_index"]
                    if idx <= last[stage] or (saw_s1 and stage == "s2") or (stage == "s2" and idx != stages["s2"]):
                        raise ValueError("retained input stage/order changed")
                    last[stage] = idx
                    saw_s1 |= stage == "s1"
                    if mapped != mapping_entry(row) or tsv != tsv_entry(row) or row["resolved_path"] not in audio:
                        raise ValueError("training row lacks matching audio map/TSV/audit")
                    text = row["text_audit"]
                    total = text["sequence_tokens"]
                    if (type(total) is not int or total != 52 + text["prompt_tokens"] + text["answer_tokens_including_eos"]
                            or text["audio_sep_prefix_tokens"] != 52 or text["prompt_tokens"] <= 0
                            or text["answer_tokens_including_eos"] <= 0 or total > seal["binding"]["max_sequence_tokens"]):
                        raise ValueError("invalid native token lengths")
                    _, question, gold = signatures(row)
                    prior = db.execute("SELECT path,gold FROM questions WHERE identity=?", (question,)).fetchone()
                    if prior and prior != (row["resolved_path"], gold):
                        raise ValueError("retained question/options has conflicting recording or gold")
                    db.execute("INSERT OR IGNORE INTO questions VALUES (?,?,?)", (question, row["resolved_path"], gold))
                    try:
                        db.execute("INSERT INTO rows VALUES (?,?,?,?,?,?,?)", (row["sample_key"], digest(row), digest(row["origin"]),
                                   row["dedup_key"], digest(row["original_metadata"]), row["resolved_path"], gold))
                    except sqlite3.IntegrityError as e:
                        raise ValueError("duplicate merged sample identity") from e
                    kept[row["source_dataset"]] += 1
                    stages[stage] += 1
                    views[row["view"]] += 1
                    histogram[str(total)] += 1
                    used.add(row["resolved_path"])
            candidates, duplicates = Counter(), 0
            duplicate_stream = iter(records(root / "duplicates.jsonl"))
            previous = {"s1": -1, "s2": -1}
            for number, provenance in enumerate(records(root / "provenance.jsonl")):
                source, raw = provenance["origin"], provenance["original_metadata"]
                stage, idx = source["stage"], source["source_row_index"]
                if (stage not in previous or type(idx) is not int or idx <= previous[stage]
                        or provenance.get("candidate_index") != number or source["source_record_sha256"] != digest(raw)):
                    raise ValueError("invalid candidate provenance/order")
                previous[stage] = idx
                try:
                    db.execute("INSERT INTO origins VALUES (?,?)", (stage, idx))
                except sqlite3.IntegrityError as e:
                    raise ValueError("duplicate original candidate") from e
                target = db.execute("SELECT hash,origin,dedup,raw,path,gold FROM rows WHERE key=?",
                                    (provenance["target_sample_key"],)).fetchone()
                if not target or provenance["target_row_sha256"] != target[0]:
                    raise ValueError("provenance refers to missing/changed retained row")
                candidate = provenance["candidate"]
                validate_envelope(candidate)
                if candidate["origin"] != source or candidate["original_metadata"] != raw:
                    raise ValueError("candidate provenance does not preserve original")
                if (candidate["dedup_key"] != target[2] or candidate["resolved_path"] != target[4]
                        or signatures(candidate)[2] != target[5]):
                    raise ValueError("duplicate is not the exact same training view/recording")
                if provenance["action"] == "retained":
                    if digest(candidate) != target[0] or digest(source) != target[1] or digest(raw) != target[3]:
                        raise ValueError("retained original row differs")
                elif provenance["action"] == "duplicate":
                    if stage != "s1" or next(duplicate_stream, None) != provenance:
                        raise ValueError("duplicate provenance or S2 preservation differs")
                    duplicates += 1
                else:
                    raise ValueError("unpublished candidate in successful dataset")
                candidates[stage] += 1
            if next(duplicate_stream, None) is not None:
                raise ValueError("extra duplicate records")
            rows = sum(kept.values())
            if (rows != seal["rows"] or rows + duplicates != sum(candidates.values())
                    or dict(kept) != report["source_counts"] or dict(stages) != report["retained_by_stage"]
                    or dict(views) != report["view_counts"] or duplicates != report["duplicates"]
                    or dict(candidates) != report["candidate_by_stage"] or stages["s2"] != report["input_s2_rows"]
                    or candidates["s1"] != report["input_s1_audiomcq_rows"] or used != set(audio)
                    or len(audio) != report["unique_audio_files"] or dict(histogram) != lengths["retained_histogram"]
                    or max(map(int, histogram)) != lengths["retained_max_sequence_tokens"]
                    or sum(x["stat"]["bytes"] for x in audio.values()) != report["unique_audio_bytes"]
                    or report["input_s1_counts"] != seal["binding"]["invocation"]["expected_s1_counts"]
                    or report["input_s1_audiomcq_rows"] != sum(report["input_s1_counts"].values()) - report["input_s1_counts"].get("reasonaqa_oneaudio", 0)):
                raise ValueError("merged coverage/counts/inventory differ")
        finally:
            db.close()
    return seal


def iter_training_records(root):
    """New-format adapter boundary: verified rows with input/answer/resolved_path."""
    verify_dataset(root)
    yield from records(Path(root) / "train.jsonl")
