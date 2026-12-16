"""Restore full QA/captions/CoT; retain prepared choices; exclude only dual-audio ReasonAQA."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import uuid

from samsone_spri_stage1_data_prepare.io_utils import canonical, digest, identity, loads, publish, sha256_file, sync, write_json
from samsone_spri_stage1_data_prepare.schema import BASE, multi_audio_reason, source_label
from samsone_spri_stage1_manifest_filter import filter as previous

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
FORMAT = "samsone134m_spri_stage1_full_single_reasonaqa_original_cot_v4"
STREAM_FILES = ("train.jsonl", "train.offsets.u64", "audio_path_map.jsonl", "resolved_paths.tsv",
                "provenance.jsonl", "excluded.jsonl", "issues.jsonl", "audio_inventory.jsonl")
FILES = STREAM_FILES + ("dataset_report.json",)
BOUNDARY = {"audio_content_read": False, "audio_stat_run": False, "audio_length_audit": "NOT_RUN_BY_REQUEST",
            "decode_status": "NOT_CHECKED", "waveform_processing": "NOT_RUN", "tokenization": "NOT_RUN_BY_REQUEST",
            "length_filter_applied": False, "truncated_rows": 0}
POLICY = {
    "coverage": "one decision per v2 original source_row_index in original order; v3 supplies existing non-CoT prepared rows, never concatenate whole overlapping datasets",
    "exclude": "ReasonAQA only: original-reference/caption or question two-audio rule inherited from v2; all AudioMCQ records retained",
    "restore": "ReasonAQA open QA/captions and original complete AudioMCQ CoT targets; no answer-only substitution",
    "choices": "reuse v3 ReasonAQA question/choice permutation/gold verbatim; AudioMCQ original order; no new shuffling",
    "duplicates": "each original row index+original-record digest exactly once; distinct original rows and direct/CoT views retained, no content/audio-ID deduplication",
    "audio": "saved v2 mappings/stat metadata plus original successful resolved-path TSV only; no original-audio open/stat/hash/decode/copy",
    "text": "preserve prepared or original input/answer strings; reuse token audit only for unchanged input/answer; other token/length checks deferred",
}
CAPTIONS = {"AudioCaps.json", "Clotho.json"}
OPEN_QA = {"AudioCaps-Detail.json", "Clotho-Detail.json"}


def emit(event, **values):
    print(canonical({"event": event, **values}), flush=True)


def source_identity():
    paths = [*PACKAGE.glob("*.py"), ROOT / "merge_samsone_spri_stage1_manifest.sh"]
    paths += list((ROOT / "samsone_spri_stage1_manifest_filter").glob("*.py"))
    paths += [ROOT / "filter_samsone_spri_stage1_manifest.sh"]
    paths += [ROOT / "samsone_spri_stage1_data_prepare" / n for n in ("__init__.py", "io_utils.py", "audit.py", "schema.py")]
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n").hex()) for p in sorted(paths)}


def records(path):
    with Path(path).open("rb") as handle:
        for line in handle:
            if not line.strip() or not line.endswith(b"\n"):
                raise ValueError("invalid/unterminated metadata JSONL line: " + str(path))
            yield loads(line), line


def portable_audio(path):
    # String identity only: never resolve/stat a recording to compare mount aliases.
    for prefix in ("/hpc_stor03/sjtu_home/jinwei.zhang/", "/mnt/cloudstorfs/sjtu_home/jinwei.zhang/"):
        if path.startswith(prefix):
            return "<jinwei_shared_home>/" + path[len(prefix):]
    return path


def mapping_table(path):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"field", "raw_path", "status", "resolved_path"} <= set(reader.fieldnames or ()):
            raise ValueError("historical TSV needs field/raw_path/status/resolved_path")
        for row in reader:
            if row["status"] == "exists" and row["field"] in {"audio_path", "filepath1_original"}:
                resolved = row["resolved_path"]
                key = row["field"], row["raw_path"]
                if not resolved or not Path(resolved).is_absolute():
                    table[key] = None
                    continue
                if key not in table:
                    table[key] = resolved
                elif table[key] is not None and portable_audio(table[key]) != portable_audio(resolved):
                    # Validate only references actually restored. An excluded
                    # ReasonAQA row need not have a usable single-audio mapping.
                    table[key] = None
    return table


def context(v2_dir, v3_dir, historical_audit=None):
    v2, v3 = Path(v2_dir).resolve(strict=True), Path(v3_dir).resolve(strict=True)
    emit("SPRI_S1_MERGE_CHECK_V2_METADATA", input=str(v2))
    seal2, report2, stamps2 = previous._load_parent(v2)
    emit("SPRI_S1_MERGE_CHECK_V3_METADATA", input=str(v3))
    seal3 = previous._json(v3, "manifest.json")
    if (seal3.get("format") != previous.FORMAT or seal3.get("status") != "PASS" or seal3.get("policy") != previous.POLICY
            or seal3.get("seal_sha256") != digest({k: v for k, v in seal3.items() if k != "seal_sha256"})
            or seal3["binding"]["parent_seal_sha256"] != seal2["seal_sha256"]
            or seal3["binding"]["parent_binding"] != seal2["binding"]):
        raise ValueError("v3 does not belong to this successfully sealed v2")
    stamps3 = previous._check_files(v3, seal3, previous.FILES)
    report3 = previous._json(v3, "dataset_report.json")
    if report3.get("status") != "PASS" or report3.get("rows") != seal3["rows"] or report3.get("binding") != seal3["binding"]:
        raise ValueError("v3 report contradicts seal")
    audit = Path(historical_audit or seal2["binding"]["invocation"]["historical_audit"]).resolve(strict=True)
    if audit.suffix.lower() != ".tsv":
        raise ValueError("historical mapping input must be metadata .tsv")
    audit_identity = identity(audit)
    expected = seal2["binding"]["inputs"]["historical_audit"]
    if any(audit_identity[k] != expected[k] for k in ("bytes", "sha256")):
        raise ValueError("historical mapping TSV differs from v2's bound successful-resolution input")
    known = {}
    for item, _ in records(v2 / "audio_audit.jsonl"):
        key = portable_audio(item["resolved_path"])
        if key in known and any(known[key]["stat"][k] != item["stat"][k] for k in ("bytes", "mtime_ns")):
            raise ValueError("conflicting saved audio metadata")
        known.setdefault(key, item)
    return {"v2": v2, "v3": v3, "seal2": seal2, "seal3": seal3, "report2": report2, "report3": report3,
            "stamps2": stamps2, "stamps3": stamps3, "audit": audit, "audit_identity": audit_identity,
            "mappings": mapping_table(audit), "known": known}


def unchanged(ctx):
    for root, stamps, seal in ((ctx["v2"], ctx["stamps2"], ctx["seal2"]), (ctx["v3"], ctx["stamps3"], ctx["seal3"])):
        previous._unchanged(root, stamps)
        if previous._json(root, "manifest.json") != seal:
            raise ValueError("parent seal changed during merge")
    current = identity(ctx["audit"])
    if any(current[k] != ctx["audit_identity"][k] for k in ("bytes", "sha256")):
        raise ValueError("historical metadata mapping changed during merge")


class Streams:
    def __init__(self, root, stack, verify):
        self.verify = verify
        self.handles = {name: stack.enter_context((root / name).open("rb" if verify else "xb")) for name in STREAM_FILES}

    def write(self, name, data):
        if self.verify:
            if self.handles[name].read(len(data)) != data:
                raise ValueError("merged artifact differs from exact source coverage: " + name)
        else:
            self.handles[name].write(data)

    def json(self, name, value):
        self.write(name, (canonical(value) + "\n").encode("utf-8"))

    def finish(self):
        for name, handle in self.handles.items():
            if self.verify:
                if handle.read(1):
                    raise ValueError("extra merged artifact bytes: " + name)
            else:
                sync(handle)


def original_reference(raw):
    field = "filepath1_original" if raw["source"] == "reasonaqa_oneaudio" else "audio_path"
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing original recording reference: " + field)
    return {"field": field, "raw_path": value.strip()}


def restored_row(raw, index, ctx, old_row=None):
    for name in ("input", "answer"):
        if not isinstance(raw.get(name), str) or not raw[name].strip():
            raise ValueError("missing original text: " + name)
    source = source_label(raw)
    is_audio = raw["source"] == "audiomcq"
    if is_audio:
        view = raw.get("stageE_variant")
        if view not in {"audiomcq_mcq", "audiomcq_cot"}:
            raise ValueError("unregistered AudioMCQ original view")
    else:
        subtype = raw.get("subtype")
        if subtype not in CAPTIONS | OPEN_QA:
            raise ValueError("unregistered restored ReasonAQA open/caption subtype")
        view = "reasonaqa_caption" if subtype in CAPTIONS else "reasonaqa_open_qa"
    reference = original_reference(raw)
    path = old_row["resolved_path"] if old_row else ctx["mappings"].get((reference["field"], reference["raw_path"]))
    if not path:
        raise ValueError("missing/conflicting saved successful mapping: " + repr(reference))
    if portable_audio(path) in ctx["known"]:
        path = ctx["known"][portable_audio(path)]["resolved_path"]
    choices, letter = raw.get("choices", []), raw.get("gold_letter")
    gold = raw.get("gold_option_index")
    if gold is None and isinstance(letter, str) and len(letter) == 1 and letter in "abcd":
        gold = ord(letter) - ord("a")
    gold_choice = raw.get("gold_choice")
    if gold_choice is None and isinstance(choices, list) and type(gold) is int and 0 <= gold < len(choices):
        gold_choice = choices[gold]
    row = dict(old_row) if old_row else {
        "sample_key": f"s1:{raw['source']}:{index}", "source": raw["source"], "source_dataset": source,
        "origin": {"source_row_index": index, "source_record_sha256": digest(raw)},
        "original_metadata": raw, "original_view": raw.get("stageE_variant"),
        "audio_reference": reference, "choices": choices,
        "gold_letter": letter, "gold_option_index": gold, "gold_choice": gold_choice,
        "shuffle": {"applied": False, "policy": "audiomcq_original_order" if is_audio else "not_a_choice_task"},
    }
    row.update(view=view, input=raw["input"], answer=raw["answer"], resolved_path=path,
               cot_target_replaced_with_direct_answer=False,
               answer_mode="original_full_cot" if view == "audiomcq_cot" else "original_complete_answer")
    # CoT answers were changed in v2: their direct-answer audit must never be reused.
    if old_row and (old_row["input"] != row["input"] or old_row["answer"] != row["answer"]):
        row.pop("text_audit", None)
    return row


def scan(ctx, output, counts, progress_every, *, verify=False):
    kept = iter(records(ctx["v2"] / "train.jsonl"))
    rejected = iter(records(ctx["v2"] / "excluded.jsonl"))
    maps2 = iter(records(ctx["v2"] / "audio_path_map.jsonl"))
    base = iter(records(ctx["v3"] / "train.jsonl"))
    maps3 = iter(records(ctx["v3"] / "audio_path_map.jsonl"))
    actions, operations, before, sources, views, original_views = [Counter() for _ in range(6)]
    used = {}
    offset, started, total = 0, time.monotonic(), 0
    with ExitStack() as stack:
        streams = Streams(output, stack, verify)
        streams.write("resolved_paths.tsv", previous._tsv_bytes(previous.TSV_FIELDS))
        for index, (event, _) in enumerate(records(ctx["v2"] / "provenance.jsonl")):
            try:
                if event.get("source_row_index") != index:
                    raise ValueError("original provenance is not contiguous/unique")
                old_row = None
                if event["action"] == "retained":
                    entry = next(kept, None)
                    if entry is None:
                        raise ValueError("missing v2 retained record")
                    old_row, old_line = entry
                    raw = old_row["original_metadata"]
                    old_hash = digest(old_row)
                    expected_map = {"sample_key": old_row["sample_key"], "audio_reference": old_row["audio_reference"],
                                    "resolved_path": old_row["resolved_path"], "row_sha256": old_hash}
                    old_map = next(maps2, None)
                    if (event.get("row_sha256") != old_hash or old_row["origin"] != {
                            "source_row_index": index, "source_record_sha256": event["source_record_sha256"]}
                            or old_map is None or old_map[0] != expected_map):
                        raise ValueError("v2 train/map/provenance identity mismatch")
                elif event["action"] == "excluded":
                    entry = next(rejected, None)
                    if entry is None:
                        raise ValueError("missing v2 excluded record")
                    exclusion = entry[0]
                    raw = exclusion["original_metadata"]
                    if exclusion != {**event, "original_metadata": raw}:
                        raise ValueError("v2 exclusion/provenance mismatch")
                else:
                    raise ValueError("blocked or unknown original action")
                if event.get("source_record_sha256") != digest(raw):
                    raise ValueError("original record digest differs")
                source = source_label(raw)
                before[source] += 1
                reason = multi_audio_reason(raw) if raw["source"] == "reasonaqa_oneaudio" else None
                if reason:
                    if old_row is not None or event.get("reason") != reason:
                        raise ValueError("ReasonAQA dual-audio exclusion disagrees with parent")
                    actions["excluded"] += 1
                    streams.json("excluded.jsonl", {**event, "original_metadata": raw})
                    streams.json("provenance.jsonl", {**event, "action": "excluded", "merge_operation": "exclude_reasonaqa_two_audio"})
                else:
                    if old_row is not None and raw.get("stageE_variant") != "audiomcq_cot":
                        prepared = next(base, None)
                        base_map = next(maps3, None)
                        if prepared is None or prepared[1] != old_line or base_map is None or base_map[1] != old_map[1]:
                            raise ValueError("v3 duplicated/missing/changed prepared source row")
                        row, operation = dict(prepared[0]), "kept_v3"
                    elif old_row is not None:
                        row, operation = restored_row(raw, index, ctx, old_row), "restored_v2_full_cot"
                    else:
                        if raw["source"] == "reasonaqa_oneaudio" and event.get("reason") != "reasonaqa_open_qa_or_caption":
                            raise ValueError("unexpected non-dual ReasonAQA exclusion")
                        row = restored_row(raw, index, ctx)
                        operation = "restored_audiomcq_excluded" if raw["source"] == "audiomcq" else "restored_reasonaqa_open_or_caption"
                    if row["sample_key"] != f"s1:{raw['source']}:{index}" or row["origin"]["source_row_index"] != index:
                        raise ValueError("merged original row identity differs")
                    known = ctx["known"].get(portable_audio(row["resolved_path"]))
                    if known:
                        row["resolved_path"] = known["resolved_path"]
                    row.update(schema_version=FORMAT, audio_mode="historical_original_mapping_no_audio_access",
                               merge_operation=operation,
                               text_audit_status="REUSED_UNCHANGED" if "text_audit" in row else "NOT_RUN_BY_REQUEST")
                    encoded = (canonical(row) + "\n").encode("utf-8")
                    row_hash = digest(row)
                    streams.write("train.offsets.u64", struct.pack("<Q", offset))
                    streams.write("train.jsonl", encoded)
                    offset += len(encoded)
                    streams.json("audio_path_map.jsonl", {"sample_key": row["sample_key"], "audio_reference": row["audio_reference"],
                                 "resolved_path": row["resolved_path"], "row_sha256": row_hash})
                    tsv = {"sample_key": row["sample_key"], "source_row_index": str(index), "source_dataset": source,
                           "raw_field": row["audio_reference"]["field"], "raw_path": row["audio_reference"]["raw_path"],
                           "resolved_path": row["resolved_path"]}
                    streams.write("resolved_paths.tsv", previous._tsv_bytes(tsv[k] for k in previous.TSV_FIELDS))
                    streams.json("provenance.jsonl", {"source_row_index": index, "source_record_sha256": event["source_record_sha256"],
                                 "action": "retained", "sample_key": row["sample_key"], "row_sha256": row_hash, "merge_operation": operation})
                    actions["retained"] += 1
                    operations[operation] += 1
                    sources[source] += 1
                    views[row["view"]] += 1
                    original_views[str(row["original_view"])] += 1
                    key = portable_audio(row["resolved_path"])
                    old = used.setdefault(key, row["resolved_path"])
                    if old != row["resolved_path"]:
                        raise ValueError("retained mount aliases disagree; expected canonical saved mapping")
                total = index + 1
                if total % progress_every == 0:
                    emit("SPRI_S1_MERGE_PROGRESS", input_rows=total, rows=actions["retained"], excluded=actions["excluded"],
                         operations=dict(operations), elapsed_seconds=round(time.monotonic()-started, 2))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"source_row_index={index}: {error}") from error
        if any(next(iterator, None) is not None for iterator in (kept, rejected, maps2, base, maps3)):
            raise ValueError("extra/duplicate parent records after original-row coverage")
        streams.write("train.offsets.u64", struct.pack("<Q", offset))
        if (total != counts["expected_input_rows"] or actions["excluded"] != counts["expected_excluded_reasonaqa"]
                or operations["kept_v3"] != counts["expected_base_rows"] or operations["kept_v3"] != ctx["seal3"]["rows"]
                or actions["retained"] != total-actions["excluded"] or not actions["retained"]
                or dict(before) != ctx["report2"]["input_source_counts"] or total != ctx["report2"]["input_rows"]):
            raise ValueError(f"merge coverage/count mismatch: input={total}, actions={dict(actions)}, operations={dict(operations)}")
        known_bytes, inherited, unmeasured = 0, 0, 0
        for key, path in sorted(used.items()):
            saved = ctx["known"].get(key)
            if saved:
                inherited += 1
                known_bytes += saved["stat"]["bytes"]
            else:
                unmeasured += 1
            streams.json("audio_inventory.jsonl", {"resolved_path": path, "audio_content_read": False,
                         "stat_status": "INHERITED_V2_NOT_RECHECKED" if saved else "NOT_CHECKED_METADATA_MAPPING_ONLY",
                         "saved_stat": saved["stat"] if saved else None})
        streams.finish()
    return {"input_rows": total, "rows": actions["retained"], "excluded_rows": actions["excluded"],
            "excluded_by_reason": {"reasonaqa_requires_two_audio_recordings": actions["excluded"]},
            "input_source_counts": dict(before), "retained_source_counts": dict(sources), "retained_view_counts": dict(views),
            "retained_original_view_counts": dict(original_views), "merge_operation_counts": dict(operations),
            "base_rows_preserved": operations["kept_v3"], "added_rows": actions["retained"]-operations["kept_v3"],
            "duplicate_merge_rows": 0, "original_row_coverage_exact": True,
            "unique_original_recording_paths": len(used), "paths_with_inherited_stat": inherited,
            "paths_without_size_audit": unmeasured, "known_audio_bytes_from_v2": known_bytes,
            "unique_audio_bytes": known_bytes if not unmeasured else None,
            "existing_training_loader_compatible": False}


def binding(ctx, counts):
    return {"v2_seal_sha256": ctx["seal2"]["seal_sha256"], "v3_seal_sha256": ctx["seal3"]["seal_sha256"],
            "historical_audit": {k: ctx["audit_identity"][k] for k in ("bytes", "sha256")},
            "counts": counts, "code": source_identity()}


def make_report(bound, result):
    return {"status": "PASS", "binding": bound, "policy": POLICY, **BOUNDARY, **result}


def verify_dataset(output_dir, v2_dir=None, v3_dir=None, historical_audit=None, *, progress_every=100000):
    output = Path(output_dir).resolve(strict=True)
    seal = previous._json(output, "manifest.json")
    if (seal.get("format") != FORMAT or seal.get("status") != "PASS" or seal.get("policy") != POLICY
            or seal.get("seal_sha256") != digest({k: v for k, v in seal.items() if k != "seal_sha256"})
            or any(seal.get(k) != v for k, v in BOUNDARY.items())):
        raise ValueError("invalid full merged manifest seal/policy")
    snapshots = previous._check_files(output, seal, FILES)
    paths = seal["source_paths"]
    ctx = context(v2_dir or paths["v2"], v3_dir or paths["v3"], historical_audit or paths["historical_audit"])
    if binding(ctx, seal["binding"]["counts"]) != seal["binding"]:
        raise ValueError("merge belongs to another parent/mapping/implementation")
    result = scan(ctx, output, seal["binding"]["counts"], progress_every, verify=True)
    if previous._json(output, "dataset_report.json") != make_report(seal["binding"], result) or seal["rows"] != result["rows"]:
        raise ValueError("merged report differs from actual original-row coverage")
    unchanged(ctx)
    previous._unchanged(output, snapshots)
    if previous._json(output, "manifest.json") != seal:
        raise ValueError("merged seal changed during verification")
    return seal


def build(v2_dir, v3_dir, output_dir, *, historical_audit=None, expected_input_rows=1477492,
          expected_base_rows=925596, expected_excluded_reasonaqa=108, progress_every=100000):
    counts = {"expected_input_rows": expected_input_rows, "expected_base_rows": expected_base_rows,
              "expected_excluded_reasonaqa": expected_excluded_reasonaqa}
    if (any(type(v) is not int for v in counts.values()) or not 0 < expected_base_rows <= expected_input_rows
            or not 0 <= expected_excluded_reasonaqa < expected_input_rows or progress_every <= 0):
        raise ValueError("invalid expected counts or progress interval")
    v2, v3 = Path(v2_dir).resolve(strict=True), Path(v3_dir).resolve(strict=True)
    output = Path(output_dir).resolve()
    if Path(output_dir).is_symlink() or any(output == p or output in p.parents or p in output.parents for p in (v2, v3, ROOT)):
        raise ValueError("output must be separate from parent data and code")
    if output.exists():
        seal = verify_dataset(output, v2, v3, historical_audit, progress_every=progress_every)
        if seal["binding"]["counts"] != counts:
            raise ValueError("existing output has another expected coverage")
        emit("SPRI_S1_MERGE_REUSED", rows=seal["rows"], output=str(output), **BOUNDARY)
        return seal
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".merge.lock")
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
        emit("SPRI_S1_MERGE_START", output=str(output), diagnostics=str(stage), **BOUNDARY)
        ctx = context(v2, v3, historical_audit)
        bound = binding(ctx, counts)
        if ctx["seal3"]["rows"] != expected_base_rows or ctx["report2"]["input_rows"] != expected_input_rows:
            raise ValueError("sealed parent counts differ from requested original/base dataset")
        result = scan(ctx, stage, counts, progress_every)
        write_json(stage / "dataset_report.json", make_report(bound, result))
        seal = {"format": FORMAT, "status": "PASS", "rows": result["rows"], "binding": bound,
                "source_paths": {"v2": str(v2), "v3": str(v3), "historical_audit": str(ctx["audit"])},
                "policy": POLICY, **BOUNDARY,
                "files": {n: {"bytes": (stage / n).stat().st_size, "sha256": sha256_file(stage / n)} for n in FILES}}
        seal["seal_sha256"] = digest(seal)
        write_json(stage / "manifest.json", seal)
        unchanged(ctx)
        if source_identity() != bound["code"]:
            raise ValueError("merge implementation changed during generation")
        publish(stage, output)
        emit("SPRI_S1_MERGE_PASS", rows=result["rows"], excluded=result["excluded_rows"], output=str(output),
             retained_view_counts=result["retained_view_counts"], duplicate_merge_rows=0, **BOUNDARY)
        return seal
    except BaseException as error:
        if stage is not None and stage.exists():
            try:
                write_json(stage / "failure.json", {"status": "FAILED", "output_not_published": True,
                           "error": type(error).__name__ + ": " + str(error)})
            except Exception as diagnostic_error:
                print("failure diagnostic could not be written: " + str(diagnostic_error), file=sys.stderr)
        raise
    finally:
        if lock.exists():
            current = lock.stat()
            if (current.st_dev, current.st_ino) == (owner.st_dev, owner.st_ino) and lock.read_text() == token:
                lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_mcq_single_v2"))
    parser.add_argument("--v3-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3"))
    parser.add_argument("--output-dir", type=Path, default=Path(BASE + "/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4"))
    parser.add_argument("--historical-audit", type=Path, help="same metadata TSV content sealed in v2; defaults to v2 binding")
    parser.add_argument("--expected-input-rows", type=int, default=1477492)
    parser.add_argument("--expected-base-rows", type=int, default=925596)
    parser.add_argument("--expected-excluded-reasonaqa", type=int, default=108)
    parser.add_argument("--progress-every", type=int, default=100000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-args", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.progress_every <= 0:
            raise ValueError("progress interval must be positive")
        if args.check_args:
            emit("SPRI_S1_MERGE_ARGUMENTS", v2=str(args.v2_dir), v3=str(args.v3_dir), output=str(args.output_dir),
                 expected_input_rows=args.expected_input_rows, expected_base_rows=args.expected_base_rows,
                 expected_excluded_reasonaqa=args.expected_excluded_reasonaqa,
                 expected_rows=args.expected_input_rows-args.expected_excluded_reasonaqa, **BOUNDARY)
        elif args.verify_only:
            seal = verify_dataset(args.output_dir, args.v2_dir, args.v3_dir, args.historical_audit, progress_every=args.progress_every)
            expected = {k: getattr(args, k) for k in ("expected_input_rows", "expected_base_rows", "expected_excluded_reasonaqa")}
            if seal["binding"]["counts"] != expected:
                raise ValueError("verification counts differ from sealed merge")
            emit("SPRI_S1_MERGE_VERIFIED", rows=seal["rows"], output=str(args.output_dir), **BOUNDARY)
        else:
            build(args.v2_dir, args.v3_dir, args.output_dir, historical_audit=args.historical_audit,
                  expected_input_rows=args.expected_input_rows, expected_base_rows=args.expected_base_rows,
                  expected_excluded_reasonaqa=args.expected_excluded_reasonaqa, progress_every=args.progress_every)
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
