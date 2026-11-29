"""Audit S2 on CPU and publish a sealed original-recording dataset for Samsone."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import errno
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

from mizar_s3_data_prepare.io_utils import canonical, digest, identity, iter_rows, loads, publish, sha256_file, sync, write_json
from mizar_s3_data_prepare.mapping import Unmatched, candidate_mcq_key
from .audio import AudioAuditor, EnvironmentFailure
from .mapping import Mappers
from .schema import AUDIO_MODE, BASE, EXPECTED_COUNTS, FILES, FORMAT, POLICY, text_audit, validate_s2

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
TSV_FIELDS = ("sample_key", "source_row_index", "source_dataset", "source_sample_key",
              "s2_filepath1", "s2_filepath2", "audio_mode", "resolved_path", "status")


def source_identity():
    paths = [*PACKAGE.glob("*.py"), ROOT / "prepare_samsone_s2_data.sh",
             *(ROOT / "mizar_s3_data_prepare" / name for name in ("__init__.py", "mapping.py", "prepare.py", "audio.py", "io_utils.py")),
             ROOT / "scripts/audit_mizar_s1_raw_audio.py", ROOT / "samsone_stage1/__init__.py",
             ROOT / "samsone_stage1/audio.py",
             ROOT / "samsone_stage1/vendor/samsone/data/preprocessing/audio/augmentation/wav_augmentations.py"]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(paths)}


def mapping_entry(row, path):
    return {"audio_mode": AUDIO_MODE, "resolved_path": path, "audio_audit_key": path,
            "s2_filepath1": row["filepath1"], "s2_filepath2": row["filepath2"]}


def resolve_audio(row, path_map):
    """Training must use this sample-key mapping, never S2's old chunk paths."""
    entry = path_map.get(row.get("sample_key"))
    if not isinstance(entry, dict) or entry != mapping_entry(row, entry.get("resolved_path")) or not entry.get("resolved_path"):
        raise ValueError("row has no matching verified Samsone original-recording mapping")
    return Path(entry["resolved_path"])


def records(path):
    return iter_rows(path) if Path(path).stat().st_size else iter(())


def verify_dataset(root, *, check_audio=True, check_inputs=False):
    """Artifact verification needs no torch/model and does not decode again."""
    root = Path(root).resolve(strict=True)
    manifest = loads((root / "manifest.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in manifest.items() if k != "seal_sha256"}
    if (manifest.get("status") != "PASS" or manifest.get("format") != FORMAT
            or manifest.get("policy") != POLICY or manifest.get("seal_sha256") != digest(body)
            or set(manifest.get("files", {})) != set(FILES)):
        raise ValueError("invalid Samsone S2 manifest/seal/policy/inventory")
    for name, value in manifest["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != value["bytes"] or sha256_file(path) != value["sha256"]:
            raise ValueError(f"prepared file changed: {name}")
    report = loads((root / "dataset_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("binding") != manifest["binding"] or report.get("policy") != POLICY:
        raise ValueError("dataset report contradicts manifest")
    if check_inputs:
        for item in manifest["binding"]["inputs"].values():
            if identity(item["path"]) != item:
                raise ValueError(f"source input changed: {item['path']}")
    paths = loads((root / "audio_path_map.json").read_text(encoding="utf-8"))
    audited = {}
    for item in records(root / "audio_audit.jsonl"):
        key = item["resolved_path"]
        if key in audited or not Path(key).is_absolute():
            raise ValueError("duplicate/nonabsolute audio audit identity")
        waveform = item.get("samsone_input", {})
        if (waveform.get("shape") != [1, 480000] or waveform.get("dtype") != "float32"
                or waveform.get("sample_rate") != 16000 or not 0 < waveform.get("valid_samples", 0) <= 480000
                or item.get("decoded_frames", 0) <= 0):
            raise ValueError("audio audit lacks complete native/Samsone CPU input evidence")
        if check_audio and AudioAuditor.stat(key)[1] != item["stat"]:
            raise ValueError(f"retained audio identity changed: {key}")
        audited[key] = item
    total = report["input_rows"]
    if type(total) is not int or total <= 0:
        raise ValueError("invalid source denominator")
    seen, ids, keys, used = bytearray(total), set(), set(), set()
    kept, excluded, reasons, methods, text_counts = Counter(), Counter(), Counter(), Counter(), Counter()
    with (root / "resolved_paths.tsv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != list(TSV_FIELDS):
            raise ValueError("invalid resolved TSV schema")
        previous = -1
        for row, selected, tsv in zip_longest(iter_rows(root / "train.json"), records(root / "selection.jsonl"), reader):
            if row is None or selected is None or tsv is None:
                raise ValueError("train/selection/TSV coverage mismatch")
            validate_s2(row)
            index, key = selected["source_row_index"], row["sample_key"]
            if (type(index) is not int or not previous < index < total or key in keys or row["id"] in ids
                    or selected.get("status") != "verified" or selected.get("sample_key") != key
                    or selected.get("selected_index") != sum(kept.values())
                    or selected.get("source_record_sha256") != digest(row) or not selected.get("evidence")):
                raise ValueError("retained metadata/order/provenance mismatch")
            path = str(resolve_audio(row, paths))
            if path not in audited or selected["resolved_path"] != path:
                raise ValueError("retained recording is not fully audited")
            expected_tsv = tsv_entry(row, index, path)
            if tsv != {k: str(v) for k, v in expected_tsv.items()}:
                raise ValueError("resolved TSV disagrees with sample-key map")
            previous = index
            seen[index] = 1
            keys.add(key)
            ids.add(row["id"])
            used.add(path)
            kept[row["source_dataset"]] += 1
            methods[selected["evidence"]["method"]] += 1
            text_counts.update({k: int(v) for k, v in text_audit(row).items()})
        previous = -1
        for item in records(root / "excluded.jsonl"):
            index, row = item["source_row_index"], item["metadata"]
            validate_s2(row)
            if (type(index) is not int or not previous < index < total or seen[index]
                    or row["sample_key"] in keys or row["id"] in ids
                    or item.get("status") != "excluded" or item.get("sample_key") != row["sample_key"]
                    or item.get("source_record_sha256") != digest(row) or not item.get("reason")):
                raise ValueError("excluded metadata/order/coverage mismatch")
            previous = index
            seen[index] = 1
            keys.add(row["sample_key"])
            ids.add(row["id"])
            excluded[row["source_dataset"]] += 1
            reasons[item["reason"]] += 1
    if (not all(seen) or set(paths) != {r["sample_key"] for r in iter_rows(root / "train.json")}
            or used != set(audited) or kept + excluded != Counter(report["input_by_source"])
            or dict(kept) != report["kept_by_source"] or dict(excluded) != report["excluded_by_source"]
            or dict(reasons) != report["excluded_by_reason"] or dict(methods) != report["mapping_methods"]
            or dict(text_counts) != report["retained_text_audit"]
            or sum(kept.values()) != manifest["rows"] or manifest["rows"] != report["kept_rows"]
            or sum(excluded.values()) != report["excluded_rows"] or len(used) != report["unique_retained_audio"]):
        raise ValueError("dataset counts/complete coverage/mapping inventory disagree")
    return manifest


def tsv_entry(row, index, path):
    return {"sample_key": row["sample_key"], "source_row_index": index, "source_dataset": row["source_dataset"],
            "source_sample_key": row["source_sample_key"], "s2_filepath1": row["filepath1"],
            "s2_filepath2": row["filepath2"], "audio_mode": AUDIO_MODE, "resolved_path": path, "status": "verified"}


def invocation(source, avqa_metadata, avqa_root, historical_manifest, historical_audit, s3_dataset, mapping_json):
    values = locals()
    return {key: str(Path(value).resolve()) if value is not None else None for key, value in values.items()}


def prepare(source, avqa_metadata, avqa_root, historical_manifest, historical_audit, output_dir,
            *, s3_dataset=None, mapping_json=ROOT / "scripts/mizar_s1_audio_mapping_s2_hybrid.json",
            expected_counts=None, progress_every=10000):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if progress_every <= 0:
        raise ValueError("progress-every must be positive")
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    requested = invocation(source, avqa_metadata, avqa_root, historical_manifest, historical_audit, s3_dataset, mapping_json)
    requested["s3_dataset_present"] = s3_dataset is not None and Path(s3_dataset).exists()
    output = Path(output_dir).absolute()
    protected = [Path(p) for k, p in requested.items() if isinstance(p, str)]
    target = output.resolve()
    if any(target == p or p.is_relative_to(target) for p in protected):
        raise ValueError("output must not contain or replace any input")
    for root in (Path(avqa_root).resolve(), Path(s3_dataset).resolve() if s3_dataset else None):
        if root is not None and target.is_relative_to(root):
            raise ValueError("output must not be inside an input audio/dataset directory")
    code = source_identity()
    if output.exists() or output.is_symlink():
        verified = verify_dataset(output, check_inputs=True)
        if verified["binding"]["invocation"] != requested or verified["binding"]["source_files_sha256"] != code:
            raise ValueError("existing dataset uses different inputs/code; use a new output directory")
        print(canonical({"event": "S2_DATASET_REUSED", "output": str(output), "rows": verified["rows"],
                         "audio_redecoded": False}), flush=True)
        return verified
    print("[samsone-s2] checking CPU SoundFile/torchaudio/native mono/crop input path", flush=True)
    decoder = AudioAuditor()
    inputs = {}
    for name, path in (("s2", source), ("avqa_metadata", avqa_metadata), ("historical_manifest", historical_manifest),
                       ("historical_audit", historical_audit), ("mapping_json", mapping_json)):
        print(f"[samsone-s2] fingerprinting {name}: {path}", flush=True)
        inputs[name] = identity(path)
    counts, sample_keys, ids, needed = Counter(), set(), set(), set()
    for index, row in enumerate(iter_rows(source)):
        validate_s2(row)
        if row["sample_key"] in sample_keys or row["id"] in ids:
            raise ValueError(f"duplicate S2 sample identity at row {index}")
        sample_keys.add(row["sample_key"])
        ids.add(row["id"])
        counts[row["source_dataset"]] += 1
        if row["source"] == "audiomcq":
            needed.add(candidate_mcq_key(row))
        if (index + 1) % progress_every == 0:
            print(f"[samsone-s2] metadata validated={index+1:,}", flush=True)
    if counts != Counter(expected_counts):
        raise ValueError(f"S2 source counts disagree: {dict(counts)} != {expected_counts}")
    del sample_keys, ids
    print("[samsone-s2] verifying sealed S3 evidence and historical/source mapping indexes", flush=True)
    mappers = Mappers(avqa_metadata, avqa_root, historical_manifest, historical_audit, needed, s3_dataset, mapping_json)
    del needed
    inputs.update(mappers.sealed.inputs)
    for row in iter_rows(source):
        mappers.observe(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".prepare.lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    owner, stage = os.fstat(fd), None
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        fd = None
        stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
        pending, references, decode_errors = stage / ".decisions.jsonl", defaultdict(set), {}
        canonical_paths = {}
        with pending.open("w", encoding="utf-8", newline="\n") as handle:
            for index, row in enumerate(iter_rows(source)):
                decision = {"source_row_index": index, "source_record_sha256": digest(row),
                            "sample_key": row["sample_key"], "metadata": row}
                try:
                    path, evidence = mappers.resolve(row)
                    if path not in canonical_paths:
                        canonical_paths[path] = str(Path(path).resolve())
                    path = canonical_paths[path]
                    decision.update(resolved_path=path, evidence=evidence)
                    references[(row["source_dataset"], row["filepath1"])].add(path)
                    if path in decode_errors:
                        raise Unmatched("audio_decode_or_input_check_failed", decode_errors[path])
                    decoder.require_formats([path])
                    try:
                        previous = len(decoder.cache)
                        if path not in decoder.cache or "samsone_input" not in decoder.cache[path]:
                            decoder.check(path)
                        if len(decoder.cache) != previous and len(decoder.cache) % 200 == 0:
                            print(f"[samsone-s2] fully decoded and input-checked unique audio={len(decoder.cache):,}", flush=True)
                    except (PermissionError, EnvironmentFailure):
                        raise
                    except OSError as error:
                        if error.errno not in {None, errno.ENOENT, errno.ENOTDIR}:
                            raise
                        details = {"resolved_path": path, "error_type": type(error).__name__, "error": str(error)}
                        decode_errors[path] = details
                        raise Unmatched("audio_decode_or_input_check_failed", details) from error
                    except (ValueError, RuntimeError) as error:
                        details = {"resolved_path": path, "error_type": type(error).__name__, "error": str(error)}
                        decode_errors[path] = details
                        raise Unmatched("audio_decode_or_input_check_failed", details) from error
                    decision["status"] = "verified"
                except Unmatched as error:
                    decision.update(status="excluded", reason=error.reason, details=error.details)
                handle.write(canonical(decision) + "\n")
                if (index + 1) % 1000 == 0:
                    sync(handle)
                if (index + 1) % progress_every == 0:
                    print(f"[samsone-s2] audited rows={index+1:,}/{sum(counts.values()):,}", flush=True)
            sync(handle)
        conflicts = {key: sorted(value) for key, value in references.items() if len(value) > 1}
        kept, excluded, reasons, methods, text_counts = Counter(), Counter(), Counter(), Counter(), Counter()
        paths, used = {}, set()
        historical_gold_differences = 0
        with (stage / "train.json").open("w", encoding="utf-8", newline="\n") as train, \
                (stage / "selection.jsonl").open("w", encoding="utf-8", newline="\n") as selected, \
                (stage / "excluded.jsonl").open("w", encoding="utf-8", newline="\n") as rejected, \
                (stage / "resolved_paths.tsv").open("w", encoding="utf-8", newline="") as tsv:
            writer = csv.DictWriter(tsv, fieldnames=TSV_FIELDS, delimiter="\t")
            writer.writeheader()
            train.write("[")
            for decision in iter_rows(pending):
                row = decision["metadata"]
                conflict = conflicts.get((row["source_dataset"], row["filepath1"]))
                if conflict:
                    decision.update(status="excluded", reason="same_s2_recording_reference_maps_to_conflicting_files",
                                    details={"resolved_paths": conflict})
                if decision["status"] == "excluded":
                    excluded[row["source_dataset"]] += 1
                    reasons[decision["reason"]] += 1
                    rejected.write(canonical(decision) + "\n")
                    continue
                selected_index = sum(kept.values())
                if selected_index:
                    train.write(",\n")
                train.write(canonical(row))
                path = decision["resolved_path"]
                paths[row["sample_key"]] = mapping_entry(row, path)
                used.add(path)
                kept[row["source_dataset"]] += 1
                methods[decision["evidence"]["method"]] += 1
                proof = decision["evidence"]
                old_gold_match = proof.get("historical_gold_matches_s2",
                    proof.get("sealed_s3", {}).get("evidence", {}).get("historical_gold_matches_s3"))
                historical_gold_differences += row["source"] == "audiomcq" and old_gold_match is False
                text_counts.update({k: int(v) for k, v in text_audit(row).items()})
                selected.write(canonical({k: v for k, v in decision.items() if k != "metadata"}
                                         | {"selected_index": selected_index}) + "\n")
                writer.writerow(tsv_entry(row, decision["source_row_index"], path))
            train.write("]\n")
            for handle in (train, selected, rejected, tsv):
                sync(handle)
        if not paths:
            raise ValueError("no reliably paired and decodable samples remain; dataset not published")
        write_json(stage / "audio_path_map.json", paths)
        with (stage / "audio_audit.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for path in sorted(used):
                handle.write(canonical(decoder.cache[path]) + "\n")
            sync(handle)
        for key, record in mappers.rules.inputs.items():
            inputs["source_rule_asset:" + key] = record
        binding = {"invocation": requested, "inputs": inputs, "source_files_sha256": code,
                   "decoder": decoder.decoder, "avqa_inventory_sha256": mappers.avqa.inventory_sha256}
        audio = [decoder.cache[path] for path in used]
        report = {"status": "PASS", "format": FORMAT, "policy": POLICY, "binding": binding,
                  "input_rows": sum(counts.values()), "input_by_source": dict(counts),
                  "kept_rows": sum(kept.values()), "kept_by_source": dict(kept),
                  "excluded_rows": sum(excluded.values()), "excluded_by_source": dict(excluded),
                  "excluded_by_reason": dict(reasons), "mapping_methods": dict(methods),
                  "retained_audiomcq_historical_gold_differences": historical_gold_differences,
                  "retained_text_audit": dict(text_counts), "unique_retained_audio": len(used),
                  "unique_retained_audio_bytes": sum(x["stat"]["bytes"] for x in audio),
                  "native_sample_rates": dict(Counter(str(x["samplerate"]) for x in audio)),
                  "native_channels": dict(Counter(str(x["channels"]) for x in audio)),
                  "native_formats": dict(Counter(x["format"] for x in audio)),
                  "all_zero_audio": sum(x["all_zero"] for x in audio),
                  "first30_crop_audio": sum(x["samsone_input"]["first30_will_crop"] for x in audio),
                  "right_pad_audio": sum(x["samsone_input"]["right_padding"] for x in audio),
                  "audio_errors": decode_errors, "model_loaded": False, "cuda_used": False,
                  "audio_copied_or_modified": False,
                  "limits": ["native and Samsone input hashes are not the old S2 exact20 hashes",
                             "original-recording AVQA is not historical S2 chunk-pair replay",
                             "no model/tokenizer/features/training or new train/probe split",
                             "waveform input check uses one full recording in RAM at a time after streaming full decode",
                             "completed reuse checks file stat; new/repaired audio requires a new output directory"]}
        write_json(stage / "dataset_report.json", report)
        for item in inputs.values():
            if identity(item["path"]) != item:
                raise ValueError(f"input changed during preparation: {item['path']}")
        if source_identity() != code:
            raise ValueError("preparation source changed during audit")
        decoder.recheck()
        # Reindex AVQA so a newly appeared ambiguous WAV cannot slip into a seal.
        from mizar_s3_data_prepare.mapping import AVQAMapper
        if AVQAMapper(avqa_metadata, avqa_root).inventory_sha256 != mappers.avqa.inventory_sha256:
            raise ValueError("AVQA inventory changed during audit")
        mappers.rules.recheck()
        manifest = {"status": "PASS", "format": FORMAT, "policy": POLICY, "binding": binding,
                    "rows": sum(kept.values()), "files": {name: {"bytes": (stage / name).stat().st_size,
                    "sha256": sha256_file(stage / name)} for name in FILES}}
        manifest["seal_sha256"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        verify_dataset(stage)
        pending.unlink()
        publish(stage, output)
        stage = None
        print(canonical({"event": "S2_DATASET_PASS", "output": str(output), "kept": manifest["rows"],
                         "excluded": report["excluded_rows"], "kept_by_source": dict(kept)}), flush=True)
        return manifest
    except BaseException as error:
        if stage is not None:
            write_json(stage / "failure.json", {"status": "FAILED", "error": str(error),
                       "traceback": traceback.format_exc(), "output_not_published": True})
            print(f"[samsone-s2] diagnostic directory retained: {stage}", file=sys.stderr, flush=True)
        raise
    finally:
        if fd is not None:
            os.close(fd)
        if lock.exists():
            current = lock.lstat()
            if (current.st_dev, current.st_ino) == (owner.st_dev, owner.st_ino):
                lock.unlink()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(BASE + "/data/Mizar/s2.json"))
    p.add_argument("--avqa-metadata", type=Path, default=Path(BASE + "/data/AVQA/train_r1aqa_line.json"))
    p.add_argument("--avqa-root", type=Path, default=Path(BASE + "/data/AVQA"))
    p.add_argument("--historical-manifest", type=Path, default=Path(BASE + "/data/Mizar/s1_stage1_hybrid_filtered.json"))
    p.add_argument("--historical-audit", type=Path, default=Path(BASE + "/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--s3-dataset", type=Path, default=Path(BASE + "/data/Mizar/s3_full_filtered_v1"))
    group.add_argument("--no-s3-dataset", dest="s3_dataset", action="store_const", const=None)
    p.add_argument("--mapping-json", type=Path, default=ROOT / "scripts/mizar_s1_audio_mapping_s2_hybrid.json")
    p.add_argument("--output-dir", type=Path, default=Path(BASE + "/data/Mizar/s2_samsone_filtered_v1"))
    p.add_argument("--progress-every", type=int, default=10000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-args", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.check_args:
        print(canonical({"mode": "CPU_ONLY", "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         "policy": POLICY, "model_loaded": False, "vc_submit": False}))
        return 0
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if args.verify_only:
            manifest = verify_dataset(args.output_dir, check_inputs=True)
            print(canonical({"event": "S2_DATASET_VERIFIED", "rows": manifest["rows"], "audio_redecoded": False}))
        else:
            prepare(args.source, args.avqa_metadata, args.avqa_root, args.historical_manifest,
                    args.historical_audit, args.output_dir, s3_dataset=args.s3_dataset,
                    mapping_json=args.mapping_json, progress_every=args.progress_every)
        return 0
    except Exception as error:
        print(canonical({"event": "S2_DATASET_FAILED", "error": str(error), "traceback": traceback.format_exc()}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
