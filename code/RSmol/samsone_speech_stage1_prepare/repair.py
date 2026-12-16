"""Incrementally repair a known completed v1/v2 audit; do not rescan MP3 audio.

The old audit is immutable. Copy its disk candidate database to a new directory,
replay only blocking exclusions, and publish a new fully accounted audit seal.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import copy
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from samsone_speech_stage1_prepare import prepare as tool
from aural_data_prepare.prepare import regular, reject_symlink, read_jsonl, load_json, emit, atomic_json, exclusive_lock


LEGACY_CODE = {
    "aural_data_prepare/prepare.py": "35a18e076b5bc81978a8bd2b469afada18cb854756d7bb8bb7b7526a9bc05963",
    "aural_data_prepare/text_view.py": "f6c21b7f13a3cb6b5b970c3fcb12b0a652277839098606d3de31c5334b694816",
    "samsone_speech_stage1_prepare/__init__.py": "4572f712e4ac4c770a8addae63243ce2daa29744d695e877fe5da6cca0029ec1",
    "samsone_speech_stage1_prepare/__main__.py": "a2f41f216136f065ed829e5d2eea5311acb7d735721ec46169d6442a02523d5d",
    "samsone_speech_stage1_prepare/audio_info.py": "ddaaf8efce96048987dc6e9793182460e4e024234b9811a149cf41e1e11d1336",
    "samsone_speech_stage1_prepare/prepare.py": "3bab21e17e875b74ff5fc5f730349aaccf52b81d4e01f7905a8fe8ade0d1294b",
    "samsone_speech_stage1_prepare/prompts.py": "1da74a8d9b6573fccfe387bb284e7252f8f362ddb221fe53c2a41c2781cd1718",
}
V2_REPAIR_SHA256 = "d9311674c94cf31e05f9e04d69c0a5c947df317caf8c09e10316344f56bc8419"
V2_CODE = {**LEGACY_CODE, "samsone_speech_stage1_prepare/repair.py": V2_REPAIR_SHA256}
POLICY = {
    "version": "stage1_known_annotation_repair_v3",
    "swbd_coinage": "unwrap lexical curly braces; preserve the spoken word",
    "swbd_mispronunciation": "[spoken/intended] -> spoken; keep false-start hyphens",
    "swbd_laughter": "unwrap balanced laughter wrapper including nested partial-word brackets",
    "swbd_partial": "drop unspoken bracket fragments beside actual lexical characters including apostrophe/restart-hyphen boundaries; merge duplicate restart dashes created by fragment removal; accept _digits inside fragment",
    "stage1_punctuation": "blocked targets only: U+3002 -> period; ASCII hyphen runs of 3+ -> spaced single hyphen; previously admitted tokens unchanged",
    "same_speaker_reply": "exclude from next-other-speaker reply task; do not alter speaker IDs",
    "unknown_annotations": "remain blocking, never disable all checks",
    "audio_reuse": "reuse recorded header inventory; inspect WAV only for repaired records; no MP3 reopens",
}


def lowercase_target_surface(text):
    return re.sub(r"-{3,}", " - ", text.replace("\u3002", "."))


class RepairTextEncoder(tool.TextEncoder):
    def encode(self, task, key, target, seed):
        return super().encode(task, key, lowercase_target_surface(target), seed)


def clean_swbd_v2(text):
    """Keep spoken sides; unwrap laughter before reducing nested partial words."""
    result = text
    while True:
        match = re.search(r"\[laughter-", result, flags=re.IGNORECASE)
        if match is None:
            break
        depth, end = 1, match.end()
        while end < len(result) and depth:
            depth += int(result[end] == "[") - int(result[end] == "]")
            end += 1
        if depth:
            raise tool.Rejected("swbd_annotation_unknown", result, blocking=True)
        content = result[match.end():end - 1]
        result = result[:match.start()] + " " + content + " " + result[end:]
    # Genuine word coinages, not free-form comments or malformed braces.
    result = re.sub(r"\{([A-Za-z0-9][A-Za-z0-9'_-]*)\}", r"\1", result)
    if re.search(r"\[(?:inaudible|unintelligible|unintell(?:igible)?)\]", result, flags=re.IGNORECASE):
        raise tool.Rejected("swbd_unintelligible")
    for _ in range(16):
        previous = result
        # The slash encodes actual speech first and intended orthography second.
        result = re.sub(r"\[([A-Za-z0-9'_-]+)/[A-Za-z0-9'_-]+\]", r"\1", result)
        # pro-[choice]- contains an audible prefix and two boundary dashes:
        # keep a single restart marker after removing the unspoken completion.
        fragment = r"\[[A-Za-z0-9'_-]+\]"
        result = re.sub(r"(?<=[A-Za-z0-9'])-" + fragment + "-", "-", result)
        # A partial can be adjacent to the apostrophe of a contraction or the
        # hyphen before a missing prefix: don'[t]-, -[it]'s, -[pro-]choice.
        # Still require an actual letter/number outside the brackets: arbitrary
        # standalone [word] or -[word]- cannot silently become empty speech.
        surrounding = result
        def drop_unspoken(match):
            left = surrounding[:match.start()]
            right = surrounding[match.end():]
            if re.search(r"[A-Za-z0-9]['-]?$", left) or re.match(r"['-]?[A-Za-z0-9]", right):
                return ""
            return match.group(0)
        result = re.sub(fragment, drop_unspoken, surrounding)
        if result == previous:
            break
    return tool.clean_swbd(result)


def original_arguments(roots):
    return SimpleNamespace(swbd_root=Path(roots["swbd"]), para_metadata=Path(roots["para_metadata"]),
                           daily_root=Path(roots["dailytalk"]))


def replay(item, roots, cache, encoder, seed):
    task, key, original = item["task"], item["candidate_key"], item["original"]
    if task == "swbd" and item["reason"] == "swbd_annotation_unknown":
        parts = original["raw"].split(maxsplit=3)
        if len(parts) != 4 or key != "swbd:" + parts[0]:
            raise ValueError("saved SWBD exclusion identity differs from raw transcription")
        cleaned = clean_swbd_v2(parts[3])
        target, audio = tool.admit_swbd([*parts[:3], cleaned], original, Path(roots["swbd"]), cache)
        emotion = None
    elif task == "dailytalk":
        if item["reason"] == "dailytalk_same_speaker_reply":
            if original["input"]["speaker"] != original["reply"]["speaker"]:
                raise ValueError("same-speaker exclusion is inconsistent")
            raise tool.Rejected("dailytalk_same_speaker_reply_reviewed_excluded", "unchanged original speaker IDs")
        if item["reason"] not in ("text_pruned_vocab_missing", "text_normalization_unhandled"):
            raise tool.Rejected(item["reason"], item["detail"], blocking=True)
        expected = f"dailytalk:{original['dialogue_id']}:{original['input_turn_id']}->{original['target_turn_id']}"
        if key != expected:
            raise ValueError("saved DailyTalk exclusion identity differs from original")
        target, emotion, audio = tool.admit_daily(original, Path(roots["dailytalk"]), cache)
    else:
        raise tool.Rejected(item["reason"], item["detail"], blocking=True)
    encoded = tool.within_length(encoder.encode(task, key, target, seed))
    record = {"task": task, "candidate_key": key, "original_target": target, "original": original,
              "audio": audio, **encoded, "repair": {"policy": POLICY["version"], "previous_reason": item["reason"]}}
    if emotion is not None:
        record["emotion"] = emotion
    return record


def repair(source_dir, output_dir):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    reject_symlink(source_dir)
    reject_symlink(output_dir)
    source_dir, output_dir = source_dir.resolve(strict=True), output_dir.resolve()
    if source_dir == output_dir or source_dir in output_dir.parents or output_dir in source_dir.parents:
        raise ValueError("repair output must be separate from original audit")
    started = time.monotonic()
    emit("REPAIR_VERIFY_PARENT", message="Hash completed audit artifacts; original directory stays read-only")
    parent = tool.verified_manifest(source_dir, "audit_manifest.json")
    parent_stamps = {name: (regular(source_dir / name).st_size, regular(source_dir / name).st_mtime_ns)
                     for name in parent["artifacts"]}
    if parent["format"] != tool.FORMAT or parent["binding"]["code"] not in (LEGACY_CODE, V2_CODE):
        raise ValueError("only the exact known v1/v2 audit producer is accepted for incremental reuse")
    if parent["binding"]["code"] == V2_CODE:
        if parent["binding"]["recipe"].get("incremental_repairs", {}).get("version") != "stage1_known_annotation_repair_v2":
            raise ValueError("v2 parent recipe does not match the known repair producer")
        parent_link = load_json(source_dir / "repair_parent.json")
        ancestor = parent_link["manifest"]
        ancestor_payload = {k: v for k, v in ancestor.items() if k != "manifest_sha256"}
        if (tool.digest(ancestor_payload) != ancestor.get("manifest_sha256")
                or ancestor["binding"]["code"] != LEGACY_CODE
                or parent["binding"].get("repair_parent_manifest_sha256") != ancestor["manifest_sha256"]):
            raise ValueError("v2-to-original audit provenance chain differs")
    if (source_dir / "manifest.json").exists():
        raise ValueError("parent has a training manifest; repair only the unfinished REVIEW audit")
    parent_binding = parent["binding"]
    if parent_binding["tokenizer_assets"] != tool.ASSET_SHA:
        raise ValueError("parent tokenizer identity differs")
    roots = load_json(source_dir / "roots.json")
    if any(Path(p).resolve() == output_dir or Path(p).resolve() in output_dir.parents
           or output_dir in Path(p).resolve().parents for p in roots.values()):
        raise ValueError("output overlaps an original dataset root")
    emit("REPAIR_CHECK_METADATA", message="Recheck original metadata hashes; no MP3 audio reads")
    if tool.source_inventory(original_arguments(roots)) != parent_binding["metadata_inventory"]:
        raise ValueError("original metadata changed since parent audit")
    encoder = RepairTextEncoder()
    current_code = tool.code_identity()
    # Every reused producer file must still be exact. Only this newly added
    # repair implementation changes the current code inventory.
    if {k: v for k, v in current_code.items() if not k.endswith("/repair.py")} != LEGACY_CODE:
        raise ValueError("unchanged producer dependencies required for safe candidate reuse")
    binding = copy.deepcopy(parent_binding)
    binding["code"] = current_code
    binding["recipe"]["incremental_repairs"] = POLICY
    binding["repair_parent_manifest_sha256"] = parent["manifest_sha256"]
    state = {"binding": binding}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output_dir.with_name(output_dir.name + ".lock")):
        if output_dir.exists():
            if not (output_dir / ".state.json").is_file() or load_json(output_dir / ".state.json") != state:
                raise ValueError("repair directory belongs to different inputs/code; use a new directory")
            if (output_dir / "audit_manifest.json").exists():
                result = tool.verified_manifest(output_dir, "audit_manifest.json", binding=binding)
                event = "STAGE1_AUDIT_READY" if result["summary"]["ready_for_manifest"] else "STAGE1_AUDIT_REVIEW"
                emit(event, reused=True, output=str(output_dir), **result["summary"])
                return result
        else:
            output_dir.mkdir()
            atomic_json(output_dir / ".state.json", state)
        atomic_json(output_dir / "roots.json", roots)
        atomic_json(output_dir / "repair_parent.json", {"manifest": parent, "path_hint": str(source_dir)})
        cache = tool.AudioCache()
        for item in read_jsonl(source_dir / "audio_headers.jsonl"):
            key = item["root"] + ":" + item["relative_path"]
            if key in cache.entries:
                raise ValueError("duplicate cached audio header identity")
            cache.entries[key] = item
        destination = output_dir / "candidates.sqlite"
        reject_symlink(destination)
        regular(source_dir / "candidates.sqlite")
        if destination.exists():
            regular(destination)
            destination.unlink()  # Exact owned scratch database on an unsealed retry.
        emit("REPAIR_COPY_CANDIDATES", message="Copy disk candidate database; keep all previously admitted rows")
        with closing(sqlite3.connect((source_dir / "candidates.sqlite").as_uri() + "?mode=ro", uri=True)) as original_db:
            db = sqlite3.connect(str(destination))
            try:
                original_db.backup(db)
            except BaseException:
                db.close()
                raise
        repaired, outcomes, reasons, blocking = Counter(), Counter(), Counter(), Counter()
        recovered_max_tokens, recovered_max_seconds = Counter(), Counter()
        copied_rows = db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        excluded = output_dir / "excluded.jsonl.partial"
        log = output_dir / "repair_log.jsonl.partial"
        reject_symlink(excluded)
        reject_symlink(log)
        touched_sources = set()
        try:
            with excluded.open("wb") as excluded_stream, log.open("wb") as repair_stream:
                for item in read_jsonl(source_dir / "excluded.jsonl"):
                    if not item["blocking"]:
                        tool.jsonl_line(excluded_stream, item)
                        reasons[item["task"] + ":" + item["reason"]] += 1
                        continue
                    outcomes["reprocessed_blocking_rows"] += 1
                    key, task = item["candidate_key"], item["task"]
                    if db.execute("SELECT 1 FROM candidates WHERE key=?", (key,)).fetchone():
                        raise ValueError("blocked row already exists in admitted database")
                    try:
                        record = replay(item, roots, cache, encoder, parent_binding["recipe"]["sampling_seed"])
                        source = record["audio"]["source"]
                        identity = source["root"] + ":" + source["relative_path"]
                        if identity not in touched_sources:
                            path = Path(roots[source["root"]]) / source["relative_path"]
                            stamp = regular(path)
                            if (stamp.st_size, stamp.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
                                raise ValueError(f"cached WAV source changed since audit: {path}")
                            touched_sources.add(identity)
                        tool.insert_candidate(db, record, parent_binding["recipe"]["sampling_seed"])
                        recovered_max_tokens[task] = max(recovered_max_tokens[task], record["total_tokens"])
                        recovered_max_seconds[task] = max(recovered_max_seconds[task], record["audio"]["duration_seconds"])
                        repaired[task] += 1
                        outcomes["recovered_rows"] += 1
                        tool.jsonl_line(repair_stream, {"candidate_key": key, "status": "RECOVERED", "previous_reason": item["reason"],
                                                     "new_target": record["target"], "original": item["original"]})
                        continue
                    except tool.Rejected as exc:
                        updated = {**item, "previous_reason": item["reason"], "reason": exc.reason,
                                   "detail": exc.detail, "blocking": exc.blocking, "review_policy": POLICY["version"]}
                    reasons[task + ":" + updated["reason"]] += 1
                    if updated["blocking"]:
                        blocking[task + ":" + updated["reason"]] += 1
                        outcomes["still_blocking_rows"] += 1
                    else:
                        outcomes["reviewed_excluded_rows"] += 1
                    tool.jsonl_line(excluded_stream, updated)
                    tool.jsonl_line(repair_stream, {"candidate_key": key, "status": "BLOCKING" if updated["blocking"] else "EXCLUDED",
                                                 "previous_reason": item["reason"], "reason": updated["reason"], "original": item["original"]})
                for stream in (excluded_stream, repair_stream):
                    stream.flush()
                    os.fsync(stream.fileno())
            if outcomes["reprocessed_blocking_rows"] != sum(parent["summary"]["blocking_exclusions"].values()):
                raise ValueError("parent blocking-row accounting differs from sealed summary")
            db.commit()
            counts = dict(db.execute("SELECT task,COUNT(*) FROM candidates GROUP BY task"))
            daily = dict(db.execute("SELECT group_name,COUNT(*) FROM candidates WHERE task='dailytalk' GROUP BY group_name"))
            eligible = {"swbd": counts.get("swbd", 0), "daily_neutral": daily.get("neutral", 0),
                        "daily_emotional": sum(v for k, v in daily.items() if k != "neutral"),
                        "para_metadata": counts.get("paraspeechcaps", 0),
                        "para_audio_valid": db.execute("SELECT COUNT(*) FROM candidates WHERE task='paraspeechcaps' AND selected=1").fetchone()[0]}
            if sum(counts.values()) != copied_rows + outcomes["recovered_rows"]:
                raise ValueError("candidate copying/recovery coverage mismatch")
            recipe = binding["recipe"]
            limits = SimpleNamespace(swbd_quota=recipe["quotas"]["swbd"], para_quota=recipe["quotas"]["paraspeechcaps"],
                                     daily_quota=recipe["quotas"]["dailytalk"], daily_repeats=recipe["daily_emotion_repeats"])
            capacity, gaps, neutral = tool.quotas_ready(eligible, limits)
            summary = {**copy.deepcopy(parent["summary"]), "eligible_counts": eligible,
                       "target_reply_emotions": daily,
                       "daily_emotional_exposures": limits.daily_repeats * eligible["daily_emotional"],
                       "daily_neutral_draws_required": neutral, "quotas_ready": capacity, "quota_shortfalls": gaps,
                       "blocking_exclusions": dict(blocking), "exclusion_reasons": dict(reasons),
                       "ready_for_manifest": capacity and not blocking, "incremental_repair": dict(outcomes),
                       "elapsed_seconds": round(time.monotonic() - started, 2), "mp3_audio_reopened": 0,
                       "reused_prior_audio_audit": True}
            for task in recovered_max_tokens:
                summary["max_total_tokens"][task] = max(summary["max_total_tokens"].get(task, 0), recovered_max_tokens[task])
                summary["max_audio_seconds"][task] = max(summary["max_audio_seconds"].get(task, 0), recovered_max_seconds[task])
        finally:
            db.close()
        for name in ("excluded.jsonl", "repair_log.jsonl"):
            reject_symlink(output_dir / name)
            os.replace(output_dir / (name + ".partial"), output_dir / name)
        headers = output_dir / "audio_headers.jsonl.partial"
        reject_symlink(headers)
        with headers.open("wb") as stream:
            for key in sorted(cache.entries):
                tool.jsonl_line(stream, cache.entries[key])
        os.replace(headers, output_dir / "audio_headers.jsonl")
        if tool.source_inventory(original_arguments(roots)) != parent_binding["metadata_inventory"]:
            raise ValueError("metadata changed during incremental repair")
        if tool.code_identity() != current_code:
            raise ValueError("repair code changed during execution")
        # Parent is only read; no need to hash its very large candidate DB twice.
        if tool.load_json(source_dir / "audit_manifest.json")["manifest_sha256"] != parent["manifest_sha256"]:
            raise ValueError("parent manifest changed during repair")
        if parent_stamps != {name: (regular(source_dir / name).st_size, regular(source_dir / name).st_mtime_ns)
                             for name in parent["artifacts"]}:
            raise ValueError("parent audit artifacts changed during repair")
        atomic_json(output_dir / "audit_report.json", {"format": tool.FORMAT,
                    "status": "PASS" if summary["ready_for_manifest"] else "REVIEW_REQUIRED", "binding": binding,
                    "summary": summary, "recovered_by_task": dict(repaired),
                    "scope": "Copied sealed known v1/v2 candidate rows; replayed only remaining blocking exclusions; reused MP3 header audits; WAV stat checked for recovered rows"})
        result = tool.seal(output_dir, "audit_manifest.json", {"format": tool.FORMAT,
                           "status": "PASS" if summary["ready_for_manifest"] else "REVIEW_REQUIRED", "binding": binding, "summary": summary},
                           (".state.json", "roots.json", "candidates.sqlite", "excluded.jsonl", "audio_headers.jsonl",
                            "audit_report.json", "repair_parent.json", "repair_log.jsonl"))
        event = "STAGE1_AUDIT_READY" if summary["ready_for_manifest"] else "STAGE1_AUDIT_REVIEW"
        emit(event, output=str(output_dir), **summary)
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    base = tool.HOME / "data/SamsoneSpeech"
    p.add_argument("--source-dir", type=Path, default=base / "stage1_400k_v2")
    p.add_argument("--output-dir", type=Path, default=base / "stage1_400k_v3")
    args = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        result = repair(args.source_dir, args.output_dir)
        return 0 if result["summary"]["ready_for_manifest"] else 3
    except Exception as exc:
        emit("FAILED", error=f"{type(exc).__name__}: {exc}", output=str(args.output_dir))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
