"""CPU-only admission and fixed Stage-1 manifests; no decoding or audio writes."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import sqlite3
import struct
import sys
import time
import unicodedata

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from samsone_speech_stage1_prepare.prompts import ASR_PROMPTS, PARALINGUISTIC_PROMPTS, DAILYTALK_PROMPT
    from samsone_speech_stage1_prepare.audio_info import wav_info, mp3_info
else:
    from .prompts import ASR_PROMPTS, PARALINGUISTIC_PROMPTS, DAILYTALK_PROMPT
    from .audio_info import wav_info, mp3_info
from aural_data_prepare.prepare import (atomic_json, canonical, digest, emit, exclusive_lock,
                                       file_sha256, load_json, read_jsonl, regular, reject_symlink, walk_files)
from aural_data_prepare.text_view import Encoder, normalize, RESERVED, ASSET_SHA

FORMAT = "samsone_speech_stage1_candidates_v1"
TRAIN_FORMAT = "samsone_speech_stage1_fixed_draws_v1"
HOME = Path("/hpc_stor03/sjtu_home/jinwei.zhang")
PUBLIC = Path("/hpc_stor03/public/shared/data")
TASKS = ("swbd", "paraspeechcaps", "dailytalk")
DEFAULT_QUOTAS = {"swbd": 240000, "paraspeechcaps": 120000, "dailytalk": 40000}
EMOTIONS = {"happiness", "surprise", "sadness", "disgust", "anger", "fear", "neutral"}
RECIPE = {
    "sampling_seed": 1234, "max_sequence_tokens": 1024, "max_audio_seconds": 30,
    "audio_positions_and_sep": 52, "daily_emotion_repeats": 4,
    "dailytalk": "audio_t + respond. answer: ; target text_t+1; no history; target emotion",
    "neutral_fill": "complete shuffled cycles without replacement, then shuffled remainder",
    "paraspeechcaps_caption": "first nonempty text_description; 1 audio = 1 candidate",
    "prompt_assignment": "SHA256(seed,task,candidate_key) mod 25; fixed before length checks",
    "swbd": "exclude missing calls/invalid intervals/nonlexical events/over30; keep short lexical replies",
    "unknown_text_symbols": "record blocking exclusion, never silently strip or skip to fill quota",
    "loss": "plain full target text + single EOS; prompt/audio/padding masked; no CoT tags",
    "normalization": "same english_ascii_surface_v1 as AURAL text view",
    "pcm_cut": "decimal seconds to native frames ROUND_HALF_UP; end exclusive",
    "audio_decoding_performed": False,
}


class Rejected(ValueError):
    def __init__(self, reason, detail="", *, blocking=False):
        self.reason, self.detail, self.blocking = reason, str(detail), blocking
        super().__init__(f"{reason}: {detail}")


def stable_hash(*values):
    return digest(list(values))


def source_identity(path):
    p = Path(path)
    return {"bytes": regular(p).st_size, "sha256": file_sha256(p)}


def code_identity():
    here = Path(__file__).resolve().parent
    paths = [*here.glob("*.py"), here.parent / "aural_data_prepare/prepare.py",
             here.parent / "aural_data_prepare/text_view.py"]
    return {p.relative_to(here.parent).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(paths)}


def jsonl_line(handle, value):
    handle.write((canonical(value) + "\n").encode("utf-8"))


def seal(directory, name, value, artifacts):
    result = {**value, "artifacts": {item: source_identity(directory / item) for item in artifacts}}
    result["manifest_sha256"] = digest(result)
    atomic_json(directory / name, result)
    return result


def verified_manifest(directory, name, *, binding=None):
    value = load_json(directory / name)
    if digest({k: v for k, v in value.items() if k != "manifest_sha256"}) != value.get("manifest_sha256"):
        raise ValueError("manifest checksum differs")
    if binding is not None and value["binding"] != binding:
        raise ValueError("manifest belongs to another input/code/recipe")
    for name, identity in value["artifacts"].items():
        if Path(name).name != name or source_identity(directory / name) != identity:
            raise ValueError(f"artifact changed: {name}")
    return value


def source_inventory(args):
    swbd = Path(args.swbd_root)
    transcripts = sorted((p for p in walk_files(swbd / "transcriptions/swb_ms98_transcriptions")
                          if p.name.endswith("-trans.text")), key=lambda p: p.as_posix())
    if not transcripts:
        raise ValueError("no SWBD segment -trans.text files")
    para = sorted(Path(args.para_metadata).glob("train_scaled-*.parquet"))
    if not para:
        raise ValueError("no ParaSpeechCaps train_scaled Parquet files")
    metadata = {"swbd": [{"relative": p.relative_to(swbd).as_posix(), **source_identity(p)} for p in transcripts],
                "paraspeechcaps": [{"relative": p.name, **source_identity(p)} for p in para],
                "dailytalk": {"relative": "metadata.json", **source_identity(Path(args.daily_root) / "metadata.json")}}
    return metadata


def within_length(encoded):
    if encoded["total_tokens"] > 1024:
        raise Rejected("total_tokens_over1024", encoded["total_tokens"])
    return encoded


class TextEncoder:
    def __init__(self):
        self.backend = Encoder()
        self.prompt_cache = {}

    def encode(self, task, key, target, seed):
        prompts = ASR_PROMPTS if task == "swbd" else PARALINGUISTIC_PROMPTS if task == "paraspeechcaps" else [DAILYTALK_PROMPT]
        prompt_id = int(stable_hash(seed, task, key), 16) % len(prompts)
        prompt = prompts[prompt_id]
        if not prompt.endswith(" answer: ") or prompt.count("answer:") != 1:
            raise ValueError("complete prompt must contain exactly one final answer cue")
        if prompt != prompt.lower():
            raise ValueError("Samsone input prompt must be lowercase before tokenization")
        if not isinstance(target, str) or not target.strip():
            raise Rejected("empty_target")
        if RESERVED.search(target):
            raise Rejected("text_reserved_delimiter", target, blocking=True)
        try:
            normalized = normalize(target)
        except ValueError as exc:
            raise Rejected("text_normalization_unhandled", exc, blocking=True) from exc
        if not normalized or not re.search(r"[a-z0-9]", normalized):
            raise Rejected("empty_or_nonlexical_normalized_target")
        if normalized != normalized.lower():
            raise Rejected("text_lowercase_contract", key, blocking=True)
        token = self.backend.tokenizer
        if prompt not in self.prompt_cache:
            self.prompt_cache[prompt] = token.encode(prompt, add_special_tokens=False).ids
        p = self.prompt_cache[prompt]
        t = token.encode(normalized + "<|endoftext|>", add_special_tokens=False).ids
        if 0 in p or not t or t[-1] != 0 or t.count(0) != 1:
            raise Rejected("text_eos_boundary", key, blocking=True)
        try:
            p = [self.backend.reverse_map[x] for x in p]
            t = [self.backend.reverse_map[x] for x in t]
        except KeyError as exc:
            raise Rejected("text_pruned_vocab_missing", exc, blocking=True) from exc
        return {"prompt_id": prompt_id, "prompt": prompt, "target": normalized,
                "pre_audio_tokens": [], "post_audio_tokens": p + t,
                "response_mask": [0] * len(p) + [1] * len(t),
                "prompt_tokens": len(p), "target_tokens": len(t), "total_tokens": 52 + len(p) + len(t)}


def clean_swbd(text):
    """Explicit lexical/event policy; ambiguous annotations block final build."""
    result = re.sub(r"</?[be]_aside>", " ", text, flags=re.IGNORECASE)
    for event in ("silence", "noise", "vocalized-noise", "laughter"):
        result = re.sub(r"\[" + event + r"\]", " ", result, flags=re.IGNORECASE)
    result = re.sub(r"\[laughter-([^\[\]]+)\]", r"\1", result, flags=re.IGNORECASE)
    if re.search(r"\[(?:vocalized-noise|noise|laughter)-?\]", result, flags=re.IGNORECASE):
        raise Rejected("swbd_annotation_unknown", result, blocking=True)
    if re.search(r"\[(?:inaudible|unintelligible|unintell(?:igible)?)\]", result, flags=re.IGNORECASE):
        raise Rejected("swbd_unintelligible")
    # A bracketed word embedded in a larger token marks an unspoken fragment.
    result = re.sub(r"(?<=[A-Za-z])\[[A-Za-z'_-]+\]", "", result)
    result = re.sub(r"\[[A-Za-z'_-]+\](?=[A-Za-z])", "", result)
    # Remaining word alternatives/isolated brackets are ambiguous: do not guess.
    if re.search(r"[\[\]{}<>]", result):
        raise Rejected("swbd_annotation_unknown", result, blocking=True)
    return " ".join(result.split())


def decimal_frames(seconds, rate):
    try:
        value = Decimal(str(seconds))
    except InvalidOperation as exc:
        raise Rejected("invalid_interval", seconds) from exc
    if not value.is_finite():
        raise Rejected("invalid_interval")
    return int((value * rate).to_integral_value(rounding=ROUND_HALF_UP))


class AudioCache:
    def __init__(self):
        self.entries = {}

    def get(self, root_name, root, relative, *, mp3=False):
        rel = PurePosixPath(relative)
        if rel.is_absolute() or ".." in rel.parts or "\\" in relative:
            raise Rejected("invalid_audio_relative_path", relative, blocking=True)
        path = Path(root) / Path(*rel.parts)
        cache_key = root_name + ":" + relative
        if cache_key in self.entries:
            return self.entries[cache_key]
        try:
            before = regular(path)
            if before.st_size <= 0:
                raise ValueError("empty audio")
            info = mp3_info(path) if mp3 else wav_info(path)
            after = regular(path)
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("audio changed during header inspection")
        except FileNotFoundError as exc:
            raise Rejected("missing_audio", relative) from exc
        except (OSError, ValueError) as exc:
            raise Rejected("audio_header_invalid", f"{relative}: {exc}") from exc
        entry = {"root": root_name, "relative_path": relative, "bytes": before.st_size,
                 "mtime_ns": before.st_mtime_ns, **info}
        self.entries[cache_key] = entry
        return entry


def swbd_rows(args, cache):
    root = Path(args.swbd_root)
    files = sorted(p for p in walk_files(root / "transcriptions/swb_ms98_transcriptions") if p.name.endswith("-trans.text"))
    for path in files:
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                parts = line.strip().split(maxsplit=3)
                original = {"transcript_file": path.relative_to(root).as_posix(), "line": line_number, "raw": line.rstrip("\r\n")}
                key = "swbd:" + parts[0]
                yield key, original, parts


def admit_swbd(parts, original, root, cache):
    if len(parts) != 4:
        raise Rejected("swbd_malformed_line", original, blocking=True)
    segment, start, end, transcript = parts
    match = re.fullmatch(r"sw(\d{4})([AB])-ms98-[ab]-\d+", segment, flags=re.IGNORECASE)
    if not match:
        raise Rejected("swbd_invalid_segment_id", segment, blocking=True)
    try:
        begin, finish = Decimal(start), Decimal(end)
    except InvalidOperation as exc:
        raise Rejected("invalid_interval", f"{start} {end}") from exc
    if not begin.is_finite() or not finish.is_finite() or begin < 0 or finish <= begin:
        raise Rejected("invalid_interval")
    if finish - begin > Decimal(30):
        raise Rejected("audio_over30s")
    if match[1] in ("2289", "4361", "4379"):
        raise Rejected("known_missing_call")
    cleaned = clean_swbd(transcript)
    if not re.search(r"[A-Za-z0-9]", cleaned):
        raise Rejected("swbd_nonlexical_only")
    relative = f"audio/swb1/sw{match[1]}_{match[2].lower()}.wav"
    entry = cache.get("swbd", root, relative)
    if entry["channels"] != 1:
        raise Rejected("swbd_expected_split_mono_channel", relative, blocking=True)
    first, last = decimal_frames(start, entry["sample_rate"]), decimal_frames(end, entry["sample_rate"])
    if first < 0 or last <= first or last > entry["total_frames"]:
        raise Rejected("swbd_interval_outside_recording")
    return cleaned, {"kind": "pcm_segment", "source": entry, "start_frame": first, "end_frame": last,
                     "duration_seconds": (last - first) / entry["sample_rate"],
                     "annotated_start_seconds": start, "annotated_end_seconds": end}


def daily_rows(root):
    data = load_json(Path(root) / "metadata.json")
    if not isinstance(data, dict):
        raise ValueError("DailyTalk metadata root must be dict")
    for dialogue, turns in sorted(data.items(), key=lambda kv: int(kv[0])):
        if not isinstance(turns, dict):
            raise ValueError(f"DailyTalk turns must be dict: {dialogue}")
        ordered = sorted(turns.items(), key=lambda kv: int(kv[0]))
        for index in range(len(ordered) - 1):
            turn, current = ordered[index]
            next_turn, reply = ordered[index + 1]
            original = {"dialogue_id": dialogue, "input_turn_id": turn, "target_turn_id": next_turn,
                        "input": current, "reply": reply}
            yield f"dailytalk:{dialogue}:{turn}->{next_turn}", original


def admit_daily(original, root, cache):
    current, reply = original["input"], original["reply"]
    if int(original["target_turn_id"]) != int(original["input_turn_id"]) + 1:
        raise Rejected("dailytalk_nonconsecutive_turn", original, blocking=True)
    if current.get("speaker") not in (0, 1) or reply.get("speaker") not in (0, 1):
        raise Rejected("dailytalk_invalid_speaker", original, blocking=True)
    if current["speaker"] == reply["speaker"]:
        raise Rejected("dailytalk_same_speaker_reply", original, blocking=True)
    emotion = str(reply.get("emotion", "")).lower().replace(" ", "")
    emotion = "neutral" if emotion in ("noemotion", "neutral") else emotion
    if emotion not in EMOTIONS:
        raise Rejected("dailytalk_unknown_emotion", emotion, blocking=True)
    if current.get("dialog_idx") != int(original["dialogue_id"]) or reply.get("dialog_idx") != int(original["dialogue_id"]):
        raise Rejected("dailytalk_dialogue_id_mismatch", original, blocking=True)
    relative = f"data/{original['dialogue_id']}/{original['input_turn_id']}_{current['speaker']}_d{original['dialogue_id']}.wav"
    entry = cache.get("dailytalk", root, relative)
    if entry["duration_seconds"] > 30:
        raise Rejected("audio_over30s")
    return reply.get("text"), emotion, {"kind": "whole_file", "source": entry,
                                       "duration_seconds": entry["duration_seconds"]}


def para_rows(folder):
    import pyarrow.parquet as pq
    columns = ["source", "relative_audio_path", "text_description", "duration", "speakerid"]
    for path in sorted(Path(folder).glob("train_scaled-*.parquet")):
        with pq.ParquetFile(path) as parquet:
            index = 0
            for batch in parquet.iter_batches(batch_size=1024, columns=columns):
                for row in batch.to_pylist():
                    yield "paraspeechcaps:" + str(row["relative_audio_path"]), {"parquet": path.name, "row": index, **row}
                    index += 1
            if index != parquet.metadata.num_rows:
                raise ValueError("ParaSpeechCaps footer/read count differs")


def admit_para_metadata(original):
    if original["source"] != "emilia":
        raise Rejected("para_non_emilia", blocking=True)
    path = original["relative_audio_path"]
    if not isinstance(path, str) or not re.fullmatch(r"EN/EN_B\d+/EN_B\d+_S\d+/mp3/[^/]+\.mp3", path):
        raise Rejected("para_invalid_relative_path", path, blocking=True)
    duration = original["duration"]
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise Rejected("para_invalid_metadata_duration")
    if duration > 30:
        raise Rejected("para_metadata_over30s")
    captions = original["text_description"]
    if not isinstance(captions, list):
        raise Rejected("para_invalid_caption_list", blocking=True)
    caption = next(((i, x) for i, x in enumerate(captions) if isinstance(x, str) and x.strip()), None)
    if caption is None:
        raise Rejected("para_empty_caption")
    return caption


def quotas_ready(eligible, args):
    emotional = eligible.get("daily_emotional", 0)
    neutral_needed = args.daily_quota - args.daily_repeats * emotional
    gaps = {"swbd": max(0, args.swbd_quota - eligible.get("swbd", 0)),
            "paraspeechcaps": max(0, args.para_quota - eligible.get("para_audio_valid", 0))}
    if neutral_needed < 0:
        gaps["dailytalk_emotional_exceeds_budget"] = -neutral_needed
    if neutral_needed > 0 and eligible.get("daily_neutral", 0) == 0:
        gaps["dailytalk_no_neutral_to_fill"] = neutral_needed
    if emotional + eligible.get("daily_neutral", 0) == 0:
        gaps["dailytalk_empty"] = args.daily_quota
    return not any(gaps.values()), gaps, neutral_needed


def open_db(path, *, fresh=False):
    if fresh and path.exists():
        regular(path)
        path.unlink()  # Exact owned scratch file, never an input or recursive deletion.
    reject_symlink(path)
    db = sqlite3.connect(str(path))
    if fresh:
        db.executescript("""
        PRAGMA journal_mode=DELETE;
        CREATE TABLE candidates (key TEXT PRIMARY KEY, task TEXT NOT NULL, group_name TEXT,
          selection_hash TEXT NOT NULL, record TEXT NOT NULL, selected INTEGER NOT NULL DEFAULT 0);
        """)
    return db


def insert_candidate(db, row, seed):
    key = row["candidate_key"]
    db.execute("INSERT INTO candidates(key,task,group_name,selection_hash,record) VALUES(?,?,?,?,?)",
               (key, row["task"], row.get("emotion"), stable_hash(seed, "sample", key), canonical(row)))


def recheck_audio(cache, roots):
    for entry in cache.entries.values():
        path = roots[entry["root"]] / entry["relative_path"]
        current = regular(path)
        if (current.st_size, current.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
            raise ValueError(f"audio changed after admission: {path}")


def audit(args):
    root = Path(args.output_dir)
    reject_symlink(root)
    root = root.resolve()
    roots = {"swbd": Path(args.swbd_root).resolve(strict=True), "emilia": Path(args.emilia_root).resolve(strict=True),
             "dailytalk": Path(args.daily_root).resolve(strict=True), "para_metadata": Path(args.para_metadata).resolve(strict=True)}
    if any(p == root or p in root.parents or root in p.parents for p in roots.values()):
        raise ValueError("output must not overlap original input roots")
    root.parent.mkdir(parents=True, exist_ok=True)
    emit("AUDIT_INPUTS", message="Hash metadata; inspect audio headers only; no waveform decoding")
    inventory = source_inventory(args)
    # Validate real tokenizer assets even when reusing an existing audit.
    encoder = TextEncoder()
    binding = {"format": FORMAT, "code": code_identity(), "metadata_inventory": inventory,
               "tokenizer_assets": ASSET_SHA, "recipe": {**RECIPE, "sampling_seed": args.seed,
                    "unicode_database": unicodedata.unidata_version,
                    "tokenizers_version": __import__("tokenizers").__version__,
                    "daily_emotion_repeats": args.daily_repeats, "quotas": {"swbd": args.swbd_quota,
                    "paraspeechcaps": args.para_quota, "dailytalk": args.daily_quota}}}
    with exclusive_lock(root.with_name(root.name + ".lock")):
        state = {"binding": binding}
        if root.exists():
            if not (root / ".state.json").is_file() or load_json(root / ".state.json") != state:
                raise ValueError("output not owned by this input/code/recipe; use a new output directory")
            if (root / "audit_manifest.json").exists():
                saved = verified_manifest(root, "audit_manifest.json", binding=binding)
                event = "STAGE1_AUDIT_READY" if saved["summary"]["ready_for_manifest"] else "STAGE1_AUDIT_REVIEW"
                emit(event, reused=True, **saved["summary"])
                return saved
        else:
            root.mkdir()
            atomic_json(root / ".state.json", state)
        # Inputs may use mount aliases: they are hints, content inventory is binding.
        atomic_json(root / "roots.json", {k: str(v) for k, v in roots.items()})
        db = open_db(root / "candidates.sqlite", fresh=True)
        stats, eligible, reasons, block_reasons = Counter(), Counter(), Counter(), Counter()
        max_tokens, max_seconds, daily_emotions, prompt_counts = Counter(), Counter(), Counter(), Counter()
        cache = AudioCache()
        excluded_path = root / "excluded.jsonl.partial"
        reject_symlink(excluded_path)
        start = time.monotonic()
        try:
            with excluded_path.open("wb") as excluded:
                def reject(task, key, original, exc):
                    reasons[task + ":" + exc.reason] += 1
                    if exc.blocking:
                        block_reasons[task + ":" + exc.reason] += 1
                    jsonl_line(excluded, {"task": task, "candidate_key": key, "reason": exc.reason,
                                          "detail": exc.detail, "blocking": exc.blocking, "original": original})

                def record(task, key, target, original, audio=None, emotion=None):
                    encoded = within_length(encoder.encode(task, key, target, args.seed))
                    row = {"task": task, "candidate_key": key, "original_target": target,
                           "original": original, **encoded}
                    if audio is not None:
                        row["audio"] = audio
                        max_seconds[task] = max(max_seconds[task], audio["duration_seconds"])
                    if emotion is not None:
                        row["emotion"] = emotion
                    max_tokens[task] = max(max_tokens[task], encoded["total_tokens"])
                    prompt_counts[task + ":" + str(encoded["prompt_id"])] += 1
                    insert_candidate(db, row, args.seed)
                    return row

                for key, original, parts in swbd_rows(args, cache):
                    stats["swbd_input"] += 1
                    try:
                        target, audio = admit_swbd(parts, original, roots["swbd"], cache)
                        record("swbd", key, target, original, audio)
                        eligible["swbd"] += 1
                    except Rejected as exc:
                        reject("swbd", key, original, exc)
                    if stats["swbd_input"] % args.progress_every == 0:
                        emit("AUDIT_PROGRESS", task="swbd", scanned=stats["swbd_input"], eligible=eligible["swbd"])
                db.commit()
                emit("TASK_AUDITED", task="swbd", scanned=stats["swbd_input"], eligible=eligible["swbd"])

                for key, original in daily_rows(roots["dailytalk"]):
                    stats["daily_input_pairs"] += 1
                    try:
                        target, emotion, audio = admit_daily(original, roots["dailytalk"], cache)
                        record("dailytalk", key, target, original, audio, emotion)
                        daily_emotions[emotion] += 1
                        eligible["daily_neutral" if emotion == "neutral" else "daily_emotional"] += 1
                    except Rejected as exc:
                        reject("dailytalk", key, original, exc)
                db.commit()
                emit("TASK_AUDITED", task="dailytalk", input_pairs=stats["daily_input_pairs"], target_emotions=dict(daily_emotions))

                for key, original in para_rows(roots["para_metadata"]):
                    stats["para_metadata_input"] += 1
                    try:
                        caption_index, target = admit_para_metadata(original)
                        original = {**original, "selected_caption_index": caption_index}
                        record("paraspeechcaps", key, target, original)
                        eligible["para_metadata"] += 1
                    except Rejected as exc:
                        reject("paraspeechcaps", key, original, exc)
                    if stats["para_metadata_input"] % args.progress_every == 0:
                        db.commit()
                        emit("AUDIT_PROGRESS", task="paraspeechcaps_metadata", scanned=stats["para_metadata_input"], eligible=eligible["para_metadata"])
                db.commit()
                db.execute("CREATE INDEX selection_order ON candidates(task,selection_hash,key)")
                db.commit()
                # Deterministically scan audio in selection order, replacing only
                # explicitly rejected candidates, until the fixed quota is filled.
                read_cursor = db.execute("SELECT key,record FROM candidates WHERE task='paraspeechcaps' ORDER BY selection_hash,key")
                for key, value in read_cursor:
                    if eligible["para_audio_valid"] >= args.para_quota:
                        break
                    import json
                    row = json.loads(value)
                    stats["para_audio_checked"] += 1
                    try:
                        source = cache.get("emilia", roots["emilia"], row["original"]["relative_audio_path"], mp3=True)
                        if source["duration_seconds"] > 30:
                            raise Rejected("audio_over30s", source["duration_seconds"])
                        if abs(source["duration_seconds"] - row["original"]["duration"]) > .25:
                            raise Rejected("para_header_metadata_duration_mismatch", source["duration_seconds"])
                        row["audio"] = {"kind": "whole_file", "source": source, "duration_seconds": source["duration_seconds"]}
                        db.execute("UPDATE candidates SET selected=1,record=? WHERE key=?", (canonical(row), key))
                        eligible["para_audio_valid"] += 1
                        max_seconds["paraspeechcaps"] = max(max_seconds["paraspeechcaps"], source["duration_seconds"])
                    except Rejected as exc:
                        reject("paraspeechcaps_audio", key, row["original"], exc)
                    if stats["para_audio_checked"] % 10000 == 0:
                        db.commit()
                        emit("AUDIT_PROGRESS", task="paraspeechcaps_audio", checked=stats["para_audio_checked"], eligible=eligible["para_audio_valid"])
                db.commit()
                excluded.flush()
                os.fsync(excluded.fileno())
            reject_symlink(root / "excluded.jsonl")
            os.replace(excluded_path, root / "excluded.jsonl")
            recheck_audio(cache, roots)
            if source_inventory(args) != inventory or code_identity() != binding["code"]:
                raise ValueError("metadata or preparation code changed during audit")
            cache_path = root / "audio_headers.jsonl.partial"
            reject_symlink(cache_path)
            with cache_path.open("wb") as handle:
                for key in sorted(cache.entries):
                    jsonl_line(handle, cache.entries[key])
            os.replace(cache_path, root / "audio_headers.jsonl")
            capacity, gaps, neutral = quotas_ready(eligible, args)
            ready = capacity and not block_reasons
            summary = {"input_counts": dict(stats), "eligible_counts": dict(eligible), "target_reply_emotions": dict(daily_emotions),
                       "daily_emotional_exposures": args.daily_repeats * eligible["daily_emotional"],
                       "daily_neutral_draws_required": neutral, "quotas_ready": capacity, "quota_shortfalls": gaps,
                       "blocking_exclusions": dict(block_reasons), "exclusion_reasons": dict(reasons),
                       "max_total_tokens": dict(max_tokens), "max_audio_seconds": dict(max_seconds),
                       "ready_for_manifest": ready, "audio_decoding_performed": False,
                       "elapsed_seconds": round(time.monotonic() - start, 2)}
            atomic_json(root / "audit_report.json", {"format": FORMAT, "status": "PASS" if ready else "REVIEW_REQUIRED",
                        "binding": binding, "summary": summary, "prompt_assignment_counts_candidates": dict(prompt_counts),
                        "scope": "Full SWBD and DailyTalk; full Para metadata/text, deterministic random-prefix audio inspection until quota; no audio decoding"})
        finally:
            db.close()
        manifest = seal(root, "audit_manifest.json", {"format": FORMAT, "status": "PASS" if summary["ready_for_manifest"] else "REVIEW_REQUIRED",
                        "binding": binding, "summary": summary},
                        (".state.json", "roots.json", "candidates.sqlite", "excluded.jsonl", "audio_headers.jsonl", "audit_report.json"))
        emit("STAGE1_AUDIT_READY" if summary["ready_for_manifest"] else "STAGE1_AUDIT_REVIEW", **summary)
        return manifest


def daily_draws(rows, quota, repeats, seed):
    emotional = [r for r in rows if r[1] != "neutral"]
    neutral = [r for r in rows if r[1] == "neutral"]
    remaining = quota - len(emotional) * repeats
    if remaining < 0 or remaining > 0 and not neutral:
        raise ValueError("DailyTalk candidate groups cannot satisfy fixed budget")
    draws = [key for key, _ in emotional for _ in range(repeats)]
    cycle = 0
    while remaining:
        order = sorted(neutral, key=lambda r: stable_hash(seed, "daily-neutral-cycle", cycle, r[0]))
        chosen = order[:remaining]
        draws.extend(key for key, _ in chosen)
        remaining -= len(chosen)
        cycle += 1
    return draws


def build(root):
    root = Path(root).resolve(strict=True)
    with exclusive_lock(root.with_name(root.name + ".lock")):
        admitted = verified_manifest(root, "audit_manifest.json")
        if admitted["binding"]["code"] != code_identity():
            raise ValueError("preparation code changed after audit; use a fresh audit directory")
        if not admitted["summary"]["ready_for_manifest"]:
            raise ValueError("audit has quota shortfalls or blocking exclusions; inspect audit report")
        if (root / "manifest.json").exists():
            saved = verified_manifest(root, "manifest.json", binding=admitted["binding"])
            emit("STAGE1_MANIFEST_READY", reused=True, **saved["summary"])
            return saved
        recipe = admitted["binding"]["recipe"]
        quotas, seed = recipe["quotas"], recipe["sampling_seed"]
        roots = {k: Path(v) for k, v in load_json(root / "roots.json").items()}
        db = sqlite3.connect(f"file:{(root / 'candidates.sqlite').as_posix()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            selected = {"swbd": [x["key"] for x in db.execute("SELECT key FROM candidates WHERE task='swbd' ORDER BY selection_hash,key LIMIT ?", (quotas["swbd"],))],
                        "paraspeechcaps": [x["key"] for x in db.execute("SELECT key FROM candidates WHERE task='paraspeechcaps' AND selected=1 ORDER BY selection_hash,key")]}
            daily = [(x["key"], x["group_name"]) for x in db.execute("SELECT key,group_name FROM candidates WHERE task='dailytalk' ORDER BY key")]
            selected["dailytalk"] = daily_draws(daily, quotas["dailytalk"], recipe["daily_emotion_repeats"], seed)
            for task in TASKS:
                if len(selected[task]) != quotas[task]:
                    raise ValueError(f"selection count differs from quota: {task}")
            exposures, per_candidate = [], Counter()
            for task in TASKS:
                for key in selected[task]:
                    repeat = per_candidate[key]
                    per_candidate[key] += 1
                    draw_id = key + ":draw:" + str(repeat)
                    exposures.append((stable_hash(seed, "mixed-order", draw_id), key, draw_id, repeat))
            exposures.sort()
            counts, prompts, emotions = Counter(), Counter(), Counter()
            audio_items, sources, checked_sources = {}, {}, set()
            names = ("train.jsonl", "offsets.u64", "audio_plan.jsonl", "staging_sources.jsonl")
            handles = {}
            import json
            try:
                for name in names:
                    path = root / (name + ".partial")
                    reject_symlink(path)
                    handles[name] = path.open("wb")
                for index, (_, key, draw_id, occurrence) in enumerate(exposures):
                    row = json.loads(db.execute("SELECT record FROM candidates WHERE key=?", (key,)).fetchone()[0])
                    source = row["audio"]["source"]
                    path = roots[source["root"]] / source["relative_path"]
                    source_key = source["root"] + ":" + source["relative_path"]
                    if source_key not in checked_sources:
                        stamp = regular(path)
                        if (stamp.st_size, stamp.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
                            raise ValueError(f"selected audio changed since audit: {path}")
                        checked_sources.add(source_key)
                    audio_id = digest(row["audio"])
                    original = row.pop("original")
                    row.update(row_index=index, draw_id=draw_id, occurrence=occurrence,
                               original=original, audio_id=audio_id)
                    handles["offsets.u64"].write(struct.pack("<Q", handles["train.jsonl"].tell()))
                    jsonl_line(handles["train.jsonl"], row)
                    audio_items.setdefault(audio_id, {"audio_id": audio_id, "audio": row["audio"], "reference_rows": 0})["reference_rows"] += 1
                    sources.setdefault(source_key, {"source": source, "reference_rows": 0})["reference_rows"] += 1
                    counts[row["task"]] += 1
                    prompts[row["task"] + ":" + str(row["prompt_id"])] += 1
                    if "emotion" in row:
                        emotions[row["emotion"]] += 1
                handles["offsets.u64"].write(struct.pack("<Q", handles["train.jsonl"].tell()))
                for key in sorted(audio_items):
                    jsonl_line(handles["audio_plan.jsonl"], audio_items[key])
                for key in sorted(sources):
                    jsonl_line(handles["staging_sources.jsonl"], sources[key])
                for handle in handles.values():
                    handle.flush()
                    os.fsync(handle.fileno())
            finally:
                for handle in handles.values():
                    handle.close()
            if verified_manifest(root, "audit_manifest.json")["manifest_sha256"] != admitted["manifest_sha256"]:
                raise ValueError("audit changed while building fixed manifest")
            for name in names:
                reject_symlink(root / name)
                os.replace(root / (name + ".partial"), root / name)
            total = sum(counts.values())
            summary = {"rows": total, "task_rows": dict(counts), "daily_target_emotion_draws": dict(emotions),
                       "unique_candidate_rows": len(per_candidate), "unique_audio_inputs": len(audio_items),
                       "unique_source_files": len(sources), "source_bytes_if_staged_before_swbd_cut": sum(x["source"]["bytes"] for x in sources.values()),
                       "max_sequence_tokens": 1024, "max_audio_seconds": 30,
                       "audio_decode_or_copy_performed": False,
                       "swbd_cut_status": "PLANNED_ONLY; exact frame ranges saved; audio materialization is a later step",
                       "optimizer_steps_if_gbs128": math.ceil(total / 128),
                       "warmup_steps_if_5percent": math.ceil(math.ceil(total / 128) * .05)}
            atomic_json(root / "sampling_report.json", {"format": TRAIN_FORMAT, "status": "PASS", "summary": summary,
                        "prompt_counts": dict(prompts), "binding": admitted["binding"],
                        "warning": "train.jsonl references whole files and exact SWBD segments; do not feed full-call WAV to utterance targets"})
            result = seal(root, "manifest.json", {"format": TRAIN_FORMAT, "status": "PASS", "binding": admitted["binding"],
                          "audit_manifest_sha256": admitted["manifest_sha256"], "summary": summary},
                          (*names, "sampling_report.json"))
            emit("STAGE1_MANIFEST_READY", reused=False, **summary)
            return result
        finally:
            db.close()


def report(root, limit=6):
    root = Path(root).resolve(strict=True)
    saved = load_json(root / "audit_report.json")
    emit("STAGE1_AUDIT_SUMMARY", **saved["summary"])
    shown = 0
    for item in read_jsonl(root / "excluded.jsonl"):
        if item["blocking"]:
            emit("BLOCKING_EXAMPLE", task=item["task"], candidate_key=item["candidate_key"],
                 reason=item["reason"], detail=item["detail"][:240])
            shown += 1
            if shown >= limit:
                break


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "build", "verify", "report"))
    p.add_argument("--swbd-root", type=Path, default=PUBLIC / "asr/rawdata/SWBD1")
    p.add_argument("--para-metadata", type=Path, default=HOME / "data/Para/data")
    p.add_argument("--emilia-root", type=Path, default=PUBLIC / "tts/Emilia_Dataset/raw")
    p.add_argument("--daily-root", type=Path, default=PUBLIC / "tts/dailytalk")
    p.add_argument("--output-dir", type=Path, default=HOME / "data/SamsoneSpeech/stage1_400k_v1")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--swbd-quota", type=int, default=240000)
    p.add_argument("--para-quota", type=int, default=120000)
    p.add_argument("--daily-quota", type=int, default=40000)
    p.add_argument("--daily-repeats", type=int, default=4)
    p.add_argument("--progress-every", type=int, default=100000)
    args = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        if min(args.swbd_quota, args.para_quota, args.daily_quota, args.daily_repeats, args.progress_every) <= 0:
            raise ValueError("quotas/repeats/progress interval must be positive")
        if args.action == "audit":
            result = audit(args)
            return 0 if result["summary"]["ready_for_manifest"] else 3
        if args.action == "report":
            report(args.output_dir)
            return 0
        if args.action == "build":
            build(args.output_dir)
        else:
            root = args.output_dir.resolve(strict=True)
            with exclusive_lock(root.with_name(root.name + ".lock")):
                admitted = verified_manifest(root, "audit_manifest.json")
                if (root / "manifest.json").exists():
                    final = verified_manifest(root, "manifest.json", binding=admitted["binding"])
                    if final["audit_manifest_sha256"] != admitted["manifest_sha256"]:
                        raise ValueError("audit/training binding differs")
                    emit("STAGE1_MANIFEST_VERIFIED", **final["summary"])
                else:
                    emit("STAGE1_AUDIT_VERIFIED", **admitted["summary"])
    except Exception as exc:
        emit("FAILED", error=f"{type(exc).__name__}: {exc}", output=str(args.output_dir))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
