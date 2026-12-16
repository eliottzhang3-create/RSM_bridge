"""Build Samsone CoT tokens from exported metadata, without reading any audio."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import struct
import sys
import unicodedata

if __package__ in (None, ""):
    from prepare import (BASE, CJK_RE, DATASETS, FORMAT, ARTIFACTS, audio_path, atomic_json,
                         canonical, digest, emit, exclusive_lock, file_sha256, load_json,
                         metadata_digest, read_jsonl, regular, reject_symlink, validate_text)
else:
    from .prepare import (BASE, CJK_RE, DATASETS, FORMAT, ARTIFACTS, audio_path, atomic_json,
                          canonical, digest, emit, exclusive_lock, file_sha256, load_json,
                          metadata_digest, read_jsonl, regular, reject_symlink, validate_text)

VIEW_FORMAT = "samsone356m_aural_cot_text_v1"
HERE = Path(__file__).resolve().parent
TOKENIZER_ROOT = HERE.parent / "samsone356m_s2_full_finetune/assets/smollm2-360m"
PRUNE_MAP = HERE.parent / "samsone_stage1/prune_map.json"
ASSET_SHA = {
    "config.json": "c3eff543ac72ef5d06fdb64596ea4f5f7c232f069fdcef8e1e169558cafee58e",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "prune_map.json": "da3f79b19aec1dc82b2f4688e9f7da1830c1031f0ff7da63cf97bddfa5eae4a8",
}
RECIPE = {
    "normalization": "english_ascii_surface_v1",
    "unicode_database": unicodedata.unidata_version,
    "input": "empty pretext; SEP + audio50 + SEP; normalized instruction + ' answer: '",
    "target": "<think>{normalized reasoning}</think><answer>{normalized response}</answer> + EOS0",
    "audio_and_sep_positions": 52, "eos_id": 0, "padding": "dynamic_right_not_counted_in_length",
    "loss": "complete target including markers and one EOS; prompt/audio/padding masked",
    "non_english_response": "exclude rows containing CJK characters in response; preserve source assets",
    "overlength": "exclude total_tokens > max_sequence_tokens; never truncate",
    "transcript": "provenance only, excluded from prompt and target",
    "special_token_addition": False,
}
SUBSTITUTIONS = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": " - ", "\u2014": " - ", "\u2212": "-", "\u2026": "...",
    "\u00a0": " ", "\u00a1": "!", "\u00bf": "?", "\u0142": "l", "\u0141": "L",
    "\U0001f389": " ",  # one decorative celebration emoji in this audited dataset
}
TRANSLATION = str.maketrans(SUBSTITUTIONS)
RESERVED = re.compile(r"</?(?:think|answer)>|<\|[^\n]*?\|>", re.IGNORECASE)


def normalize(text):
    """No arbitrary ASCII deletion: unknown non-ASCII/control characters fail."""
    value = text.replace("\r\n", "\n").replace("\r", "\n").translate(TRANSLATION)
    value = "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))
    unsupported = sorted(set(c for c in value if ord(c) > 127 or (ord(c) < 32 and c not in "\n\t")))
    if unsupported:
        raise ValueError("unhandled normalization characters: " + repr(unsupported))
    value = re.sub(r"[ \t]+", " ", value.lower())
    return value.strip()


class Encoder:
    def __init__(self):
        from tokenizers import Tokenizer
        paths = {name: (PRUNE_MAP if name == "prune_map.json" else TOKENIZER_ROOT / name) for name in ASSET_SHA}
        for name, path in paths.items():
            sha = __import__("hashlib").sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if sha != ASSET_SHA[name]:
                raise ValueError(f"original Samsone356M tokenizer/config/map changed: {name}")
        self.tokenizer = Tokenizer.from_file(str(paths["tokenizer.json"]))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        mapping = load_json(PRUNE_MAP)
        self.reverse_map = {int(v): int(k) for k, v in mapping.items()}
        if (self.tokenizer.get_vocab_size() != 49152 or len(self.reverse_map) != 34111
                or set(self.reverse_map.values()) != set(range(34111)) or self.reverse_map.get(0) != 0):
            raise ValueError("unexpected native/pruned vocabulary geometry")

    def encode(self, original):
        values = {}
        for name in ("instruction", "reasoning", "response"):
            if RESERVED.search(original[name]):
                raise ValueError(f"reserved delimiter inside original {name}: {original['sample_key']}")
            values[name] = normalize(original[name])
        if not values["reasoning"] or not values["response"]:
            raise ValueError(f"empty target after normalization: {original['sample_key']}")
        prompt = values["instruction"] + " answer: "
        target = "<think>" + values["reasoning"] + "</think><answer>" + values["response"] + "</answer>"
        p, t = [self.tokenizer.encode(s, add_special_tokens=False).ids for s in (prompt, target + "<|endoftext|>")]
        if 0 in p or not t or t[-1] != 0 or t.count(0) != 1:
            raise ValueError("invalid prompt/target EOS boundaries")
        try:
            p, t = [self.reverse_map[x] for x in p], [self.reverse_map[x] for x in t]
        except KeyError as exc:
            raise ValueError(f"missing pruned token {exc}: {original['sample_key']}") from exc
        return {"normalized": values, "prompt": prompt, "target": target,
                "pre_audio_tokens": [], "post_audio_tokens": p + t,
                "response_mask": [0] * len(p) + [1] * len(t),
                "prompt_tokens": len(p), "target_tokens": len(t), "total_tokens": 52 + len(p) + len(t)}


def asset_binding(root):
    """Check small exported metadata artifacts; do not reopen FLAC or Parquet."""
    manifest = load_json(root / "manifest.json")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if (manifest.get("format") != FORMAT or manifest.get("status") != "PASS"
            or digest(payload) != manifest.get("manifest_sha256") or set(manifest["artifacts"]) != set(ARTIFACTS)):
        raise ValueError("invalid prepared-asset completion manifest")
    for name, item in manifest["artifacts"].items():
        p = root / name
        if regular(p).st_size != item["bytes"] or file_sha256(p) != item["sha256"]:
            raise ValueError(f"changed prepared metadata artifact: {name}")
    return manifest


def code_binding():
    import hashlib
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (HERE / "prepare.py", Path(__file__).resolve())}


def make_record(original, encoder, max_sequence_tokens):
    if CJK_RE.search(original["response"]):
        return None, {"reason": "non_english_response_cjk", "original": original}
    encoded = encoder.encode(original)
    if encoded["total_tokens"] > max_sequence_tokens:
        return None, {"reason": "total_tokens_over_limit", "total_tokens": encoded["total_tokens"],
                      "max_sequence_tokens": max_sequence_tokens, "original": original}
    return {"sample_key": original["sample_key"], "dataset": original["dataset"],
            "id": original["id"], "source": original["source"], "audio": original["audio"],
            "original": original, **encoded}, None


def build_view(asset_dir, output_dir, *, max_sequence_tokens=1024, progress_every=50000):
    if not 1 <= max_sequence_tokens <= 8192 or progress_every < 0:
        raise ValueError("max-sequence-tokens must be 1..8192; progress-every must be nonnegative")
    asset_dir, output_dir = Path(asset_dir), Path(output_dir)
    reject_symlink(asset_dir)
    reject_symlink(output_dir)
    asset_dir, output_dir = asset_dir.resolve(strict=True), output_dir.resolve()
    if asset_dir == output_dir or asset_dir in output_dir.parents or output_dir in asset_dir.parents:
        raise ValueError("asset and view directories must not overlap")
    source = asset_binding(asset_dir)
    encoder = Encoder()
    recipe = {**RECIPE, "max_sequence_tokens": max_sequence_tokens,
              "normalization_substitutions": SUBSTITUTIONS}
    binding = {"asset_manifest_sha256": source["manifest_sha256"], "code": code_binding(),
               "tokenizer_assets_sha256_lf": ASSET_SHA, "recipe": recipe}
    state = {"format": VIEW_FORMAT, "binding": binding}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output_dir.with_name(output_dir.name + ".lock")):
        if output_dir.exists():
            if not (output_dir / ".view_state.json").is_file() or load_json(output_dir / ".view_state.json") != state:
                raise ValueError("output belongs to different assets/recipe/code; use a new view directory")
            if (output_dir / "manifest.json").exists():
                manifest = load_json(output_dir / "manifest.json")
                payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
                if digest(payload) != manifest.get("manifest_sha256") or manifest["binding"] != binding:
                    raise ValueError("view manifest changed")
                for name, item in manifest["artifacts"].items():
                    p = output_dir / name
                    if regular(p).st_size != item["bytes"] or file_sha256(p) != item["sha256"]:
                        raise ValueError(f"completed view artifact changed: {name}")
                emit("AURAL_TEXT_READY", reused=True, output=str(output_dir), **manifest["summary"])
                return manifest["summary"]
        else:
            output_dir.mkdir()
            atomic_json(output_dir / ".view_state.json", state)
        counts, excluded, max_lengths, changed = Counter(), Counter(), Counter(), Counter()
        ids, referenced = set(), Counter()
        audio_manifest = {entry["sha256"]: entry for entry in read_jsonl(asset_dir / "audio_manifest.jsonl")}
        names = ("train.jsonl", "excluded.jsonl", "offsets.u64", "staging_audio.jsonl")
        handles = {}
        try:
            for name in names:
                p = output_dir / (name + ".partial")
                reject_symlink(p)
                handles[name] = p.open("wb")
            for number, original in enumerate(read_jsonl(asset_dir / "metadata.jsonl"), 1):
                validate_text(original)
                key = original["sample_key"]
                if (key in ids or key != original["dataset"] + ":" + original["id"]
                        or original["original_metadata_sha256"] != metadata_digest(original)):
                    raise ValueError(f"invalid asset row identity/checksum: {key}")
                ids.add(key)
                sha = original["audio"]["sha256"]
                entry = audio_manifest.get(sha)
                if entry is None or original["audio"] != {k: v for k, v in entry.items() if k != "reference_rows"}:
                    raise ValueError(f"invalid asset audio reference: {key}")
                counts["input_rows"] += 1
                kept, dropped = make_record(original, encoder, max_sequence_tokens)
                if dropped is not None:
                    excluded[dropped["reason"]] += 1
                    handles["excluded.jsonl"].write((canonical(dropped) + "\n").encode("utf-8"))
                else:
                    counts["retained_rows"] += 1
                    counts["dataset:" + original["dataset"]] += 1
                    max_lengths[original["dataset"]] = max(max_lengths[original["dataset"]], kept["total_tokens"])
                    for field in ("instruction", "reasoning", "response"):
                        if kept["normalized"][field] != original[field]:
                            changed[field] += 1
                    referenced[sha] += 1
                    handles["offsets.u64"].write(struct.pack("<Q", handles["train.jsonl"].tell()))
                    handles["train.jsonl"].write((canonical(kept) + "\n").encode("utf-8"))
                if progress_every and number % progress_every == 0:
                    emit("TEXT_PROGRESS", input_rows=number, retained_rows=counts["retained_rows"])
            handles["offsets.u64"].write(struct.pack("<Q", handles["train.jsonl"].tell()))
            for sha in sorted(referenced):
                entry = {**audio_manifest[sha], "reference_rows": referenced[sha]}
                handles["staging_audio.jsonl"].write((canonical(entry) + "\n").encode("utf-8"))
            for stream in handles.values():
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            for stream in handles.values():
                stream.close()
        if counts["input_rows"] != source["summary"]["rows"] or counts["retained_rows"] + sum(excluded.values()) != counts["input_rows"]:
            raise ValueError("source/retained/excluded accounting mismatch")
        if not counts["retained_rows"]:
            raise ValueError("no retained records")
        if asset_binding(asset_dir) != source or code_binding() != binding["code"]:
            raise ValueError("source metadata or view code changed during build")
        for name in names:
            reject_symlink(output_dir / name)
            os.replace(output_dir / (name + ".partial"), output_dir / name)
        summary = {"input_rows": counts["input_rows"], "retained_rows": counts["retained_rows"],
                   "excluded_rows": sum(excluded.values()), "exclusion_reasons": dict(excluded),
                   "dataset_rows": {k: counts["dataset:" + k] for k in DATASETS},
                   "max_total_tokens_by_dataset": dict(max_lengths), "max_sequence_tokens": max_sequence_tokens,
                   "normalization_changed_fields": dict(changed), "unique_staging_audio": len(referenced),
                   "staging_audio_bytes": sum(audio_manifest[h]["bytes"] for h in referenced),
                   "audio_content_read": False, "truncation_performed": False}
        atomic_json(output_dir / "report.json", {"status": "PASS", "format": VIEW_FORMAT,
                    "asset_directory_hint": str(asset_dir), "binding": binding, "summary": summary})
        files = (".view_state.json", *names, "report.json")
        manifest = {"format": VIEW_FORMAT, "status": "PASS", "binding": binding, "summary": summary,
                    "artifacts": {name: {"bytes": regular(output_dir / name).st_size,
                                         "sha256": file_sha256(output_dir / name)} for name in files}}
        manifest["manifest_sha256"] = digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        emit("AURAL_TEXT_READY", reused=False, output=str(output_dir), **summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=BASE / "AURAL_prepared/v1")
    parser.add_argument("--output-dir", type=Path, default=BASE / "AURAL_prepared/samsone356m_cot_text_1024_v1")
    parser.add_argument("--max-sequence-tokens", type=int, default=1024)
    parser.add_argument("--progress-every", type=int, default=50000)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        build_view(args.asset_dir, args.output_dir, max_sequence_tokens=args.max_sequence_tokens,
                   progress_every=args.progress_every)
    except Exception as exc:
        emit("FAILED", error=f"{type(exc).__name__}: {exc}", output=str(args.output_dir))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
