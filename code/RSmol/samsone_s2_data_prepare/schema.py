"""S2 stays authoritative; old chunk paths/hashes are provenance, not Samsone inputs."""
from __future__ import annotations

from pathlib import PurePosixPath
import re

from mizar_s3_data_prepare.io_utils import digest
from mizar_s3_data_prepare.mapping import SOURCES, norm, slash

FORMAT = "samsone_s2_original_recording_paths_filtered_v2"
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
EXPECTED_COUNTS = {"AudioCaps": 49687, "Clotho": 1992, "CompA-R": 48045,
                   "LP-MusicCaps-MTT": 7871, "MusicCaps": 637, "SpeechCraft": 123529,
                   "TACOS": 24316, "AVQA": 33875}
AUDIO_MODE = "single_verified_original_recording"
POLICY = {
    "metadata": "original S2 objects and order unchanged; S2 alone supplies supervision",
    "selection": "all reliably paired, present regular nonempty files; no sampling or augmentation",
    "audio_mode": AUDIO_MODE,
    "avqa": "verified original recording, not historical S2 chunk-pair replay",
    "audio_check": "file stat only; no audio content reads, header inspection, decoding or waveform processing",
    "decode": "NOT_CHECKED",
    "training_audio_intent": "Samsone 16k/mono/first30/right-pad480000; not executed by this preparation tool",
    "targets": "complete original S2 answer; no letter-only conversion or token truncation",
    "old_audio_hashes": "historical 32k/exact20 provenance only; no current audio content hashes calculated",
    "split": "no new train/probe split; no claim of unseen evaluation data",
}
FILES = ("train.json", "audio_path_map.json", "resolved_paths.tsv", "selection.jsonl",
         "excluded.jsonl", "audio_audit.jsonl", "dataset_report.json")


def validate_s2(row):
    for key in ("sample_key", "id", "source", "source_dataset", "source_sample_key",
                "filepath1", "input", "answer", "question", "gold_choice"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"missing/non-string S2 field {key}")
    if row.get("schema_version") != "s2ac_a2_direct_identity_preserved_train_v1":
        raise ValueError("not the released S2 direct-answer schema")
    if row.get("prompt_contract") != "alignkd_direct_mcq_v1" or row.get("target_format") != "lowercase_letter_rparen_gold_option_text":
        raise ValueError("wrong S2 prompt/target contract")
    choices, gold = row.get("choices"), row.get("gold_option_index")
    if (not isinstance(choices, list) or len(choices) != 4
            or not all(isinstance(x, str) and x.strip() for x in choices)
            or type(gold) is not int or not 0 <= gold < 4):
        raise ValueError("requires four nonempty choices and integer zero-based gold")
    if (row.get("gold_letter") != "abcd"[gold] or norm(row["gold_choice"]) != norm(choices[gold])
            or row.get("option_valid_mask_abcd") != [True] * 4
            or not all(type(x) is bool for x in row["option_valid_mask_abcd"])):
        raise ValueError("S2 gold/mask fields disagree")
    prompt = row["question"] + " " + " ".join(f"{c}) {x}" for c, x in zip("abcd", choices))
    if norm(row["input"]) != norm(prompt) or norm(row["answer"]) != norm(f"{'abcd'[gold]}) {choices[gold]}"):
        raise ValueError("S2 input/answer disagree with ordered choices/gold")
    if "<|endoftext|>" in row["input"] + row["answer"]:
        raise ValueError("unexpected EOS embedded in S2 supervision")
    for key in ("audio_identity", "formal_exact20_audio_hash"):
        if not isinstance(row.get(key), str) or not re.fullmatch(r"sha256-f32le-32000:[0-9a-f]{64}", row[key]):
            raise ValueError(f"invalid historical S2 {key}")
    if row["audio_identity"] != row["formal_exact20_audio_hash"]:
        raise ValueError("historical S2 recording hash fields contradict one another")
    if row["source"] == "audiomcq" and row["source_dataset"] in SOURCES:
        if row.get("filepath2") != "":
            raise ValueError("AudioMCQ S2 must contain one recording")
    elif row["source"] == "avqa" and row["source_dataset"] == "AVQA":
        sample = row["source_sample_key"]
        if not re.fullmatch(r"avqa_train_\d+", sample):
            raise ValueError("invalid AVQA original sample id")
        for number in (1, 2):
            path = row.get(f"filepath{number}")
            if not isinstance(path, str) or PurePosixPath(slash(path)).name != f"{sample}__chunk{number}.wav":
                raise ValueError("S2 AVQA chunks disagree with original sample id/order")
    else:
        raise ValueError("unregistered S2 source")


def pairing_digest(row):
    """Only case/whitespace are normalized, never option order or gold position."""
    exact = ("sample_key", "id", "source", "source_dataset", "source_sample_key",
             "gold_letter", "gold_option_index")
    value = {key: row[key] for key in exact}
    value.update({key: norm(row[key]) for key in ("input", "answer", "question", "gold_choice")})
    value["choices"] = [norm(x) for x in row["choices"]]
    return digest(value)


def text_audit(row):
    # Same text normalization as the native public inference entry point. This
    # records effects, and never rewrites targets or makes a training tokenizer.
    def clean(text):
        text = re.sub(r"[^\x00-\x7F]", "", text.lower())
        text = re.sub(r"\s{4,}", " ", text)
        return re.sub(r"#{3,}", "#", re.sub(r"-{3,}", "-", text))
    options = [clean(x) for x in row["choices"]]
    return {"non_ascii": any(ord(c) > 127 for c in row["input"] + row["answer"]),
            "native_normalization_empty_text": not clean(row["input"]).strip() or not clean(row["answer"]).strip(),
            "native_normalization_option_collision": len(set(options)) < len(options)}
