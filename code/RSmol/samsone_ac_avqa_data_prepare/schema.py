"""Explicit mixed-source format; never pretend historical S1 is direct-answer S2."""
from __future__ import annotations

import re

from mizar_s3_data_prepare.io_utils import digest
from mizar_s3_data_prepare.mapping import SOURCES

BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
FORMAT = "samsone_full_ac_filtered_s2_union_v1"
S1_COUNTS = {"reasonaqa_oneaudio": 756968, "AudioCaps": 113844, "Clotho": 4798,
             "CompA-R": 249161, "LP-MusicCaps-MTT": 19632, "MusicCaps": 3221,
             "SpeechCraft": 287727, "TACOS": 42141}
FILES = ("train.jsonl", "audio_path_map.jsonl", "resolved_paths.tsv", "provenance.jsonl",
         "duplicates.jsonl", "audio_audit.jsonl", "issues.jsonl", "token_length_report.json",
         "dataset_report.json")
POLICY = {
    "selection": "all historical S1 AudioMCQ views plus every retained filtered S2 row; no ReasonAQA",
    "supervision": "original input/answer and full original metadata preserved; no CoT conversion or truncation",
    "deduplication": "keep all S2 rows; append S1 views unless exact native-normalized training text, ordered choices, view, source ID and resolved recording agree",
    "mapping": "S1 exact successful historical TSV reference; S2 existing sealed original-recording map; no guessing or recovery from raw S1",
    "audio": "single original recording; regular nonempty file stat only; no content reads or decoding",
    "publication": "refuse unresolved paths, conflicting recording/gold, text errors or overlength; keep diagnostics, never silently drop candidates",
    "order": "retained S2 original order followed by novel S1 AudioMCQ views in original S1 order",
    "training_adapter": "new mixed-source format; existing S2-only training validator is not compatible",
}


def normalize(text):
    """Exact current Samsone preprocessing order, independently usable without ML."""
    text = text.lower()
    text = re.sub(r"\s{4,}", " ", text)
    text = re.sub(r"[^\x00-\x7F]", "", text)
    return re.sub(r"#{3,}", "#", re.sub(r"-{3,}", "-", text))


def validate_s1(row):
    if row.get("source") != "audiomcq" or row.get("source_dataset") not in SOURCES:
        raise ValueError("unregistered S1 AudioMCQ source")
    for key in ("input", "answer", "audio_path", "stageE_variant"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError("missing S1 field: " + key)
    if row.get("audio_contribution") not in ("strong", "weak"):
        raise ValueError("invalid S1 audio_contribution")
    if type(row.get("id")) not in (str, int) or not str(row["id"]).strip():
        raise ValueError("invalid S1 source sample ID")
    if row.get("audio_path2") or row.get("filepath2_original"):
        raise ValueError("S1 AudioMCQ must reference a single original recording")
    choices = row.get("choices")
    if (not isinstance(choices, list) or len(choices) != 4
            or not all(isinstance(x, str) and x.strip() for x in choices)):
        raise ValueError("S1 requires four ordered nonempty choices")
    if not isinstance(row.get("gold_letter"), str) or row["gold_letter"] not in "abcd" or len(row["gold_letter"]) != 1:
        raise ValueError("invalid S1 gold_letter")
    gold = "abcd".index(row["gold_letter"])
    if "gold_option_index" in row and (type(row["gold_option_index"]) is not int or row["gold_option_index"] != gold):
        raise ValueError("S1 gold fields contradict one another")


def fields(row, stage):
    return {"source": row["source"], "source_dataset": row["source_dataset"],
            "source_sample_key": str(row["id"] if stage == "s1" else row["source_sample_key"]),
            "input": row["input"], "answer": row["answer"],
            "view": row["stageE_variant"] if stage == "s1" else
                    ("audiomcq_mcq" if row["source"] == "audiomcq" else "avqa_direct")}


def signatures(row):
    raw = row["original_metadata"]
    identity = [row["source_dataset"], row["source_sample_key"]]
    choices = [normalize(x) for x in raw["choices"]]
    # Include the entire ordered prompt. No fuzzy/filename/question-only joins.
    question = normalize(raw.get("question") or row["input"])
    semantic = identity + [question, choices]
    gold = raw["gold_letter"]
    training = identity + [row["resolved_path"], row["view"], choices,
                           normalize(row["input"]), normalize(row["answer"])]
    return digest(training), digest(semantic), gold


def origin(stage, index, raw):
    return {"stage": stage, "source_row_index": index, "source_record_sha256": digest(raw)}


def validate_envelope(row):
    from samsone_s2_data_prepare.schema import validate_s2
    if row.get("schema_version") != FORMAT or row.get("audio_mode") != "single_verified_original_recording":
        raise ValueError("wrong mixed dataset row format")
    raw, source = row["original_metadata"], row["origin"]
    stage, index = source["stage"], source["source_row_index"]
    if stage not in ("s1", "s2") or type(index) is not int or index < 0 or source != origin(stage, index, raw):
        raise ValueError("invalid original row provenance")
    (validate_s1 if stage == "s1" else validate_s2)(raw)
    if any(row.get(key) != value for key, value in fields(raw, stage).items()):
        raise ValueError("merged supervision differs from original metadata")
    expected_key = f"s1:audiomcq:{index}" if stage == "s1" else "s2:" + raw["sample_key"]
    if row.get("sample_key") != expected_key or row.get("id") != expected_key:
        raise ValueError("merged sample identity differs")
    if row.get("dedup_key") != signatures(row)[0]:
        raise ValueError("dedup signature differs")
