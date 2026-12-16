"""Selection, option permutations, and supervision; standard library only."""
from __future__ import annotations

import hashlib
import re

from .io_utils import digest

BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
FORMAT = "samsone134m_spri_stage1_mcq_single_recording_v2"
S1_COUNTS = {"reasonaqa_oneaudio": 756968, "AudioCaps": 113844, "Clotho": 4798,
             "CompA-R": 249161, "LP-MusicCaps-MTT": 19632, "MusicCaps": 3221,
             "SpeechCraft": 287727, "TACOS": 42141}
SOURCES = set(S1_COUNTS) - {"reasonaqa_oneaudio"}
FILES = ("train.jsonl", "audio_path_map.jsonl", "resolved_paths.tsv", "provenance.jsonl",
         "excluded.jsonl", "issues.jsonl", "audio_audit.jsonl", "dataset_report.json",
         "choice_distribution.json", "token_length_report.json")
POLICY = {
    "candidate": "entire historical s1_stage1_hybrid_filtered.json, exact source-count admission",
    "reasonaqa": "single-original-recording MCQ plus explicit yes/no tasks; exclude open QA/captions and multi-recording tasks",
    "reasonaqa_shuffle": "uniform deterministic SHA256 Fisher-Yates per original question; except yes/no and positional/letter-dependent choices/questions which retain original order by user instruction; identity permutation is a valid random outcome",
    "yes_no": "preserve explicit yes/no option order and original input/answer; preserve unlabelled ClothoAQA yes/no supervision",
    "audiomcq": "retain every direct/CoT original row, strong and weak, without deduplication; supervise direct gold-letter plus original correct choice only; CoT preserved as provenance, never a target; original input/choice order unchanged",
    "supervision": "preserve correct option content; change only ReasonAQA choice order and the corresponding answer label",
    "audio": "exact historical field/raw_path mapping; regular nonempty file stat only; no audio content reads, hashing, decoding, features, copies or GPU",
    "duplicates": "retain every eligible original row; no deduplication, resampling or source reweighting",
    "annotations": "validate gold against choices within each original row; retain cross-record annotation disagreement with original targets and report a warning, never classify it as a mapping failure",
    "blocking": "ambiguous metadata/gold/options, missing/conflicting mapping, bad stat, tokenization or overlength block publication",
    "native_text": "native Samsone normalization, exact answer cue, complete answer plus one EOS0, pruned34111, 52 audio/SEP positions, no truncation",
}

OPEN_SUBTYPES = {"AudioCaps-Detail.json", "Clotho-Detail.json", "AudioCaps.json", "Clotho.json"}
MCQ_SUBTYPES = {"AudioCaps-MCQ.json", "Clotho-MCQ.json", "CLE.json"}
LABEL = re.compile(r"(?<!\S)([A-Za-z])\)")
ANSWER_LABEL = re.compile(r"^\s*([A-Za-z])\)\s*(.*?)\s*$", re.S)
YES_NO_CUE = re.compile(r"\banswer\s+only\s+using\s+yes\s+or\s+no[.!]?\s*$", re.I)
SECOND_AUDIO = re.compile(
    r"\b(?:second\s+(?:audio|recording|clip)|audio\s*(?:2|two|b)\b|"
    r"two\s+(?:audios|audio\s+(?:clips|recordings)|recordings)|"
    r"both\s+(?:audios|audio\s+(?:clips|recordings)|recordings))\b", re.I)
POSITION_REFERENCE = re.compile(
    r"\b(?:all|none|both|neither)\s+(?:of\s+)?(?:the\s+)?(?:above|below)\b|"
    r"\b(?:option|choice|answer)\s*\(?[a-z]\)?(?=[\s,.;:!?]|$)|"
    r"\b(?:first|second|third|fourth|last)\s+(?:option|choice|answer)\b", re.I)


class Excluded(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def normalize(text):
    text = text.lower()
    text = re.sub(r"\s{4,}", " ", text)
    text = re.sub(r"[^\x00-\x7F]", "", text)
    return re.sub(r"#{3,}", "#", re.sub(r"-{3,}", "-", text))


def comparable(text):
    return re.sub(r"\s+", " ", normalize(text)).strip()


def source_label(raw):
    if raw.get("source") == "reasonaqa_oneaudio":
        return "reasonaqa_oneaudio"
    if raw.get("source") == "audiomcq" and raw.get("source_dataset") in SOURCES:
        return raw["source_dataset"]
    raise ValueError("unregistered historical S1 source/dataset")


def require_text(raw, key):
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing/non-string/empty metadata field: " + key)
    return value


def multi_audio_reason(raw):
    # filepath1/2 are legacy processed chunks, not original recording references.
    for key in ("filepath2_original", "audio_path2", "audio_path_2", "audio2_path", "second_audio_path"):
        if raw.get(key):
            return "multiple_original_audio_references"
    for key in ("audio_paths", "original_audio_paths"):
        if isinstance(raw.get(key), list) and len(raw[key]) > 1:
            return "multiple_original_audio_references"
    if raw.get("caption2"):
        return "second_original_audio_caption"
    if SECOND_AUDIO.search(str(raw.get("input", ""))):
        return "question_requires_two_audio_recordings"
    return None


def parse_choices(text):
    """Find the unique complete a)..b).. suffix, keeping choice contents intact."""
    markers = list(LABEL.finditer(text))
    candidates = []
    for start, marker in enumerate(markers):
        suffix = markers[start:]
        labels = [m.group(1).lower() for m in suffix]
        if 2 <= len(labels) <= 26 and labels == list("abcdefghijklmnopqrstuvwxyz"[:len(labels)]):
            candidates.append(suffix)
    if len(candidates) != 1:
        raise ValueError("cannot uniquely parse a complete contiguous choice-label suffix")
    suffix = candidates[0]
    question = text[:suffix[0].start()].rstrip()
    choices = [text[m.end():suffix[i+1].start() if i+1 < len(suffix) else len(text)].strip()
               for i, m in enumerate(suffix)]
    normalized = [comparable(x) for x in choices]
    if not question or any(not x for x in normalized):
        raise ValueError("empty question/choice after native normalization")
    return question, choices, [m.group(1) for m in suffix]


def gold_index(raw, choices):
    answer = require_text(raw, "answer")
    match = ANSWER_LABEL.fullmatch(answer)
    if not match:
        raise ValueError("MCQ answer must be a direct labelled choice, without CoT")
    index = ord(match.group(1).lower()) - ord("a")
    if not 0 <= index < len(choices) or comparable(match.group(2)) != comparable(choices[index]):
        raise ValueError("answer label/body does not identify the same original choice")
    if "gold_letter" in raw and raw["gold_letter"] != match.group(1).lower():
        raise ValueError("original gold_letter contradicts answer label")
    if "gold_option_index" in raw and (type(raw["gold_option_index"]) is not int or raw["gold_option_index"] != index):
        raise ValueError("original gold_option_index contradicts answer label")
    if "gold_choice" in raw and comparable(raw["gold_choice"]) != comparable(choices[index]):
        raise ValueError("original gold_choice contradicts answer body")
    return index, match


def audiomcq_gold(raw, choices, variant):
    """Use structured gold for CoT views, never treat reasoning as supervision."""
    letter = raw.get("gold_letter")
    if not isinstance(letter, str) or len(letter) != 1 or letter not in "abcd":
        raise ValueError("AudioMCQ needs an explicit original gold_letter")
    index = ord(letter) - ord("a")
    if "gold_option_index" in raw and (type(raw["gold_option_index"]) is not int or raw["gold_option_index"] != index):
        raise ValueError("AudioMCQ structured gold index contradicts gold_letter")
    if "gold_choice" in raw and comparable(raw["gold_choice"]) != comparable(choices[index]):
        raise ValueError("AudioMCQ structured gold choice contradicts gold_letter")
    original = require_text(raw, "answer")
    if variant == "audiomcq_mcq":
        gold_index(raw, choices)
        return index, original
    prefix = re.match(r"^\s*([A-Za-z])\)", original)
    if prefix and prefix.group(1).lower() != letter:
        raise ValueError("AudioMCQ CoT leading label contradicts structured gold")
    return index, f"{letter}) {choices[index]}"


def permutation(key, size, seed):
    """Unbiased Fisher-Yates with a version-independent SHA256 random stream."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    values = list(range(size))
    counter = 0
    for i in range(size - 1, 0, -1):
        modulus = i + 1
        limit = (1 << 256) - ((1 << 256) % modulus)
        while True:
            value = int.from_bytes(hashlib.sha256(f"{seed}:{key}:{counter}".encode()).digest(), "big")
            counter += 1
            if value < limit:
                break
        j = value % modulus
        values[i], values[j] = values[j], values[i]
    return values  # new index -> original index


def transform(raw, seed):
    source = source_label(raw)
    reasonaqa = raw["source"] == "reasonaqa_oneaudio"
    variant = None
    if not reasonaqa:
        variant = require_text(raw, "stageE_variant")
        if variant not in {"audiomcq_mcq", "audiomcq_cot"}:
            raise ValueError("unregistered AudioMCQ view: " + variant)
    multi = multi_audio_reason(raw)
    if multi:
        raise Excluded(multi)
    prompt, answer = require_text(raw, "input"), require_text(raw, "answer")
    subtype = raw.get("subtype", "")
    if reasonaqa and subtype in OPEN_SUBTYPES:
        raise Excluded("reasonaqa_open_qa_or_caption")
    implicit = reasonaqa and subtype == "ClothoAQA.json" and not LABEL.search(prompt)
    if implicit:
        if not YES_NO_CUE.search(prompt) or comparable(answer) not in {"yes", "no"}:
            raise ValueError("ClothoAQA must explicitly require yes/no and have a plain yes/no target")
        question, choices, labels = prompt, ["yes", "no"], None
        old_gold = choices.index(comparable(answer))
        answer_mode = "unlabelled_yes_no"
    else:
        if reasonaqa and subtype not in MCQ_SUBTYPES and not LABEL.search(prompt):
            raise ValueError("unregistered ReasonAQA task; cannot silently classify as open QA")
        question, choices, labels = parse_choices(prompt)
        if not reasonaqa:
            original_choices = raw.get("choices")
            if (not isinstance(original_choices, list) or len(original_choices) != 4
                    or not all(isinstance(x, str) for x in original_choices)
                    or [x.strip() for x in original_choices] != choices):
                raise ValueError("AudioMCQ structured choices differ from original input choice suffix")
            choices = list(original_choices)
            if raw.get("audio_contribution") not in {"strong", "weak"}:
                raise ValueError("invalid AudioMCQ audio_contribution")
            if type(raw.get("id")) not in {str, int} or not str(raw["id"]).strip():
                raise ValueError("AudioMCQ needs an original sample ID")
        elif "choices" in raw and raw["choices"] != choices:
            raise ValueError("ReasonAQA structured choices differ from original input")
        if reasonaqa:
            old_gold, answer_match = gold_index(raw, choices)
        else:
            old_gold, answer = audiomcq_gold(raw, choices, variant)
        answer_mode = "labelled_choice"
    yes_no = len(choices) == 2 and {comparable(x).rstrip(".!") for x in choices} == {"yes", "no"}
    field = "filepath1_original" if reasonaqa else "audio_path"
    raw_path = require_text(raw, field).strip()  # same lookup key as the legacy trainer/audit
    key = digest([raw["source"], source, subtype, raw.get("id"), raw_path, question, choices])
    positional = bool(POSITION_REFERENCE.search(question) or any(POSITION_REFERENCE.search(x) for x in choices))
    shuffle = reasonaqa and not yes_no and not positional
    order_policy = "audiomcq_original_order" if not reasonaqa else "yes_no_original_order" if yes_no else "positional_reference_original_order" if positional else "random_permutation"
    if shuffle:
        new_to_old = permutation(key, len(choices), seed)
    else:
        new_to_old = list(range(len(choices)))
    old_to_new = [new_to_old.index(i) for i in range(len(choices))]
    new_choices = [choices[i] for i in new_to_old]
    new_gold = old_to_new[old_gold]
    if shuffle:
        prompt = question + " " + " ".join(f"{labels[i]}) {x}" for i, x in enumerate(new_choices))
        # Only replace the supervised label; preserve correct answer body/case.
        letter = chr(ord("A" if answer_match.group(1).isupper() else "a") + new_gold)
        answer = answer[:answer_match.start(1)] + letter + answer[answer_match.end(1):]
        if gold_index({"answer": answer}, new_choices)[0] != new_gold:
            raise ValueError("permutation changed correct answer content")
    result = {
        "source": raw["source"], "source_dataset": source,
        "view": "reasonaqa_yes_no" if reasonaqa and yes_no else "reasonaqa_mcq" if reasonaqa else "audiomcq_mcq",
        "input": prompt, "answer": answer, "question": question, "choices": new_choices,
        "gold_option_index": new_gold, "gold_letter": None if implicit else chr(ord("a") + new_gold),
        "gold_choice": new_choices[new_gold], "answer_mode": answer_mode,
        "original_view": raw.get("stageE_variant"),
        "cot_target_replaced_with_direct_answer": variant == "audiomcq_cot",
        "duplicate_normalized_choices": len({comparable(x) for x in choices}) != len(choices),
        "audio_reference": {"field": field, "raw_path": raw_path}, "question_key": key,
        "shuffle": {"applied": shuffle, "policy": order_policy, "order_changed": new_to_old != list(range(len(choices))),
                    "seed": seed, "new_to_old": new_to_old, "old_to_new": old_to_new,
                    "original_choices": choices, "original_gold_option_index": old_gold,
                    "original_gold_letter": None if implicit else chr(ord("a") + old_gold)},
    }
    if comparable(result["gold_choice"]) != comparable(choices[old_gold]):
        raise ValueError("correct choice content changed")
    return result


def origin(raw, index):
    return {"source_row_index": index, "source_record_sha256": digest(raw)}


def validate_envelope(row, seed):
    if row.get("schema_version") != FORMAT or row.get("audio_mode") != "single_original_recording_stat_only":
        raise ValueError("wrong SPRI Stage 1 row format")
    raw, source = row["original_metadata"], row["origin"]
    index = source["source_row_index"]
    if type(index) is not int or index < 0 or source != origin(raw, index):
        raise ValueError("invalid original metadata provenance")
    expected = transform(raw, seed)
    if any(row.get(k) != value for k, value in expected.items()):
        raise ValueError("retained selection/permutation/supervision differs from original metadata")
    if row.get("sample_key") != f"s1:{raw['source']}:{index}":
        raise ValueError("sample identity differs from original row")
