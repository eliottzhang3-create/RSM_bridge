"""Shared admission for the published AudioMCQ-full + filtered-AVQA manifest.

Only metadata and file stats are read here. Native training tokenization remains
in each trainer and must exactly reproduce the published text audit.
"""
from __future__ import annotations

from itertools import zip_longest
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, iter_rows
from samsone_ac_avqa_data_prepare.schema import FORMAT
from samsone_ac_avqa_data_prepare.verify import mapping_entry, verify_dataset


def training_rows(root):
    """Stream a previously verified publication, using its explicit path only."""
    root = Path(root)
    for row, mapped in zip_longest(iter_rows(root / "train.jsonl"), iter_rows(root / "audio_path_map.jsonl")):
        if row is None or mapped is None or mapped != mapping_entry(row):
            raise ValueError("merged training row/map coverage or identity differs")
        if row.get("schema_version") != FORMAT or not Path(row["resolved_path"]).is_absolute():
            raise ValueError("expected published merged row with absolute resolved_path")
        yield row


def verify_text_audit(row, encoded):
    start = encoded["response"].index(1)
    prompt, answer = encoded["post"][:start], encoded["post"][start:]
    actual = {"prompt_tokens": len(prompt), "answer_tokens_including_eos": len(answer),
              "audio_sep_prefix_tokens": 52, "sequence_tokens": 52 + len(prompt) + len(answer),
              "prompt_token_ids_sha256": digest(prompt), "answer_token_ids_sha256": digest(answer)}
    if encoded["pre"] or row["text_audit"] != actual:
        raise ValueError("native training tokens differ from sealed text_audit: " + row["sample_key"])
