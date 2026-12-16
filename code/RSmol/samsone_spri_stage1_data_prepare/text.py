"""Exact native text lengths using existing tokenizers only; no Torch/model/audio."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from .io_utils import digest, identity
from .schema import normalize

ROOT = Path(__file__).resolve().parents[1]


class NativeTextAudit:
    def __init__(self, text_dir):
        from tokenizers import Tokenizer
        directory = Path(text_dir)
        self.input_paths = [directory / "tokenizer.json", ROOT / "samsone_stage1/prune_map.json",
                            ROOT / "samsone_stage1/upstream_manifest.json"]
        config_path = directory / "tokenizer_config.json"
        if config_path.is_file():
            self.input_paths.append(config_path)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("chat_template"):
                raise ValueError("native base tokenizer required; no chat template")
        self.inputs = {str(p.resolve()): identity(p) for p in self.input_paths}
        definition = json.loads(self.input_paths[0].read_text(encoding="utf-8"))
        expected = json.loads(self.input_paths[2].read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(self.input_paths[0]))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        vocabulary = self.tokenizer.get_vocab()
        vocabulary_sha = hashlib.sha256(json.dumps(vocabulary, ensure_ascii=True, sort_keys=True,
                                                   separators=(",", ":")).encode()).hexdigest()
        specials = sorted(x["id"] for x in definition.get("added_tokens", []) if x.get("special"))
        if (len(vocabulary) != expected["tokenizer_vocab_size"] or vocabulary_sha != expected["tokenizer_vocab_sha256"]
                or specials != expected["tokenizer_special_ids"]):
            raise ValueError("tokenizer vocabulary/IDs/special IDs differ from upstream Samsone")
        mapping = json.loads(self.input_paths[1].read_text(encoding="utf-8"))
        self.reverse = {int(value): int(key) for key, value in mapping.items()}
        if (len(mapping) != 34111 or len(self.reverse) != 34111 or set(self.reverse.values()) != set(range(34111))
                or self.reverse.get(0) != 0 or self.tokenizer.encode("").ids
                or self.tokenizer.encode("<|endoftext|>").ids != [0]):
            raise ValueError("invalid native empty-prefix/EOS/pruned vocabulary contract")

    @lru_cache(maxsize=8192)
    def check(self, prompt, answer):
        prompt, answer = normalize(prompt), normalize(answer)
        if not prompt.strip() or not answer.strip():
            raise ValueError("native normalization produces empty text")
        first = self.tokenizer.encode(prompt + " answer: ").ids
        second = self.tokenizer.encode(answer + "<|endoftext|>").ids
        first, second = [self.reverse[t] for t in first], [self.reverse[t] for t in second]
        if not first or not second or second[-1] != 0 or first.count(0) + second.count(0) != 1:
            raise ValueError("embedded EOS or invalid native answer sequence")
        return {"prompt_tokens": len(first), "answer_tokens_including_eos": len(second),
                "audio_sep_prefix_tokens": 52, "sequence_tokens": 52 + len(first) + len(second),
                "prompt_token_ids_sha256": digest(first), "answer_token_ids_sha256": digest(second)}

    def recheck(self):
        for path, expected in self.inputs.items():
            current = identity(path)
            if any(current[k] != expected[k] for k in ("bytes", "sha256")):
                raise ValueError("tokenizer asset changed during preparation: " + path)
