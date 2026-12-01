"""Exact native normalization and sixty-token prefixes, without Torch imports."""
from __future__ import annotations

import re
from pathlib import Path
from . import common as c


def normalize(text):
    text = re.sub(r'\s{4,}', ' ', text.lower())
    text = re.sub(r'[^\x00-\x7F]', '', text)
    return re.sub(r'#{3,}', '#', re.sub(r'-{3,}', '-', text))


class SamsoneText:
    def __init__(self, directory):
        from tokenizers import Tokenizer
        directory = Path(directory)
        paths = [directory / 'tokenizer.json', c.ROOT / 'samsone_stage1/prune_map.json',
                 c.ROOT / 'samsone_stage1/upstream_manifest.json']
        config = directory / 'tokenizer_config.json'
        if config.is_file():
            paths.append(config)
            if c.read_json(config).get('chat_template'):
                raise ValueError('Samsone requires the base SmolLM2 tokenizer, not a chat tokenizer')
        self.identity = {p.name: c.file_sha(p) for p in paths}
        self.tokenizer = Tokenizer.from_file(str(paths[0]))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        expected = c.read_json(paths[2])
        definition = c.read_json(paths[0])
        vocab = self.tokenizer.get_vocab()
        specials = sorted(v['id'] for v in definition.get('added_tokens', []) if v.get('special'))
        if (len(vocab) != expected['tokenizer_vocab_size'] or c.digest(vocab) != expected['tokenizer_vocab_sha256']
                or specials != expected['tokenizer_special_ids']):
            raise ValueError('tokenizer differs from the complete official Samsone base vocabulary')
        mapping = c.read_json(paths[1])
        self.reverse = {int(v): int(k) for k, v in mapping.items()}
        if len(mapping) != 34111 or set(self.reverse.values()) != set(range(34111)) or self.reverse.get(0) != 0:
            raise ValueError('invalid Samsone 34111 vocabulary mapping')
        if self.tokenizer.encode('', add_special_tokens=False).ids or self.tokenizer.encode('<|endoftext|>').ids != [0]:
            raise ValueError('invalid native empty/EOS contract')

    def truncate(self, text):
        native = normalize(text)
        if not native.strip():
            raise ValueError('empty step after Samsone normalization')
        original_ids = self.tokenizer.encode(native, add_special_tokens=False).ids
        # Validate the ENTIRE step before truncation, not just the retained prefix.
        mapped = [self.reverse[t] for t in original_ids]
        if not mapped or 0 in original_ids:
            raise ValueError('step contains an embedded EOS or no tokens')
        retained = original_ids[:60]
        decoded = self.tokenizer.decode(retained, skip_special_tokens=False)
        return dict(text=decoded, token_ids=mapped[:60], base_token_ids=retained,
                    tokens=len(retained), tokens_before_truncation=len(original_ids),
                    truncated=len(original_ids) > 60, dropped_tokens=max(0, len(original_ids) - 60),
                    original_generated_text=text, normalized_full_text=native,
                    decoded_text_roundtrip_exact=self.tokenizer.encode(decoded, add_special_tokens=False).ids == retained)
