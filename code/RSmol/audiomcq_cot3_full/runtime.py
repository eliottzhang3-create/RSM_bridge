"""Real BF16 batched inference, left padding, per-row EOS, OOM microbatch splits."""
from __future__ import annotations

import gc
import time
import uuid
from audiomcq_cot3.runtime import QwenGenerator


def generated_suffix(ids, eos_ids):
    for index, token in enumerate(ids):
        if token in eos_ids:
            return ids[:index + 1], True
    return ids, False


class BatchQwen(QwenGenerator):
    def __init__(self, model_dir, max_input_tokens=4096, max_new_tokens=1024, seed=1234):
        super().__init__(model_dir, max_input_tokens, max_new_tokens, seed)
        self.tokenizer.padding_side = 'left'
        self.audit.update(padding_side='left', eos_policy='first EOS per row; ignore subsequent batch PAD')

    def generate_batch(self, messages):
        torch = self.torch
        rendered = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False) for m in messages]
        encoded = self.tokenizer(rendered, add_special_tokens=False, padding=True, truncation=False, return_tensors='pt')
        width = encoded['input_ids'].shape[-1]
        if width > self.max_input_tokens:
            raise ValueError(f'complete Qwen input {width} exceeds {self.max_input_tokens}; source text is never truncated')
        lengths = encoded['attention_mask'].sum(dim=1).tolist()
        encoded = {key: value.to('cuda:0') for key, value in encoded.items()}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        start = time.monotonic()
        with torch.inference_mode():
            generated = self.model.generate(**encoded, generation_config=self.config)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        sequences = generated[:, width:].tolist()
        eos = self.config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        call_id = uuid.uuid4().hex
        for ids, length in zip(sequences, lengths):
            retained, stopped = generated_suffix(ids, eos_ids)
            results.append(dict(text=self.tokenizer.decode(retained, skip_special_tokens=True),
                                generated_token_ids=retained, input_tokens=length, output_tokens=len(retained),
                                stopped_at_eos=stopped, batch_size=len(messages), seconds=seconds,
                                call_id=call_id,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(0)))
        return results

    def is_oom(self, error):
        return isinstance(error, self.torch.cuda.OutOfMemoryError)

    def clear_oom(self):
        gc.collect()
        self.torch.cuda.empty_cache()


def generate_safe(generator, messages):
    try:
        results = generator.generate_batch(messages)
    except RuntimeError as exc:
        if not generator.is_oom(exc) or len(messages) == 1:
            raise
    else:
        if len(results) != len(messages):
            raise ValueError('generation batch/result count differs')
        return results
    # Leave the exception handler before retrying, releasing its tensor traceback.
    generator.clear_oom()
    middle = len(messages) // 2
    output = generate_safe(generator, messages[:middle]) + generate_safe(generator, messages[middle:])
    for result in output:
        result['oom_split_levels'] = result.get('oom_split_levels', 0) + 1
    return output
