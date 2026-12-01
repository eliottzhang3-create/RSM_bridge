"""Single-GPU BF16 Transformers inference; no server or training state."""
from __future__ import annotations

import time
from . import common as c


class QwenGenerator:
    def __init__(self, model_dir, max_input_tokens=4096, max_new_tokens=1024, seed=1234):
        c.offline()
        import torch
        from transformers import AutoTokenizer, GenerationConfig, Qwen3_5ForConditionalGeneration
        if torch.cuda.device_count() != 1:
            raise RuntimeError('pilot requires exactly one visible CUDA GPU; use the single-GPU vc wrapper')
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('selected GPU/runtime does not support BF16; no precision fallback')
        torch.cuda.set_device(0)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True,
            trust_remote_code=False, attn_implementation='sdpa')
        self.model.to('cuda:0').eval().requires_grad_(False)
        if any(p.dtype != torch.bfloat16 for p in self.model.parameters()):
            raise RuntimeError('model parameters are not all BF16')
        self.config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                       use_cache=True, eos_token_id=self.tokenizer.eos_token_id,
                                       pad_token_id=self.tokenizer.pad_token_id)
        self.audit = dict(device=torch.cuda.get_device_name(0), dtype='bfloat16', batch_size=1,
                          backend='transformers_sdpa', cache=True, quantization=False, thinking=False,
                          do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                          torch_cuda_build=torch.version.cuda, parameter_count=sum(p.numel() for p in self.model.parameters()))

    def generate(self, messages):
        torch = self.torch
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False)
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors='pt')
        n = encoded['input_ids'].shape[-1]
        if n > self.max_input_tokens:
            raise ValueError(f'Qwen input {n} exceeds {self.max_input_tokens}; source text is never truncated')
        encoded = {k: v.to('cuda:0') for k, v in encoded.items()}
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(**encoded, generation_config=self.config)
        torch.cuda.synchronize()
        ids = output[0, n:].tolist()
        eos = self.config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        return dict(text=self.tokenizer.decode(ids, skip_special_tokens=True), generated_token_ids=ids,
                    input_tokens=n, output_tokens=len(ids), stopped_at_eos=bool(ids and ids[-1] in eos_ids),
                    seconds=time.monotonic() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(0))
