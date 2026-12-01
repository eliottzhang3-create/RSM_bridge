"""Functional checks in the selected existing environment; no installation."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import platform
import sys
import traceback

from . import common as c
from .samsone_text import SamsoneText


def model_inventory(directory):
    directory = Path(directory)
    config = c.read_json(directory / 'config.json')
    text = config.get('text_config', {})
    if (config.get('model_type') != 'qwen3_5' or
            config.get('architectures') != ['Qwen3_5ForConditionalGeneration'] or
            text.get('hidden_size') != 2560 or text.get('num_hidden_layers') != 32):
        raise ValueError('expected the local Qwen3.5-4B conditional-generation checkpoint')
    index = c.read_json(directory / 'model.safetensors.index.json')
    weights = index.get('weight_map')
    if not isinstance(weights, dict) or not weights:
        raise ValueError('missing safetensors weight inventory')
    shards = {}
    for name in sorted(set(weights.values())):
        if not isinstance(name, str) or Path(name).name != name or '\\' in name or not name.endswith('.safetensors'):
            raise ValueError('unsafe or invalid weight shard name')
        path = directory / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError('missing/empty model shard: ' + str(path))
        shards[name] = c.stamp(path)
    assets = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json',
              'chat_template.jinja']
    if (directory / 'generation_config.json').is_file():
        assets.append('generation_config.json')
    return dict(assets={n: c.file_sha(directory / n) for n in assets}, weight_shard_stat=shards,
                weight_identity_policy='size/mtime_ns; weight contents are not hashed by CPU preflight',
                architecture=config['architectures'][0])


def check(model_dir, tokenizer_dir):
    c.offline()
    report = dict(status='INCOMPATIBLE', python=sys.version, executable=sys.executable,
                  platform=platform.system(), conda_env=os.environ.get('CONDA_DEFAULT_ENV'), checks=[],
                  model_weights_loaded=False, cuda_probe='NOT_RUN_CPU_ONLY', packages_changed=False)
    try:
        inventory = model_inventory(model_dir)
    except Exception as exc:
        report.update(failure_category='artifact', error=repr(exc), traceback=traceback.format_exc())
        return report
    try:
        samsone = SamsoneText(tokenizer_dir)
    except ImportError as exc:
        report.update(failure_category='environment', error=repr(exc), traceback=traceback.format_exc())
        return report
    except Exception as exc:
        report.update(failure_category='artifact', error=repr(exc), traceback=traceback.format_exc())
        return report
    for name in ('torch', 'transformers', 'tokenizers', 'safetensors'):
        item = dict(component=name, status='FAILED')
        try:
            module = importlib.import_module(name)
            item.update(status='PASS', version=getattr(module, '__version__', None))
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
        report['checks'].append(item)
    if any(x['status'] != 'PASS' for x in report['checks']):
        report['failure_category'] = 'environment'
        report['action'] = 'Keep the source environment unchanged. Use the documented clone adaptation, then rerun env.'
        return report
    try:
        import transformers
        # This lazy import also exercises the real model implementation and its transitive imports.
        model_class = getattr(transformers, 'Qwen3_5ForConditionalGeneration')
        report['model_class'] = model_class.__name__
        config = transformers.AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        if config.model_type != 'qwen3_5':
            raise ValueError('AutoConfig did not resolve to Qwen3.5')
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        rendered = tokenizer.apply_chat_template([dict(role='user', content='Return JSON only.')],
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if not rendered.endswith('<think>\n\n</think>\n\n'):
            raise ValueError('the installed Qwen chat template did not disable thinking as expected')
        ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
        if not ids or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
            raise ValueError('invalid Qwen tokenizer/EOS/PAD')
        report.update(model_inventory=inventory, samsone_tokenizer=samsone.identity,
                      template_probe_tokens=len(ids), status='CPU_READY',
                      limitation='No production weight loading or CUDA kernels were exercised; single-GPU pilot checks these.')
    except Exception as exc:
        report.update(failure_category='environment', error=repr(exc), traceback=traceback.format_exc(),
                      action='The existing environment cannot run this Qwen artifact. Clone it using clone_env.sh; do not upgrade the source environment.')
    return report
