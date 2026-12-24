"""Read-only per-question import from exactly the known pre-length-fix run."""
import copy
import json
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.storage import load_arrays
from . import storage

LEGACY_SOURCE = 'f16b0f86f9541deb08e30d5c7d71e43d6ae234907a0f834c9b2a443956c8320b'
INPUT_KEYS = ('encoded_sha256', 'valid_samples', 'processed_waveform', 'processed_mask', 'features',
              'encoder_sha256', 'projector_sha256', 'projected_sha256')


class Importer:
    def __init__(self, config, a, rows, admitted, execution):
        self.items = []
        self.directory = None
        self.reason = 'not_requested'
        self.cfg = None
        self.inference_config_sha = None
        if not a.reuse_results_root:
            return
        spec = config.MODELS[a.variant]
        self.directory = a.reuse_results_root/a.task/spec['run']/'step-4264'
        if not (self.directory/'run_config.json').is_file():
            self.reason = 'task_has_no_saved_records'
            return
        cfg = json.loads((self.directory/'run_config.json').read_text(encoding='utf-8'))
        report = json.loads((self.directory/'analysis_report.json').read_text(encoding='utf-8'))
        audit = json.loads((self.directory/'model_audit.json').read_text(encoding='utf-8'))
        expected_protocol = json.loads(json.dumps(config.protocol()))
        expected_protocol.pop('audio_length')
        if (cfg.get('task') != a.task or cfg.get('model_spec') != json.loads(json.dumps(spec))
                or cfg.get('protocol') != expected_protocol or cfg['bindings'].get('source') != LEGACY_SOURCE
                or report.get('identity_sha256') != common.sha(cfg) or report.get('smoke_only') is not False
                or cfg.get('execution', {}).get('smoke_rows') != 0 or audit.get('bindings') != cfg['bindings']):
            raise ValueError('legacy reuse identity is not the exact supported pre-audio-length-fix run: '+str(self.directory))
        for key in ('catalog', 'prompts', 'views', 'audio_plan', 'checkpoint', 'assets'):
            if cfg['bindings'].get(key) != admitted['bindings'][key]:
                raise ValueError('legacy reuse differs in '+key)
        for key in ('torch', 'transformers', 'python', 'lm_device', 'frontend_device', 'threads', 'gpu_name', 'torch_cuda'):
            if cfg['execution'].get(key) != execution.get(key):
                raise ValueError('legacy exact reuse needs matching computation environment: '+key)
        for name, key in (('input_catalog.json', 'catalog'), ('prompts.json', 'prompts'),
                          ('view_plan.json', 'views'), ('audio_plan.json', 'audio_plan')):
            value = json.loads((self.directory/name).read_text(encoding='utf-8'))
            if common.sha(value) != cfg['bindings'][key]:
                raise ValueError('legacy saved input checksum differs: '+name)
        path = self.directory/'questions.jsonl'
        if path.is_file():
            with path.open('rb') as stream:
                for i, line in enumerate(stream):
                    if not line.endswith(b'\n'):
                        break  # Read-only: never truncate legacy partial tails.
                    if i >= len(rows):
                        raise ValueError('too many legacy durable records')
                    item = json.loads(line)
                    storage.validate(config, item, rows[i], a.task, self.directory)
                    self.items.append(item)
        self.cfg = cfg
        self.inference_config_sha = common.sha(cfg)
        self.reason = 'validated_known_legacy_records'

    def eligible(self, index, provenance, prefix_hashes):
        if index >= len(self.items):
            return False, 'not_previously_completed'
        item = self.items[index]
        old = item['input_provenance']
        for key in INPUT_KEYS:
            if old.get(key) != provenance.get(key):
                return False, 'input_changed:'+key
        for name, prefix_sha in prefix_hashes.items():
            if item['views'][name]['prefix_sha256'] != prefix_sha:
                return False, 'prefix_changed:'+name
        return True, 'exact_input_and_prefix_match'

    def copy(self, index, provenance, destination):
        original = self.items[index]
        item = copy.deepcopy(original)
        item['input_provenance'] = provenance
        item['reuse_provenance'] = dict(policy='verified_legacy_f16_exact_input_v2',
            inference_source_sha256=LEGACY_SOURCE, inference_config_sha256=self.inference_config_sha,
            original_record_sha256=original['record_sha256'], original_task=self.cfg['task'],
            decisions_sha256=common.sha(original['decisions']), views_sha256=common.sha(original['views']),
            decisions_and_views_unchanged=True)
        item.pop('record_sha256')
        artifacts = []
        for artifact in original.get('artifacts', []):
            values = load_arrays(self.directory, artifact)
            artifacts.append(storage.save_arrays(destination, artifact['path'], values))
        item['artifacts'] = artifacts
        return item
