"""Read-only, checkpoint-bound reuse of the original PASS CPU prefix payloads."""
import json
from samsone356m_mesh_mmar_analysis import storage as old_storage
from samsone356m_mesh_mmar_analysis import config as old_config
from samsone356m_mesh_mmar_analysis.frontend import tensor_sha
from . import config

def raw_description(d):
    return {k:v for k,v in d.items() if k!='intervention_regions'}

class Prior:
    def __init__(self,a,rows,descriptions,bindings):
        self.root=a.prior_root
        self.records=[]
        self.identity=dict(status='DISABLED' if a.no_prefix_reuse else 'NOT_APPLICABLE_TO_S2ONLY' if a.variant!='s1s2' else 'NO_PRIOR_DIRECTORY')
        if a.no_prefix_reuse or a.variant!='s1s2' or not self.root.exists(): return
        cfg=json.loads((self.root/'run_config.json').read_text(encoding='utf-8'))
        report=json.loads((self.root/'analysis_report.json').read_text(encoding='utf-8'))
        if (cfg.get('model')!='mesh' or cfg.get('checkpoint_spec',{}).get('schema')!=454 or
            cfg.get('checkpoint_spec',{}).get('run')!=config.MODELS['s1s2']['run'] or
            cfg.get('checkpoint_sha256')!=bindings['checkpoint'] or cfg.get('catalog_sha256')!=bindings['catalog'] or
            cfg.get('prompts_sha256')!=config.sha([raw_description(d) for d in descriptions]) or
            cfg.get('assets_sha256')!=bindings['assets'] or cfg.get('execution',{}).get('device_type')!='cpu' or
            cfg.get('source_sha256')!=old_config.source_identity() or
            cfg.get('protocol')!=json.loads(json.dumps(old_config.protocol())) or
            report.get('status')!='PASS' or report.get('rows_completed')!=config.ROWS or
            report.get('identity_sha256')!=config.sha(cfg) or not report.get('model_state_unchanged')):
            raise ValueError('prior is not matching PASS schema454/CPU/frontend/input/checkpoint')
        observed=self.root/'observations.jsonl'; final=self.root/'questions.jsonl'
        if config.file_sha(final)!=report.get('questions_sha256'): raise ValueError('prior completed result changed')
        records=[json.loads(line) for line in observed.read_text(encoding='utf-8').splitlines()]
        complete=[json.loads(line) for line in final.read_text(encoding='utf-8').splitlines()]
        if len(records)!=len(rows) or len(complete)!=len(rows): raise ValueError('prior must cover all1000')
        for old,finished,row,d in zip(records,complete,rows,descriptions):
            for record in (old,finished):
                if (record.get('record_sha256')!=config.sha({k:v for k,v in record.items() if k!='record_sha256'}) or
                    record.get('sample_sha256')!=config.sha(row) or record.get('id')!=row['id'] or
                    record.get('prompt_sha256')!=config.sha(raw_description(d))):
                    raise ValueError('prior row identity or checksum differs')
            if any(old['decisions'][k]!=finished['decisions'][k] for k in old['decisions']):
                raise ValueError('prior natural/final decisions conflict')
            if 'prefix_cache' not in old: raise ValueError('prior observation lacks prefix provenance')
        self.records=records
        self.identity=dict(status='MATCHING_PASS_CPU_PREFIX_SOURCE',run_config_sha256=config.file_sha(self.root/'run_config.json'),
            observations_sha256=config.file_sha(observed),questions_sha256=config.file_sha(final),
            old_source_sha256=cfg['source_sha256'],rows=len(records),execution=cfg['execution'],
            absent_payload_policy='fresh_CPU_frontend_if_missing; corruption_is_error')

    def load(self,index,audio_metadata):
        if not self.records: return None
        row=self.records[index]
        if row['audio']['encoded_sha256']!=audio_metadata['encoded_sha256'] or row['audio']['encoded_bytes']!=audio_metadata['encoded_bytes']:
            raise ValueError('current encoded audio differs from cached source')
        artifact=row['prefix_cache']
        path=self.root/artifact['path']
        if not path.resolve().is_relative_to(self.root.resolve()): raise ValueError('prior cache path escaped root')
        if not path.exists(): return None
        values=old_storage.load_arrays(self.root,artifact)
        import torch
        prefix=torch.from_numpy(values['prefix']);mask=torch.from_numpy(values['mask'])
        if tensor_sha(prefix)!=row['audio']['prefix_sha256'] or tensor_sha(mask)!=row['audio']['mask_sha256']:
            raise ValueError('prior input tensor changed')
        return prefix,mask,dict(row['audio'],prefix_reused=True,frontend_device='cpu',
            cache_artifact=artifact,old_full=row['decisions']['full'],old_early=row['decisions']['early'])
