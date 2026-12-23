"""Create the isolated schema503 MeSH E3/E4 acoustic-ablation baseline once."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code/RSmol'
PARENT = 'samsone356m_mesh_l14_28x2_acoustic_loop2_lora4'
SOURCE = 'samsone356m_mesh_l14_28x2_epoch2_permute'
NAME = 'samsone356m_mesh_l14_28x2_e3e4_baseline'
PACKAGE = CODE / NAME
DELIVERY = CODE / (NAME + '_delivery')
WRAPPER = CODE / ('run_' + NAME + '_3090.sh')
ROUTE = NAME + '_5slot_fp32_2epochs_gbs128_v1'


def main():
    if any(p.exists() for p in (PACKAGE, DELIVERY, WRAPPER)):
        raise ValueError('destination already exists; builder never overwrites an experiment')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*503\b', p.read_text(encoding='utf-8'), re.M):
            raise ValueError('schema503 already occupied')
    protected = set(json.loads((CODE / (PARENT + '_delivery') / 'parent_sources.json').read_text(encoding='utf-8'))['files'])
    for name in (PARENT, SOURCE):
        protected.update(p.relative_to(ROOT).as_posix() for p in (CODE / name).rglob('*')
                         if p.is_file() and '__pycache__' not in p.parts)
        protected.add((CODE / ('run_' + name + '_3090.sh')).relative_to(ROOT).as_posix())
    protected.update(p.relative_to(ROOT).as_posix() for p in (ROOT / 'tests').glob('*acoustic_loop2_lora4*.py'))
    DELIVERY.mkdir()
    (DELIVERY / 'parent_sources.json').write_text(json.dumps({'files': {
        n: hashlib.sha256((ROOT / n).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for n in sorted(protected)}}, indent=2) + '\n', encoding='utf-8', newline='\n')
    raw = (ROOT / 'RM.md').read_bytes()
    (DELIVERY / 'rm_before.json').write_text(json.dumps(dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), indent=2) + '\n', encoding='utf-8', newline='\n')
    for p in (CODE / PARENT).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.name not in ('README.md', 'acoustic.py', 'option_spans.py'):
            dest = PACKAGE / p.relative_to(CODE / PARENT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)

    def edit(name, pairs):
        p = PACKAGE / name
        s = p.read_text(encoding='utf-8')
        for old, new in pairs:
            if old not in s:
                raise ValueError(f'expected parent text missing in {name}: {old!r}')
            s = s.replace(old, new)
        p.write_text(s, encoding='utf-8', newline='\n')

    old_route = 'samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2'
    edit('contract.py', [
        (old_route, ROUTE), ('SCHEMA = 501', 'SCHEMA = 503'),
        ("STAGE = 'MESH_ACOUSTIC_E3E4_DIRECT_S2'", "STAGE = 'MESH_E3E4_BASELINE_DIRECT_S2'"),
        ("EXTRA_ROLES=('router','acoustic_decay','acoustic_no_decay')", "EXTRA_ROLES=('router',)"),
        ("'router':4e-5,'acoustic_decay':8e-5,'acoustic_no_decay':8e-5", "'router':4e-5"),
        ('acoustic=ACOUSTIC,lora=False', 'acoustic=False,lora=False'),
        ('ACOUSTIC_E3E4_NO_LORA', 'MESH_E3E4_BASELINE'),
        ('added_parameters=373854', 'added_parameters=28830,source_added_parameters=0'),
        ('new acoustic only;', 'no new model parameters;'),
        ('all six routers/acoustic', 'all six routers'),
    ])
    p = PACKAGE / 'contract.py'
    s = p.read_text(encoding='utf-8')
    s = re.sub(r'ACOUSTIC = dict\(.*?dropout=0\.\)\n\n', '', s, flags=re.S)
    # The strict source loader imports these three functions to validate495.
    s = s.replace("paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']",
        "paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py',ROOT/'" + SOURCE + "/contract.py']")
    p.write_text(s, encoding='utf-8', newline='\n')
    edit('recurrent.py', [
        ('from .acoustic import AcousticRetrieval\n', ''),
        ('        with torch.random.fork_rng(devices=[]):\n            self.acoustic=AcousticRetrieval(native.config.hidden_size).to(self.embed_tokens.weight.device)\n', ''),
        ('                inputs_embeds=None,cache_position=None,use_cache=None,\n                acoustic_features=None,acoustic_mask=None,option_mask=None,**kwargs):',
         '                inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):'),
        ("        if acoustic_features is None or acoustic_mask is None or option_mask is None:\n            raise ValueError('explicit per-forward acoustic features/mask/option mask required')\n        if option_mask.shape!=x.shape[:2] or option_mask.dtype!=torch.bool or bool((option_mask & ~attention_mask.bool()).any()):\n            raise ValueError('invalid query positions')\n", ''),
        ("                if loop==1:\n                    h=entry+delta\n                    capture('core1_injected_input',h)\n", ''),
        ("                if loop==0:\n                    delta=self.acoustic(h,acoustic_features,acoustic_mask,option_mask)\n                    capture('acoustic_delta',delta)\n", ''),
        ("    expected.update('acoustic.'+n for n in mesh.acoustic.state_dict())\n", ''),
    ])
    edit('frontend.py', [
        ('One frozen Whisper call, unchanged native50, separate masked150 and native CE.', 'One frozen Whisper call, unchanged native50 and native CE; no acoustic branch.'),
        ('from .acoustic import pool_acoustic,pack_segments\n', ''),
        ('from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY\n', ''),
        ("    assignment=batch['metadata_batch'][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]\n    count=batch['post_audio_tokens_batch']['input_ids'].shape[0]\n", ''),
        ("        high,high_mask=pool_acoustic(raw,batch['audio_valid_samples'])\n        acoustic,acoustic_mask=pack_segments(high,high_mask,assignment,count)\n", ''),
    ])
    p = PACKAGE / 'frontend.py'
    s = p.read_text(encoding='utf-8')
    start = s.index("    query=batch['post_option_mask_batch']")
    end = s.index('\n\n\ndef forward', start)
    s = s[:start] + '    return dict(inputs_embeds=embeds,attention_mask=mask,labels=labels,use_cache=False)' + s[end:]
    p.write_text(s, encoding='utf-8', newline='\n')
    edit('data.py', [
        ('from .option_spans import option_ids,POLICY as OPTION_POLICY\n', ''),
        ("    result['option_ids']=option_ids(row,dataset,result)\n", ''),
        ("    if seal['binding'].get('option_policy')!=OPTION_POLICY:raise ValueError('wrong option span policy')\n", ''),
        ('"code": code_identity(), "text_view_policy": POLICY,\n               "option_policy":OPTION_POLICY}', '"code": code_identity(), "text_view_policy": POLICY}'),
        ("            features['valid_samples']=mask.sum(-1).long()\n", ''),
        ("{k: torch.cat([x[k] for x in features]) for k in features[0] if k!='valid_samples'}", "{k: torch.cat([x[k] for x in features]) for k in features[0]}"),
        ('            "audio_valid_samples":torch.cat([x[\'valid_samples\'] for x in features]),\n', ''),
        ('            "post_option_mask_batch":pad_sequence([torch.tensor([i>=0 for i in x[\'option_ids\']],dtype=torch.bool) for x in rows],batch_first=True,padding_value=False),\n', ''),
    ])
    edit('model.py', [
        ("def extra_name(name):return '.routers.' in name or '.acoustic.' in name", "def extra_name(name):return '.routers.' in name"),
        ("        if core.config.hidden_size==960 and sum(p.numel() for p in core.acoustic.parameters())!=345024:\n            raise ValueError('production acoustic parameter count differs')", "        if any('.acoustic.' in n or 'lora_' in n for n in self.state_dict()):\n            raise ValueError('baseline forbids acoustic and LoRA parameters')"),
        ('acoustic_added_parameters=sum(p.numel() for p in core.acoustic.parameters())', 'source_added_parameters=0'),
        ("        context={k:captured[k][i:i+1] for k in ('acoustic_features','acoustic_mask')}\n        def options(n):return {**context,'option_mask':captured['option_mask'][i:i+1,:n]}\n", ''),
        (',**options(length)', ''), (',**options(start)', ''),
        ("    if '.acoustic.' in name:\n        return 'acoustic_no_decay' if '.query_norm.' in name else 'acoustic_decay'\n", ''),
        ("        if any('lora_' in n for n in self.state_dict()):raise ValueError('LoRA is forbidden in E3/E4 revision')\n", ''),
    ])
    edit('initialization.py', [
        ('Inherit complete trained495 model; add zero-output acoustic only.', 'Inherit complete trained495 model including all learned MeSH routers; no added tensors.'),
        (" for n,v in model.state_dict().items() if '.acoustic.' not in n", ' for n,v in model.state_dict().items()'),
        ('acoustic_initialized=True', 'acoustic_initialized=False'),
    ])
    edit('optimization.py', [
        ('five named groups / three independent LR curves', 'seven named groups / three independent LR curves'),
        ('all nine named groups', 'all seven named groups'),
    ])
    edit('preflight.py', [
        ('[MeSH-L14-28-Acoustic-QNorm]', '[MeSH-E3E4-Baseline]'),
        ('[Acoustic-E3E4] trained495 model/routers; new acoustic; no LoRA;', '[MeSH-E3E4-Baseline] trained495 model/routers; no new parameters;'),
    ])
    edit('run.sh', [(PARENT, NAME), ('samsone356m_acoustic_loop2_lora4_', 'samsone356m_mesh_e3e4_baseline_')])
    edit('staging.py', [('samsone356m_acoustic_loop2_lora4_', 'samsone356m_mesh_e3e4_baseline_')])
    s = (CODE / ('run_' + PARENT + '_3090.sh')).read_text(encoding='utf-8')
    for old, new in [
        (PARENT, NAME), (old_route, ROUTE), ('ACOUSTIC_E3E4_NO_LORA schema=501', 'MESH_E3E4_BASELINE schema=503'),
        ('params373854 acoustic345024 LoRA_disabled heads4x32 queryRMSNorm outputZero native50 acoustic150', 'params28830 source_added0 acoustic_disabled LoRA_disabled native50'),
        (' acoustic1e-6/8e-5/8e-6; nine_named_groups', '; seven_named_groups'),
        ('s356-ae34-', 's356-be34-')]:
        if old not in s: raise ValueError('wrapper substitution missing: ' + old)
        s = s.replace(old, new)
    WRAPPER.write_text(s, encoding='utf-8', newline='\n')
    print('Created isolated baseline:', NAME)


if __name__ == '__main__':
    main()
