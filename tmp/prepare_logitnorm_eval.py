from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'code/RSmol'
PACKAGE = BASE/'samsone356m_logitnorm_eval'
PACKAGE.mkdir(exist_ok=False)

def write(name, text):
    (PACKAGE/name).write_text(text, encoding='utf-8', newline='\n')

protected = {}
for folder in ('samsone_stage1', 'samsone_eval', 'samsone356m_eval', 'samsone356m_s2_eval',
               'samsone356m_s2_concat_gate_eval', 'samsone356m_dual_delta_eval',
               'samsone356m_s2_multipass_option_logitnorm'):
    for file in (BASE/folder).rglob('*'):
        if file.is_file() and file.suffix in ('.py','.json','.sh','.md','.txt') and '__pycache__' not in file.parts:
            protected[file.relative_to(ROOT).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
write('parent_sources.json', json.dumps(dict(sources_raw_sha256=protected), indent=2)+'\n')
raw = (ROOT/'RM.md').read_bytes()
write('rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')

mother = BASE/'samsone356m_dual_delta_eval'
for name in ('arguments.py','preflight.py','submit.py','benchmark.py','run.sh'):
    s = (mother/name).read_text(encoding='utf-8').replace('samsone356m_dual_delta_eval','samsone356m_logitnorm_eval')
    s = s.replace('eval_3090.sh','eval_4090.sh').replace('pdgpu-3090','pdgpu-4090')
    s = s.replace('three independently admitted single3090','two independently admitted single4090').replace('356m-dualdelta','356m-logitnorm')
    if name == 'arguments.py':
        s = s.replace('from samsone356m_adqa_eval import arguments as adqa\n','')
        s = s.replace("return adqa.protocol(dtype) if benchmark == 'adqa' else native.protocol(dtype)","return native.protocol(dtype)")
        start = s.index("    if a.benchmark == 'adqa':")
        end = s.index('    for key, value in vars(a).items():',start)
        s = s[:start]+"    from samsone_eval.arguments import resolve as resolve_data\n    resolve_data(a)\n"+s[end:]
        start = s.index('    for folder in (',s.index('def source_identity'))
        end = s.index('    return common.sha',start)
        s = s[:start]+'''    paths += list((common.ROOT/'samsone356m_s2_multipass_option_logitnorm').glob('*.py'))
    paths += [common.ROOT/'samsone356m_s2_eval/comparison.py']
'''+s[end:]
    elif name == 'submit.py':
        s = s.replace('from samsone356m_adqa_eval.data import AdmissionError','from .data import AdmissionError')
    elif name == 'benchmark.py':
        s = s.replace('from samsone356m_adqa_eval import data as adqa_data\n','')
        s = s.replace(", question=sample['question']",'')
        start = s.index("        if a.benchmark != 'adqa':")
        end = s.index("        if result['status']", start)
        s = s[:start]+"        report['official_evaluation'] = result\n        report['empty_answers'] = sum(not r['generation']['generated_text'] for r in journal.rows)\n"+s[end:]
        s = s.replace('adqa_data.AdmissionError','data.AdmissionError')
    elif name == 'run.sh':
        s = s.replace('benchmark|submit|score','benchmark|submit').replace('env/benchmark/submit/score','env/benchmark/submit')
    write(name,s)

s = (mother/'data.py').read_text(encoding='utf-8')
s = s.replace('from samsone356m_adqa_eval import data as adqa_data, scoring as adqa_score\n','')
s = s.replace("    ADQA already persists dataset-relative paths and is unchanged.\n",'')
s = s.replace("a.benchmark == 'adqa' or ",'')
start = s.index('def module(a):')
end = s.index('def prepare(a):',start)
s = s[:start]+'''class AdmissionError(ValueError):
    def __init__(self, phase, errors):
        self.phase, self.errors = phase, errors
        super().__init__(f'{phase}: {len(errors)} input admission errors: {errors[:5]}')


def assets(a):
    return dict(metadata_sha256=common.file_sha(a.metadata_json),
                scorer_sha256=common.file_sha(a.evaluation_script))


'''+s[end:]
s = s.replace('module(a).prepare(a)','official_data.prepare(a)')
start = s.index("    if a.benchmark != 'adqa':")
end = s.index('    audit.update(',start)
s = s[:start]+'''    key = official_score.prediction_key(a.evaluation_script)
    audit['comparison'] = comparison.check(a, catalog, key)
    # Compare original reference inputs before making paths mount-independent.
    audit['legacy_absolute_catalog_sha256'] = common.sha(catalog)
    catalog = [portable_record(a, row) for row in catalog]
    audit['catalog_path_policy'] = CATALOG_PATH_POLICY
'''+s[end:]
s = s.replace('module(a).iterate(a, records)','official_data.iterate(a, records)')
s = s.replace('module(a).describe(sample)','official_data.describe(sample)')
s = s.replace("adqa_score.run(a.output_dir, catalog, rows) if a.benchmark == 'adqa' else ",'')
write('data.py',s)

parent = BASE/'samsone356m_s2_concat_gate_eval'
s = (parent/'recurrent.py').read_text(encoding='utf-8').replace('samsone356m_s2_l14_25x3_concat_gate','samsone356m_s2_multipass_option_logitnorm')
write('recurrent.py',s)
s = (parent/'runtime.py').read_text(encoding='utf-8')
s = s.replace('Strict schema2 concat gate','Strict schema101 LogitNorm-trained concat gate')
s = s.replace('from samsone356m_eval import runtime as native','from samsone356m_s2_multipass_option_logitnorm import initialization as native')
s = s.replace('samsone356m_s2_l14_25x3_concat_gate','samsone356m_s2_multipass_option_logitnorm')
s = s.replace('isolated_Samsone356M_S2_concat_gate_model_only_restore_native_generation','isolated_Samsone356M_schema101_model_only_restore_raw_T3_native_generation')
start = s.index("    c = saved.get('contract', {})")
end = s.index("    return dict(route=saved",start)
s = s[:start]+'''    c = saved.get('contract', {})
    if not isinstance(c, dict):
        raise ValueError('training contract must be a mapping')
    geometry = c.get('geometry', {})
    if not isinstance(geometry, dict):
        raise ValueError('training geometry must be a mapping')
    expected_geometry = training.geometry(geometry.get('rows', 0))
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != registry.STEP
            or saved.get('cursor') != [3, 0] or saved.get('epochs') != 3
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None
            or c.get('recipe') != training.RECIPE or geometry != expected_geometry
            or expected_geometry['total_steps'] != registry.STEP
            or c.get('execution') != dict(kind='formal', smoke_updates=None)):
        raise ValueError('expected formal schema101 LogitNorm route/step12789/cursor[3,0]/FP32 recipe and actual-row geometry')
    if saved.get('contract_sha256') != digest(c):
        raise ValueError('saved training contract checksum differs from its recorded contents')
    if c.get('initialization', {}).get('sha256') != training.RELEASED_SHA256:
        raise ValueError('training initialization differs from the calibrated released checkpoint SHA256')
'''+s[end:]
s = s.replace('optimizer_restored=False, rng_restored=False)',"optimizer_restored=False, rng_restored=False, inference_rescaling=False,\n                radius_used_in_forward=False, training_loss=c['recipe']['loss'], formal_training=True)")
# Fixed released checkpoint identity, stable read/hash and strict model-only load.
s = s.replace("    instance, audit = native.construct(baseline, device='cpu', dtype='float32')",'''    initial_stat = args.initial_checkpoint.stat()
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    from samsone356m_s2_multipass_option_logitnorm.contract import RELEASED_SHA256
    initial_after = args.initial_checkpoint.stat()
    if ((initial_stat.st_size, initial_stat.st_mtime_ns) != (initial_after.st_size, initial_after.st_mtime_ns)
            or audit['checkpoint_sha256'] != RELEASED_SHA256):
        raise ValueError('original calibrated released checkpoint SHA256 differs or changed during load')''')
s = s.replace("    instance._s2_eval_model = args.model", "    audit['execution'].update(readout='raw_T3', inference_rescaling=False, training_loss_executed=False)\n    instance._s2_eval_model = args.model")
write('runtime.py',s)
write('__init__.py','"""Isolated schema101 raw-T3 MMAU/MMAR evaluation; no LogitNorm inference scaling."""\n')
(BASE/'run_samsone356m_logitnorm_eval_4090.sh').write_text(
    (BASE/'run_samsone356m_dual_delta_eval_3090.sh').read_text().replace('samsone356m_dual_delta_eval','samsone356m_logitnorm_eval'),encoding='utf-8',newline='\n')
print('Created isolated evaluator; protected',len(protected),'existing source/asset files.')
