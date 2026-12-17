"""Few-sample FP32 diagnostics of the existing final SPRI checkpoint."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import traceback

from samsone_stage1 import common
from samsone_spri_stage1_eval import registry


def parse(argv=None):
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=registry.checkpoint(11543))
    p.add_argument('--initial-checkpoint', type=Path, default=registry.RELEASED)
    p.add_argument('--moe-initialization', type=Path)
    p.add_argument('--data-dir', type=Path, default=common.REMOTE/'data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4')
    p.add_argument('--dataset', choices=('both', 'reasonaqa', 'mmau'), default='both')
    p.add_argument('--samples', type=int, default=8, help='per dataset, 1..20; ReasonAQA stratified over four views')
    for key in ('dataset-dir', 'metadata-json', 'parquet', 'audio-root', 'output-dir'):
        p.add_argument('--'+key, type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    p.add_argument('--weights-only', action='store_true')
    p.add_argument('--skip-weight-drift', action='store_true')
    p.add_argument('--submit', action='store_true', help='submit one 3090 job; never called by a normal diagnostic run')
    p.add_argument('--check-args', action='store_true')
    a = p.parse_args(argv)
    if not 1 <= a.samples <= 20:
        p.error('--samples must be 1..20')
    if a.weights_only and a.skip_weight_drift:
        p.error('weights-only requires weight drift')
    if a.submit and (a.weights_only or a.device != 'cuda:0'):
        p.error('--submit is for CUDA sample diagnostics; run weights-only directly on CPU')
    a.dataset_dir = a.dataset_dir or common.REMOTE/'data/MMAU_test_mini'
    a.metadata_json = a.metadata_json or a.dataset_dir/'mmau-test-mini.json'
    a.parquet = a.parquet or a.dataset_dir/'test_mini.parquet'
    a.audio_root = a.audio_root or a.dataset_dir/'test-mini-audios'
    a.output_dir = a.output_dir or common.REMOTE/'outputs/RSmol/samsone134m_spri_diagnostics'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    a.model, a.step, a.benchmark = registry.KEY, 11543, 'mmau'
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    if a.report is not None:
        p.error('use --output-dir; report.json is written within that independent directory')
    protected = (a.checkpoint.parent, a.initial_checkpoint.parent, a.data_dir, a.dataset_dir,
                 a.audio_root, common.REMOTE/'outputs/RSmol'/registry.ROUTE,
                 common.REMOTE/'outputs/RSmol'/registry.NAMESPACE,
                 *((a.moe_initialization,) if a.moe_initialization is not None else ()))
    if any(a.output_dir == x or a.output_dir.is_relative_to(x) or x.is_relative_to(a.output_dir) for x in protected):
        p.error('output must be separate from training, benchmark outputs and data/model assets')
    return a


def submit_command(a):
    forwarded = []
    for key in ('checkpoint', 'initial_checkpoint', 'moe_initialization', 'text_model_dir', 'whisper_dir',
                'data_dir', 'dataset', 'samples', 'dataset_dir', 'metadata_json', 'parquet', 'audio_root',
                'output_dir', 'device'):
        value = getattr(a, key)
        if value is not None:
            forwarded += ['--'+key.replace('_', '-'), str(value)]
    if a.skip_weight_drift:
        forwarded.append('--skip-weight-drift')
    name = 'spri-diag-'+common.sha(str(a.output_dir))[:12]
    return ['vc', 'submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(common.ROOT), 'JOB=1:1',
            str(common.ROOT/'log/samsone_spri_stage1_diagnostics'/f'{name}.JOB.log'), '--cmd',
            shlex.join(['bash', 'samsone_spri_stage1_diagnostics/run.sh', *forwarded])]


def initialization_path(a, contract):
    if a.moe_initialization is not None:
        return a.moe_initialization
    found = set()
    # The training attempt stores the exact immutable initialization cache path.
    for path in a.checkpoint.parent.parent.glob('attempt-*.json'):
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('contract') == contract and value.get('moe_initialization'):
            candidate = Path(value['moe_initialization'])
            if candidate.is_dir():
                found.add(candidate.resolve())
    if len(found) != 1:
        raise FileNotFoundError('cannot uniquely locate the actual training initialization; pass --moe-initialization DIR '
                                '(the model.pt/initialization.json directory from formal/attempt-*.json); '
                                'or --skip-weight-drift for activations only. SVD will not be recomputed.')
    return found.pop()


def reasonaqa_rows(a, expected_seal):
    from samsone_spri_stage1.contract import load_sealed
    seal = load_sealed(a.data_dir/'manifest.json')
    if seal.get('seal_sha256') != expected_seal:
        raise ValueError('ReasonAQA manifest seal differs from the training checkpoint')
    views = ('reasonaqa_mcq', 'reasonaqa_yes_no', 'reasonaqa_open_qa', 'reasonaqa_caption')
    quotas = {view:a.samples//4+int(i < a.samples % 4) for i, view in enumerate(views)}
    selected, counts = [], {view:0 for view in views}
    with (a.data_dir/'train.jsonl').open(encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            view = row.get('view')
            if view in quotas and counts[view] < quotas[view]:
                if row.get('source') != 'reasonaqa_oneaudio' or not row.get('resolved_path'):
                    raise ValueError('invalid selected ReasonAQA row')
                selected.append((index, row)); counts[view] += 1
            if len(selected) == a.samples:
                break
    if len(selected) != a.samples:
        raise ValueError('not enough ReasonAQA records for requested per-view quotas')
    return selected


def teacher_forced(instance, row, a, observe):
    import torch
    from samsone_spri_stage1 import data
    from samsone_spri_stage1.optimization import move
    from samsone_spri_stage1_eval.runtime import MaskBridge
    tokenizer = data.native_tokenizer(a.text_model_dir)
    text = data.text_dataset(tokenizer, max_tokens=instance.model.text_model.model.config.max_position_embeddings)
    encoded = data.encode_record(row, text)
    encoded['path'] = row['resolved_path']
    dataset = data.AudioDataset([encoded], instance)
    batch = move(data.collate([dataset[0]], tokenizer), instance.device)
    start = 52+encoded['response'].index(1)
    lm = instance.model.text_model.model
    cache = lm.config.use_cache; lm.config.use_cache = False
    try:
        observe.answer_start = start
        with MaskBridge(lm), observe, torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            output, _ = instance.model(**batch, max_tokens=None)
        # A second, hook-free pass confirms the observer did not alter the model.
        with MaskBridge(lm), torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            plain, _ = instance.model(**batch, max_tokens=None)
        torch.testing.assert_close(output.logits, plain.logits, rtol=1e-4, atol=1e-4)
        if not torch.equal(output.logits[:, start-1:-1].argmax(-1), plain.logits[:, start-1:-1].argmax(-1)):
            raise ValueError('observer changed an answer-prediction argmax')
        return dict(mode='teacher_forced', ce=float(output.loss), answer_tokens=sum(encoded['response']),
                    sequence_tokens=52+len(encoded['post']), observer_logit_parity=True,
                    prompt=row['input'], target=row['answer'])
    finally:
        lm.config.use_cache = cache


def merge_statistics(destination, observer):
    from .metrics import Statistics
    for layer, scopes in observer.stats.items():
        for name, stat in scopes.items():
            target = destination.setdefault(layer, {}).setdefault(name, Statistics())
            target.values.extend(stat.values); target.assignments.extend(stat.assignments)


def execute(a):
    common.offline(); common.vendor()
    import torch
    from samsone_spri_stage1.initialization import verify_artifact
    from samsone_spri_stage1_eval import runtime
    from .metrics import BranchObserver, weight_drift
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.output_dir.exists():
        raise FileExistsError('use a new independent --output-dir; no overwrite or benchmark resume here')
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    runtime.checkpoint_contract(saved)
    c = saved['contract']
    initial_path = initialization_path(a, c) if not a.skip_weight_drift else None
    if initial_path is not None:
        target = a.output_dir.resolve(); source = initial_path.resolve()
        if target == source or target.is_relative_to(source) or source.is_relative_to(target):
            raise ValueError('output must be separate from the actual MoE initialization artifact')
    a.output_dir.mkdir(parents=True)
    report = dict(status='RUNNING', checkpoint=str(a.checkpoint), step=11543, samples_completed=0,
                  output_dir=str(a.output_dir),
                  training_run=False, optimizer_created=False, svd_recomputed=False,
                  full_audio_audit=False, scoring_run=False, dtype='float32', device=a.device,
                  selection='first selected records; ReasonAQA quotas over MCQ/yes-no/open-QA/caption; not representative accuracy')
    common.write_json(a.output_dir/'report.json', report)
    try:
        report.update(checkpoint_sha256=common.file_sha(a.checkpoint), training_contract_sha256=saved['contract_sha256'])
        if not a.skip_weight_drift:
            path = initial_path
            seal = verify_artifact(path)
            if (seal['seal_sha256'] != c['moe_initialization_seal']
                    or seal['binding']['dense_checkpoint']['sha256'] != c['initialization']['sha256']):
                raise ValueError('MoE artifact does not match the exact initialization used by this run')
            initial = torch.load(path/'model.pt', map_location='cpu', weights_only=True, mmap=True)
            drift = weight_drift(saved['state_dict'], initial['state_dict'])
            drift.update(initialization_dir=str(path), initialization_seal=seal['seal_sha256'])
            common.write_json(a.output_dir/'weight_drift.json', drift)
            report['weight_drift'] = dict(status='PASS', matrices=len(drift['matrices']), aggregate=drift['aggregate'])
            del initial, drift
        else:
            report['weight_drift'] = dict(status='NOT_RUN_EXPLICIT_SKIP')
        dataset_seal = c.get('dataset_seal')
        del saved
        if not a.weights_only:
            instance, audit = runtime.construct(a, device=a.device, dtype='float32')
            report['model_audit'] = audit
            aggregates = {}
            def persist(item, observer):
                item['layers'] = observer.report()
                with (a.output_dir/'samples.jsonl').open('a', encoding='utf-8', newline='\n') as handle:
                    handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+'\n')
                    handle.flush()
                for group in dict.fromkeys(('all_samples', item['dataset'], item.get('view', item['dataset']))):
                    merge_statistics(aggregates.setdefault(group, {}), observer)
                report['samples_completed'] += 1
                print(json.dumps(dict(event='SPRI_DIAGNOSTIC_SAMPLE', dataset=item['dataset'], id=item['id'],
                                      samples_completed=report['samples_completed'])), flush=True)
                common.write_json(a.output_dir/'report.json', report)
            if a.dataset in ('both', 'reasonaqa'):
                for index, row in reasonaqa_rows(a, dataset_seal):
                    observer = BranchObserver(instance.model.text_model.model)
                    values = teacher_forced(instance, row, a, observer)
                    persist(dict(dataset='reasonaqa', view=row['view'], id=row['sample_key'], row_index=index,
                                 selected_metadata_sha256=common.sha(row), **values), observer)
            if a.dataset in ('both', 'mmau'):
                from samsone_stage1 import dataset
                for sample in dataset.select(a):
                    observer = BranchObserver(instance.model.text_model.model)
                    with dataset.paths(sample) as paths:
                        # Enter MaskBridge before installing observer hooks.
                        with runtime.mask_session(instance.model.text_model.model), observer:
                            result = runtime.generate(instance, paths, sample['prompt'])
                        plain = runtime.generate(instance, paths, sample['prompt'], observers=False)
                    keys = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')
                    if any(result[k] != plain[k] for k in keys):
                        raise ValueError('observed and plain native generation differ')
                    persist(dict(dataset='mmau', id=sample['id'], row_index=sample['row_index'],
                                 audio_source_sha256=sample['audio_source_sha256'], prompt=sample['prompt'],
                                 mode='native_greedy_generation', generation=result, observer_generation_parity=True), observer)
            summary = {group:{f'L{i+1}':{scope:s.report() for scope,s in scopes.items()}
                              for i,scopes in sorted(layers.items())} for group,layers in aggregates.items()}
            common.write_json(a.output_dir/'activation_summary.json', summary)
        report['status'] = 'PASS'
    except Exception as error:
        report.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
    common.write_json(a.output_dir/'report.json', report)
    return report


def main(argv=None):
    a = parse(argv)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a), vc_args=submit_command(a) if a.submit else None)))
        return 0
    if a.submit:
        (common.ROOT/'log/samsone_spri_stage1_diagnostics').mkdir(parents=True, exist_ok=True)
        result = subprocess.run(submit_command(a), check=False)
        return result.returncode
    report = execute(a)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
