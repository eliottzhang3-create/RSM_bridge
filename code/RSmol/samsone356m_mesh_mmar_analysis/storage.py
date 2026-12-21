"""Durable arrays and contiguous checksummed records; complete corruption stops."""
import io
import json
import os
import time
from pathlib import Path
from samsone_stage1.common import write_json
from samsone_eval.storage import append_line, recover, output_lock, claim_output
from . import config


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('immutable artifact changed: '+str(path))
    else:
        write_json(path,value)


def save_arrays(directory, relative, arrays):
    import numpy as np
    path = directory/relative
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError('artifact path escaped run directory')
    path.parent.mkdir(parents=True,exist_ok=True)
    stream = io.BytesIO(); np.savez_compressed(stream,**arrays); content = stream.getvalue()
    import hashlib
    digest = hashlib.sha256(content).hexdigest()
    if path.exists() and config.file_sha(path) != digest:
        # Only a not-yet-journaled artifact may be replaced by this writer.
        os.replace(path,path.with_name(path.name+'.orphan-'+str(time.time_ns())))
    if not path.exists():
        temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
        with temporary.open('wb') as handle:
            handle.write(content);handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path)
    return dict(path=relative,sha256=digest,bytes=len(content),
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()})


def load_arrays(directory, artifact):
    import numpy as np
    path = directory/artifact['path']
    if (not path.resolve().is_relative_to(directory.resolve()) or not path.is_file()
        or path.stat().st_size != artifact['bytes'] or config.file_sha(path) != artifact['sha256']):
        raise ValueError('array identity/path differs: '+str(path))
    with np.load(path,allow_pickle=False) as handle:
        arrays = {k:handle[k] for k in handle.files}
    if {k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()} != artifact['arrays']:
        raise ValueError('array shape/dtype inventory differs')
    return arrays


def validate_record(row, sample, model, final=False, directory=None):
    if (row.get('row_index') != sample['row_index'] or row.get('id') != sample['id']
        or row.get('sample_sha256') != config.sha(sample)
        or row.get('record_sha256') != config.sha({k:v for k,v in row.items() if k != 'record_sha256'})
        or set(row.get('decisions',{})) != set(config.conditions(model,final))):
        raise ValueError('question identity/checksum/condition inventory differs')
    count = len(sample['choices'])
    for name,decision in row['decisions'].items():
        if model == 'baseline':
            expected_layers,expected_routers = list(range(32)),[]
        elif name in ('full',*config.STATIC):
            expected_layers = list(range(13))+list(range(13,28))*2+list(range(28,32))
            expected_routers = list(config.ROUTERS)
        elif name.startswith('read_block'):
            stage = int(name.split('_')[2][1:])
            expected_layers = list(range(13,28))*(2-stage)+list(range(28,32))
            expected_routers = [config.ROUTERS[2*stage+1],*config.ROUTERS[2*(stage+1):]]
        else:
            expected_layers,expected_routers = list(range(28,32)),['read_final']
        if (decision.get('trajectory',{}).get('layer_trace') != expected_layers
            or decision['trajectory'].get('router_trace') != expected_routers
            or decision['trajectory'].get('block_calls') != len(expected_layers)):
            raise ValueError('recorded physical computation trajectory differs: '+name)
        probabilities = decision.get('candidate_probabilities',[])
        logits = decision.get('candidate_logits',[])
        if (len(probabilities) != count or len(logits) != count or abs(sum(probabilities)-1) > 1e-8
            or not all(0 <= p <= 1 for p in probabilities) or not 0 <= decision['predicted_slot'] < count
            or not 0 <= decision['letter_mass'] <= 1.00000001 or decision['entropy'] < -1e-12
            or decision['trajectory']['final_norm_calls'] != 1 or decision['trajectory']['cache_slots'] != 0
            or not decision['trajectory']['full_sequence_coda']):
            raise ValueError('invalid decision: '+name)
        gold = sample['gold_slot']
        if decision['correct'] != (gold is not None and decision['predicted_slot'] == gold):
            raise ValueError('saved correctness differs from independent gold mapping')
    if final and model == 'mesh' and not row.get('calibration_sha256'):
        raise ValueError('static decisions need cross-fit calibration identity')
    if directory is not None and model == 'mesh':
        load_arrays(directory,row['trace_artifact'])
    json.dumps(row,allow_nan=False)


class Journal:
    def __init__(self,directory,catalog,model,final=False):
        self.directory,self.catalog,self.model,self.final = directory,catalog,model,final
        self.path = directory/('questions.jsonl' if final else 'observations.jsonl')
        self.rows = recover(self.path)
        if len(self.rows) > len(catalog):
            raise ValueError('journal exceeds catalog')
        for row,sample in zip(self.rows,catalog):
            validate_record(row,sample,model,final,directory)
        if final:
            progress_path = directory/'progress.jsonl'
            events = recover(progress_path)
            expected = [dict(row_index=i,id=row['id'],record_sha256=row['record_sha256'])
                        for i,row in enumerate(self.rows)]
            if events != expected[:len(events)] or len(events) > len(expected):
                raise ValueError('progress identity differs from durable questions')
            for event in expected[len(events):]:
                append_line(progress_path,event)

    def append(self,row):
        row = {k:v for k,v in row.items() if k != 'record_sha256'}
        row['record_sha256'] = config.sha(row)
        index = len(self.rows)
        if index >= len(self.catalog):
            raise ValueError('journal already complete')
        validate_record(row,self.catalog[index],self.model,self.final,self.directory)
        append_line(self.path,row);self.rows.append(row)
        if self.final:
            append_line(self.directory/'progress.jsonl',dict(row_index=index,id=row['id'],record_sha256=row['record_sha256']))


def complete(directory, model):
    directory = Path(directory)
    identity = json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    report = json.loads((directory/'analysis_report.json').read_text(encoding='utf-8'))
    rows = json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    descriptions = json.loads((directory/'prompts.json').read_text(encoding='utf-8'))
    if (identity['model'] != model or identity['catalog_sha256'] != config.sha(rows)
        or identity['prompts_sha256'] != config.sha(descriptions) or identity['protocol'] != protocol_json()
        or identity['checkpoint_spec'] != config.MODELS[model]
        or report.get('status') != 'PASS' or report.get('identity_sha256') != config.sha(identity)
        or report.get('rows_completed') != config.ROWS or not report.get('model_state_unchanged')):
        raise ValueError('incomplete/wrong model/changed identity or report')
    payload = (directory/'questions.jsonl').read_bytes()
    if not payload.endswith(b'\n'):
        raise ValueError('incomplete final journal tail')
    questions = [json.loads(line) for line in payload.splitlines()]
    if len(questions) != config.ROWS or len(rows) != config.ROWS:
        raise ValueError('full exact1000 coverage required')
    if config.file_sha(directory/'questions.jsonl') != report['questions_sha256']:
        raise ValueError('completed questions changed')
    for question,sample in zip(questions,rows):
        validate_record(question,sample,model,True,directory)
    for index in sorted(set([*range(min(3,len(questions))),len(questions)-1])):
        validation = questions[index].get('validation',{})
        if (validation.get('status') not in ('PASS','RECORDED')
            or type(validation.get('full_vocab_argmax_equal')) is not bool):
            raise ValueError('required native reference validation missing')
    if model == 'mesh':
        calibration = json.loads((directory/'calibration.json').read_text(encoding='utf-8'))
        digest = config.sha(calibration)
        if any(q['calibration_sha256'] != digest for q in questions):
            raise ValueError('cross-fit identity differs across questions')
    return identity,rows,descriptions,questions,report


def protocol_json():
    # Canonical JSON representation turns configuration tuples into lists.
    return json.loads(json.dumps(config.protocol()))
