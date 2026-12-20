"""One disposable CPU process per checkpoint; metadata/text only admission."""
import json
import traceback
from samsone_stage1 import common
from . import config, data


def asset_identity(audit):
    def clean(value):
        if isinstance(value,dict):
            return {k:clean(v) for k,v in value.items() if k not in ('_name_or_path','name_or_path','transformers_version')}
        if isinstance(value,(list,tuple)):
            return [clean(v) for v in value]
        return value
    return config.sha(clean({k:audit[k] for k in ('tokenizer','text_config','whisper_config','feature_extractor_config')}))


def admission(a,device='cpu'):
    from samsone_stage1 import environment
    from samsone356m_stage2_compare_eval import runtime
    config.parents()
    env = environment.check()
    if env['status'] != 'ENVIRONMENT_READY':
        raise RuntimeError('existing offline environment failed: '+repr(env))
    rows,dataset_audit = data.catalog(a)
    instance,audit = runtime.construct(a,device=device,dtype='float32')
    descriptions,prompt_sha = data.prompts(instance,rows)
    actual = dict(catalog=config.sha(rows),prompts=prompt_sha,checkpoint=audit['checkpoint_sha256'],
        source=config.source_identity(),assets=asset_identity(audit))
    for key,value in actual.items():
        expected = getattr(a,'expected_'+key+'_sha256')
        if expected is not None and expected != value:
            raise ValueError('identity changed since CPU admission: '+key)
    return instance,rows,descriptions,dict(status='READY_FOR_GPU',bindings=actual,
        dataset_audit=dataset_audit,model=audit,environment=env)


def main(argv=None):
    a = config.resolve(config.parser().parse_args(argv))
    try:
        instance,rows,descriptions,report = admission(a)
        del instance
    except Exception as exc:
        report = dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    if a.report is not None:
        common.write_json(a.report,report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return int(report['status'] != 'READY_FOR_GPU')


if __name__ == '__main__':
    raise SystemExit(main())
