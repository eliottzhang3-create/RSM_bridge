"""Read-only prior Full k9 artifacts; compare separate logical axes, never rewrite source outputs."""
import json
from pathlib import Path
from samsone_stage1 import common
from . import arguments,config,inputs,results,storage,metrics


def load_full(folder,manifest):
    import numpy as np
    folder=Path(folder);report=inputs.read(folder/'analysis_report.json');old=report['protocol']
    required=dict(width=9,physical_layers=32,parameters='float32',forward='float32_no_autocast',tf32=False,seed=1234,
        prompt_instruction=None,normalization='native_lowercase_ASCII_then_exact_space_answer_colon_space',
        audio_positions=list(range(1,51)),readout='last_valid_prompt_query_predicting_first_label_no_teacher_forcing',
        use_cache=False,generation=False,attention='sdpa_explicit_4d_additive_causal_all_heads',
        knockout='target_query_source_key_pre_softmax_negative_infinity',scoring='valid_bare_lowercase_single_label_renormalized')
    if report['model']!='full_s2' or report['task']!='mmar' or report['status'] not in ('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE'):
        raise ValueError('successful prior Full/MMAR analysis required')
    if old.get('prompt_instruction') is not None:
        raise ValueError('Full prompt contains an extra answer-letter instruction; native answer:-only results require a matching native Full run')
    if any(old.get(k)!=v for k,v in required.items()):raise ValueError('prior Full protocol differs')
    for k in ('metadata_sha256','evaluation_sha256'):
        if report['input_audit']['official'][k]!=manifest['audit']['official'][k]:raise ValueError('prior Full metadata/scorer differs: '+k)
    mapping=inputs.read(folder/'row_map.json');records=manifest['records']
    if len(mapping)!=len(records):raise ValueError('prior Full cohort count differs')
    for a,b in zip(mapping,records):
        if (a['index']!=b['index'] or a['id']!=b['id'] or a['group']!=b['group']
                or inputs.paths.canonical(a['audio_path'])!=inputs.paths.canonical(b['audio']['path'])):
            raise ValueError('prior Full paired IDs/order/category/audio path differs')
    conditions=['baseline']+[f'{p}_L{i:02d}' for p in config.PATHS for i in range(1,33)]
    values=[[None]*65 for _ in records]
    with (folder/'paired_probabilities.jsonl').open(encoding='utf-8') as stream:
        count=0
        for j,line in enumerate(stream):
            i,c=divmod(j,65);v=json.loads(line)
            if (i>=len(records) or not line.endswith('\n') or v['index']!=i or v['id']!=records[i]['id'] or v['condition']!=conditions[c]):
                raise ValueError('prior Full raw order/coverage differs')
            from samsone356m_attention_knockout.metrics import validate
            validate(v['decision'],records[i]);values[i][c]=v['decision'];count+=1
    if count!=len(records)*65:raise ValueError('prior Full missing conditions')
    if abs(100*np.mean([v[0]['correct'] for v in values])-report['baseline']['accuracy_percent'])>1e-10:
        raise ValueError('prior Full baseline differs from exported raw')
    return report,values


def compare(a):
    import numpy as np
    if a.full_analysis_dir is None:raise ValueError('--full-analysis-dir required for optional CPU comparison')
    binding,manifest,loop,_=results.collect(a.output_dir);old,full=load_full(a.full_analysis_dir,manifest)
    loops=binding['conditions'];report=dict(status='PASS_NUMERIC',rows=len(loop),prior_full_experiment_sha256=old['experiment_sha256'],
        loop_experiment_sha256=common.sha(binding),width=9,
        limitation='Prior analysis-only exports validate declared Full identity/protocol and raw consistency; checkpoint bytes and original token IDs are not present for independent re-audit.')
    groups={name:[] for name in ('both_correct','loop_only','full_only','both_wrong')}
    for i,(l,f) in enumerate(zip(loop,full)):
        x,y=l[0]['correct'],f[0]['correct'];name=('both_correct' if y else 'loop_only') if x else ('full_only' if y else 'both_wrong')
        groups[name].append(i)
    report['baseline_groups']={k:len(v) for k,v in groups.items()}
    delta=np.array([100*(int(l[0]['correct'])-int(f[0]['correct'])) for l,f in zip(loop,full)])[:,None]
    report['baseline_loop_minus_full_accuracy_pp']=dict(mean=float(delta.mean()),**metrics.bootstrap(delta,a.bootstrap_repeats))
    report['loop_condition_baseline_groups']={c['id']:{name:dict(rows=len(ids),
        accuracy_change_pp=float(np.mean([100*(int(loop[i][j]['correct'])-int(loop[i][0]['correct'])) for i in ids])) if ids else None,
        gold_probability_change_pp=float(np.mean([100*(loop[i][j]['gold_probability']-loop[i][0]['gold_probability']) for i in ids])) if ids else None)
        for name,ids in groups.items()} for j,c in enumerate(loops[1:],1)}
    folder=a.output_dir/'comparison'/f'analysis_b{a.bootstrap_repeats}_seed1234'
    with storage.output_lock(folder):
        storage.claim_output(folder,dict(loop=common.sha(binding),full=old['experiment_sha256'],repeats=a.bootstrap_repeats))
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from .plot import stage_axes
            fig,axes=plt.subplots(2,2,figsize=(15,8),layout='constrained')
            for row,path in enumerate(config.PATHS):
                for col,(model,data,count) in enumerate((('Full',full,32),('Loop',loop,56))):
                    ax=axes[row,col]
                    indices=[j for j,c in enumerate(loops) if c['kind']=='window' and c['path']==path] if model=='Loop' else list(range(1+config.PATHS.index(path)*32,33+config.PATHS.index(path)*32))
                    matrix=np.array([[100*(int(v[j]['correct'])-int(v[0]['correct'])) for j in indices] for v in data]);ci=metrics.bootstrap(matrix,a.bootstrap_repeats)
                    x=np.arange(1,count+1);ax.plot(x,matrix.mean(0),color='#307993');ax.fill_between(x,ci['low'],ci['high'],alpha=.18,color='#307993')
                    if model=='Loop':stage_axes(ax,labels=True)
                    else:ax.set_xlim(.5,32.5)
                    ax.axhline(0,color='black',lw=.7);ax.set_title(model+' / '+path,pad=27 if model=='Loop' else 8)
                    ax.set_xlabel('Logical window center' if model=='Loop' else 'Physical window center');ax.set_ylabel('KO − own baseline accuracy (pp)')
                lo=min(ax.get_ylim()[0] for ax in axes[row]);hi=max(ax.get_ylim()[1] for ax in axes[row])
                for ax in axes[row]:ax.set_ylim(lo,hi)
            fig.suptitle('MMAR paired cohort / k9 / Full32 and Loop56 use separate execution axes',fontsize=13)
            files=[]
            for ext in ('png','svg'):
                p=folder/('mmar_full32_loop56_k9.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');files.append(str(p))
            plt.close(fig);report.update(status='PASS',plots=files)
        except ImportError as exc:report.update(status='PASS_NUMERIC_PLOTS_UNAVAILABLE',plot_error=repr(exc))
        common.write_json(folder/'comparison_report.json',report)
    return report


def main(argv=None):
    a=arguments.parse(argv);report=compare(a);print(json.dumps(report));return 0 if report['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
