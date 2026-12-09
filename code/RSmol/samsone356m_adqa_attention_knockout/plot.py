"""Separate scientific figure per path, at most two model curves per figure."""
from pathlib import Path
from . import config


TITLES={'question_to_options':'Options attending to Question (Question → Options)',
        'question_to_answer':'Answer attending to Question (Question → Answer)',
        'audio_to_answer':'Answer attending to Audio (Audio → Answer)',
        'audio_to_question':'Question attending to Audio (Audio → Question)'}


def limits(models):
    values=[0.]+[r[k] for report in models.values() for r in report['conditions'] for k in ('ci_low','ci_high','mean_delta_pp')]
    lo,hi=min(values),max(values);padding=max(.05,.07*(hi-lo))
    return lo-padding,hi+padding


def render(directory,task,width,models,training=None,ylim=None):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return dict(status='UNAVAILABLE',error=repr(exc),action='CPU analyze/compare with existing Matplotlib; no GPU needed.')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);files=[];figures=[]
    ylim=ylim or limits(models)
    for path in config.PATHS:
        if not any(any(r['path']==path for r in s['conditions']) for s in models.values()):continue
        fig,ax=plt.subplots(figsize=(10.5,5.3));counts={}
        for model in config.MODELS:
            if model not in models:continue
            report=models[model];rows=[r for r in report['conditions'] if r['path']==path]
            if len(rows)!=32 or [r['center'] for r in rows]!=list(range(1,33)):raise ValueError('plot condition order/coverage differs')
            counts[model]=report['baseline']['rows'];color={'original':'#276a9b','full_s2':'#b35824'}[model]
            x=[r['center'] for r in rows]
            ax.plot(x,[r['mean_delta_pp'] for r in rows],color=color,label=model,lw=1.8)
            ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.16)
        if len(set(counts.values()))!=1:raise ValueError('plot cohorts differ')
        ax.set_title(f'ADQA · {TITLES[path]}\nN={next(iter(counts.values()))}; k={width}; native32 FP32; pointwise 95% paired CI')
        ax.axhline(0,color='black',lw=.7);ax.set_xlim(1,32);ax.set_ylim(*ylim)
        ax.set_xticks([1,4,8,12,16,20,24,28,32]);ax.grid(alpha=.2)
        ax.set_xlabel('Window center layer (1-based; clipped at L1/L32)')
        ax.set_ylabel('KO − baseline correct-label-set probability (pp)');ax.legend();fig.tight_layout()
        for ext in ('png','svg'):
            file=directory/f'adqa_{path}_k{width}.{ext}';fig.savefig(file,dpi=180,bbox_inches='tight');files.append(str(file))
        figures.append(dict(path=path,models=list(counts),curves=len(counts),ylim=list(ylim)))
        plt.close(fig)
    return dict(status='PASS',files=files,figures=figures)
