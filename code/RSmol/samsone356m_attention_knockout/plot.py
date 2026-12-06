"""Scientific figures; numeric results remain usable when Matplotlib is absent."""
from pathlib import Path
from . import config


def render(directory,task,width,models,training=None):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:return dict(status='UNAVAILABLE',error=repr(exc),action='Rerun CPU analyze/compare with existing Matplotlib; no GPU needed.')
    directory=Path(directory);files=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):
            path=directory/(name+'.'+ext);fig.savefig(path,dpi=180,bbox_inches='tight');files.append(str(path))
        plt.close(fig)
    colors={'original':'#276a9b','full_s2':'#b35824'}
    fig,ax=plt.subplots(figsize=(12,5.8))
    for model,report in models.items():
        for path,style in zip(config.PATHS,('-','--')):
            rows=[r for r in report['conditions'] if r['path']==path]
            x=[r['center'] for r in rows];y=[r['mean_delta_pp'] for r in rows]
            label=('Original' if model=='original' else 'FT')+': '+path.replace('_',' ')
            ax.plot(x,y,ls=style,color=colors[model],label=label)
            ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=colors[model],alpha=.1)
    count=next(iter(models.values()))['baseline']['rows']
    title='MMAR: valid GT-to-option mapping' if task=='mmar' else 'Fixed ReasonAQA5000: MCQ with valid GT (yes/no excluded)'
    ax.set_title(f'{title}; N={count}; k={width}; native32 FP32')
    ax.axhline(0,color='black',lw=.7);ax.set_xlim(1,32);ax.set_xticks([1,4,8,12,16,20,24,28,32])
    ax.set_xlabel('Window center layer (1-based; window clipped at L1/L32)')
    ax.set_ylabel('KO - baseline correct-label probability (pp)');ax.grid(alpha=.2);ax.legend(fontsize=9)
    save(fig,f'{task}_attention_knockout_k{width}')
    if training is not None:
        fig,ax=plt.subplots(figsize=(12,5))
        for path,color in zip(config.PATHS,('#276a9b','#b35824')):
            rows=[r for r in training['conditions'] if r['path']==path]
            x=[r['center'] for r in rows];ax.plot(x,[r['mean_delta_pp'] for r in rows],color=color,label=path)
            ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.12)
        ax.axhline(0,color='black',lw=.7);ax.set_xlim(1,32);ax.set_xlabel('Window center layer')
        ax.set_ylabel('FT intervention effect - Original effect (pp)');ax.set_title(title+'; paired training effect')
        ax.legend();ax.grid(alpha=.2);save(fig,f'{task}_training_effect_k{width}')
    groups=sorted({g for model in models.values() for r in model['conditions'] for g in r['groups']})
    fig,axes=plt.subplots(len(groups),1,figsize=(11,3.3*len(groups)),squeeze=False,sharex=True)
    for group,ax in zip(groups,axes[:,0]):
        for name,report in models.items():
            for path,style in zip(config.PATHS,('-','--')):
                rows=[r for r in report['conditions'] if r['path']==path]
                ax.plot([r['center'] for r in rows],[r['groups'][group]['mean_delta_pp'] for r in rows],
                        color=colors[name],ls=style,label=name+': '+path)
        ax.axhline(0,color='black',lw=.6);ax.set_title(group);ax.set_ylabel('KO - baseline (pp)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);axes[-1,0].set_xlabel('Window center layer');save(fig,f'{task}_groups_k{width}')
    return dict(status='PASS',files=files)
