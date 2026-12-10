"""Two separate first-label KO figures and one category figure, PNG/SVG."""
from pathlib import Path
from . import config


def render(directory,task,width,models):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return dict(status='UNAVAILABLE',error=repr(exc),action='Rerun CPU analyze in an existing Matplotlib environment.')
    report=models['original'];directory=Path(directory);files=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):
            path=directory/(name+'.'+ext);fig.savefig(path,dpi=180,bbox_inches='tight');files.append(str(path))
        plt.close(fig)
    for path,color,title in zip(config.PATHS,('#276a9b','#b35824'),('Options attending to Audio','Answer readout attending to Options')):
        rows=[r for r in report['conditions'] if r['path']==path];fig,ax=plt.subplots(figsize=(10,5))
        x=[r['center'] for r in rows];ax.plot(x,[r['mean_delta_pp'] for r in rows],color=color)
        ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.15)
        ax.axhline(0,color='black',lw=.7);ax.set_xlim(1,28);ax.set_xticks([1,4,8,12,16,20,24,28])
        ax.set_xlabel('Window center layer (1-based; clipped at L1/L28)')
        ax.set_ylabel('KO - baseline correct-label probability (pp)')
        ax.set_title(f'Eureka Instruct / MMAR N={report["baseline"]["rows"]} / BF16 k={width}\n{title}; pointwise 95% paired CI')
        ax.grid(alpha=.2);save(fig,f'mmar_{path}_k{width}')
    groups=list(dict.fromkeys(g for r in report['conditions'] for g in r['groups']))
    fig,axes=plt.subplots(len(groups),1,figsize=(10,3*len(groups)),sharex=True,squeeze=False)
    for group,ax in zip(groups,axes[:,0]):
        for path,color in zip(config.PATHS,('#276a9b','#b35824')):
            rows=[r for r in report['conditions'] if r['path']==path]
            ax.plot([r['center'] for r in rows],[r['groups'][group]['mean_delta_pp'] for r in rows],label=path,color=color)
        ax.axhline(0,color='black',lw=.6);ax.set_title(group);ax.set_ylabel('KO - baseline (pp)');ax.grid(alpha=.2)
    axes[0,0].legend();axes[-1,0].set_xlabel('Window center layer');save(fig,'mmar_groups_k9')
    return dict(status='PASS',files=files)
