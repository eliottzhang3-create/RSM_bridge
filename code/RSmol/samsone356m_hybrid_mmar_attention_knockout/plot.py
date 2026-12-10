"""Accuracy/probability/coverage; double-attention blocks and suffix zero edges explicit."""
from pathlib import Path
from . import config


def render(directory,summary):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ImportError as exc:return dict(status='UNAVAILABLE',error=repr(exc),action='Rerun CPU analyze in an existing Matplotlib environment')
    directory=Path(directory);p=summary['protocol'];rows=summary['conditions'];x=[r['center'] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(14,12),gridspec_kw={'height_ratios':[1,1,1.4]},layout='constrained')
    colors=('#e8eef4','#e4f1e9','#fff2d8','#f0e7f5')
    for ax,key,lo,hi,label in ((axes[0],'accuracy_change_pp','accuracy_ci_low','accuracy_ci_high','KO - baseline accuracy (pp)'),
                             (axes[1],'mean_delta_pp','ci_low','ci_high','KO - baseline gold probability (pp)')):
        for (name,a,b),color in zip(config.STAGES,colors):
            ax.axvspan(a-.5,b+.5,color=color,alpha=.6,zorder=-10)
            if ax is axes[0]:ax.text((a+b)/2,1.02,f'{name} [{a}-{b}]',ha='center',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.plot(x,[r[key] for r in rows],color='#226884')
        ax.fill_between(x,[r[lo] for r in rows],[r[hi] for r in rows],color='#226884',alpha=.16)
        cross=[r for r in rows if r['crossed_stage_boundaries']]
        ax.scatter([r['center'] for r in cross],[r[key] for r in cross],facecolors='none',edgecolors='#a13b39',s=25)
        for b in (17,28,39):ax.axvline(b+.5,color='#a13b39',ls='--',lw=.8)
        ax.axhline(0,color='black',lw=.7);ax.set_xlim(.5,43.5);ax.set_xticks((1,10,17,28,39,43));ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    coverage=np.zeros((43,43))
    for j,c in enumerate(rows):
        for i in c['layers']:coverage[i-1,j]=2 if i in config.DOUBLED else 1
    ax=axes[2];ax.imshow(coverage,origin='lower',extent=(.5,43.5,.5,43.5),aspect='auto',interpolation='nearest',
        cmap=ListedColormap(('white','#8eafbf','#d79d5b')),vmin=0,vmax=2)
    for i in config.DOUBLED:ax.plot(43.95,i,marker='s',ms=3,color='#b87829',clip_on=False)
    for b in (17,28,39):
        ax.axvline(b+.5,color='#a13b39',ls='--',lw=.7);ax.axhline(b+.5,color='#a13b39',ls='--',lw=.7)
    ax.set_xlabel('Logical block center (1-43; endpoints clipped)');ax.set_ylabel('Selected logical block')
    ax.set_title('Exact window coverage; orange = both attention passes selected; right ticks = all doubled blocks',fontsize=10)
    ax.legend(handles=[Patch(color='#8eafbf',label='one attention'),Patch(color='#d79d5b',label='main + inner attention')],fontsize=8)
    path=p['path'];width=p['width']
    suffix='; answer-only inner has zero Options-query edges' if path=='audio_to_options' else ''
    fig.suptitle(f'MMAR / Hybrid step8526 / {path} / k={width} / N={summary["baseline"]["rows"]}\n'
        '43 logical blocks / 69 attention calls; reentry 28->29; recombine 39->40'+suffix+'\nPointwise 95% paired CI',fontsize=12)
    files=[]
    for ext in ('png','svg'):
        output=directory/f'mmar_hybrid_{path}_k{width}.{ext}';fig.savefig(output,dpi=170,bbox_inches='tight');files.append(str(output))
    plt.close(fig)
    return dict(status='PASS',files=files,doubled_logical_layers=list(config.DOUBLED),reentry_after=28,recombine_after=39)
