"""Separate pathways, five stages, gate lines and exact 56x56 window coverage."""
from pathlib import Path
from . import config

COLORS=('#e8eef4','#e4f1e9','#fff2d8','#f5e5ee','#e9e5f3')


def stage_axes(ax,labels=False):
    for (name,a,b),color in zip(config.STAGES,COLORS):
        ax.axvspan(a-.5,b+.5,color=color,alpha=.6,zorder=-10)
        if labels:ax.text((a+b)/2,1.025,f'{name} [{a}–{b}]',ha='center',va='bottom',fontsize=9,transform=ax.get_xaxis_transform())
    for b in (13,25,37,49):ax.axvline(b+.5,color='#ba4a46' if b in config.GATES else '#777777',ls='--',lw=.9)
    ax.set_xlim(.5,56.5);ax.set_xticks((1,13,25,37,49,56));ax.grid(axis='y',alpha=.2)


def render(directory,summary):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        import numpy as np
    except ImportError as exc:return dict(status='UNAVAILABLE',error=repr(exc),action='Rerun CPU analyze in existing Matplotlib environment')
    directory=Path(directory);files=[]
    def save(fig,name):
        for ext in ('png','svg'):
            p=directory/(name+'.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');files.append(str(p))
        plt.close(fig)
    for path in config.PATHS:
        rows=[r for r in summary['conditions'] if r['path']==path and r['kind']=='window'];x=np.array([r['center'] for r in rows])
        fig,axes=plt.subplots(3,1,figsize=(14,11),gridspec_kw={'height_ratios':[1,1,1.25]},layout='constrained')
        for ax,key,lo,hi,title in ((axes[0],'accuracy_change_pp','accuracy_ci_low','accuracy_ci_high','Δ accuracy (pp)'),
                                  (axes[1],'mean_delta_pp','ci_low','ci_high','Δ correct-label probability (pp)')):
            stage_axes(ax,labels=ax is axes[0]);ax.plot(x,[r[key] for r in rows],color='#236c88',lw=1.8)
            ax.fill_between(x,[r[lo] for r in rows],[r[hi] for r in rows],color='#236c88',alpha=.16)
            crossed=[r for r in rows if r['crossed_stage_boundaries']]
            ax.scatter([r['center'] for r in crossed],[r[key] for r in crossed],s=22,facecolors='none',edgecolors='#9d3939',zorder=5,
                label='window crosses a stage boundary')
            ax.axhline(0,color='black',lw=.8);ax.set_ylabel(title);ax.legend(fontsize=8)
        coverage=np.zeros((56,56))
        for j,r in enumerate(rows):
            for layer in r['layers']:coverage[layer-1,j]=2 if r['crossed_gate_boundaries'] else 1
        ax=axes[2];ax.imshow(coverage,origin='lower',extent=(.5,56.5,.5,56.5),aspect='auto',interpolation='nearest',
            cmap=ListedColormap(('white','#79a2b4','#c87d79')),vmin=0,vmax=2)
        for b in (13,25,37,49):
            ax.axvline(b+.5,color='#b24540' if b in config.GATES else '#777',ls='--',lw=.8)
            ax.axhline(b+.5,color='#b24540' if b in config.GATES else '#777',ls='--',lw=.8)
        ax.set_xticks((1,13,25,37,49,56));ax.set_yticks((1,13,25,37,49,56));ax.set_xlabel('Logical window center (1–56)')
        ax.set_ylabel('Actually knocked-out logical layer');ax.set_title('Exact k=9 coverage; end windows clipped only at L1/L56',fontsize=10)
        ax.legend(handles=[Patch(color='#79a2b4',label='selected layer'),Patch(color='#c87d79',label='window crosses gate boundary')],fontsize=8,loc='upper left')
        fig.suptitle(f'MMAR / Loop / {path} / N={summary["baseline"]["rows"]} / k=9\n'
            'Red dashed: G1 after 25, G2 after 37, G3 after 49; pointwise 95% paired CI',fontsize=13)
        save(fig,'mmar_loop_'+path+'_k9')
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for i,path in enumerate(config.PATHS):
        for j,(key,label) in enumerate((('accuracy_change_pp','Δ accuracy (pp)'),('mean_delta_pp','Δ correct probability (pp)'))):
            ax=axes[i,j]
            for t,color in zip((1,2,3),('#2b6b8b','#ab7027','#854573')):
                rows=[r for r in summary['conditions'] if r['path']==path and r['kind']=='window' and 14+12*(t-1)<=r['center']<=25+12*(t-1)]
                ax.plot([config.SCHEDULE[r['center']-1] for r in rows],[r[key] for r in rows],color=color,label=f'center in pass {t}')
                cross=[r for r in rows if r['crossed_stage_boundaries']]
                ax.scatter([config.SCHEDULE[r['center']-1] for r in cross],[r[key] for r in cross],facecolors='none',edgecolors=color,s=25)
            ax.axhline(0,color='black',lw=.7);ax.set_title(path);ax.set_xlabel('Physical layer of window center');ax.set_ylabel(label)
            ax.set_xticks(range(14,26));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Core centers aligned across passes; k9 windows may extend outside their center pass\nHollow markers = cross-stage windows; this is not a pass-isolated intervention',fontsize=12)
    save(fig,'mmar_loop_core_centers_k9')
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for i,path in enumerate(config.PATHS):
        rows=[r for r in summary['conditions'] if r['path']==path and r['kind']=='pass_set']
        labels=['+'.join(map(str,r['passes'])) for r in rows];x=np.arange(7)
        for j,(key,lo,hi,title) in enumerate((('accuracy_change_pp','accuracy_ci_low','accuracy_ci_high','Δ accuracy (pp)'),
                                           ('mean_delta_pp','ci_low','ci_high','Δ correct probability (pp)'))):
            ax=axes[i,j];ax.bar(x,[r[key] for r in rows],color='#3f7d92',alpha=.8)
            ax.vlines(x,[r[lo] for r in rows],[r[hi] for r in rows],color='black');ax.axhline(0,color='black',lw=.8)
            ax.set_xticks(x,labels);ax.set_xlabel('Whole core passes with this path removed');ax.set_ylabel(title);ax.set_title(path);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Whole-pass combinations (12 / 24 / 36 logical calls); separate from k9 windows',fontsize=12)
    save(fig,'mmar_loop_pass_combinations')
    return dict(status='PASS',files=files,main_paths=2,stage_ranges=config.protocol()['stages'],gate_after=list(config.GATES))
