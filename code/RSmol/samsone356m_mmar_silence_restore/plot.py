"""Seven groups of scientific PNG/SVG figures; all selected denominators explicit."""
import numpy as np
from . import config


def plot(folder,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    out=[];ci=s['selected_intervals'];n=s['selected']
    def save(fig,name):
        for ext in ('png','svg'):
            path=folder/(name+'.'+ext);fig.savefig(path,dpi=170,bbox_inches='tight');out.append(path.name)
        plt.close(fig)
    def points(ax,keys,labels,scale=1):
        for i,key in enumerate(keys):
            v=ci[key]
            if v['mean'] is not None:
                ax.scatter(i,v['mean']*scale,color='C0',zorder=3)
                if v['ci95']:ax.vlines(i,*[x*scale for x in v['ci95']],color='C0')
        ax.set_xticks(range(len(labels)),labels,rotation=22,ha='right');ax.grid(axis='y',alpha=.2)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,field,title,scale in zip(axes,['correct','gold_probability','nll_conditional'],['Accuracy (%)','Gold probability (%)','Conditional NLL (nats)'],[100,100,1]):
        for mode in ('normal','silent'):
            values=[s['full_intervals'][f'full/{mode}_{e}/{field}']['mean']*scale for e in config.EXITS]
            ax.plot([1,2,3],values,marker='o',label=mode)
        ax.set_xticks([1,2,3],config.EXITS);ax.set_title(title);ax.grid(alpha=.2)
    axes[-1].legend();fig.suptitle(f'MMAR {s["rows"]} screening | normal T3 correct, silent T3 wrong: {n} selected');save(fig,'screening_baselines')
    if not n:return out
    arms=['R1','R2','R3','R_tail'];labels=['start pass 1','start pass 2','start pass 3','tail only']
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    points(axes[0],[f'mean/{c}_T3/correct' for c in arms],labels,100);axes[0].set_title('T3 recovery (%)');axes[0].set_ylim(-1,101)
    points(axes[1],[f'delta_silent/{c}_T3/gold_probability' for c in arms],labels,100);axes[1].set_title('T3 gold probability change (pp)');axes[1].axhline(0,color='black',lw=.8)
    points(axes[2],[f'delta_silent/{c}_T3/nll_conditional' for c in arms],labels);axes[2].set_title('T3 conditional NLL change');axes[2].axhline(0,color='black',lw=.8)
    fig.suptitle(f'Fixed selected cohort n={n} | paired pointwise 95% CIs');save(fig,'recovery_by_entry')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,genuine in zip(axes,[False,True]):
        matrix=np.full((4,3),np.nan)
        for i,c in enumerate(config.conditions()):
            for e in c['exits']:
                v=s['recovery'][c['id']][e];value=v['genuine_repair_rate'] if genuine else v['fixed_cohort_accuracy'];j=int(e[1:])-1
                if value is not None:matrix[i,j]=100*value
        im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=100,cmap='YlGnBu',aspect='auto');fig.colorbar(im,ax=ax,label='%')
        for i,c in enumerate(config.conditions()):
            for e in c['exits']:
                v=s['recovery'][c['id']][e];j=int(e[1:])-1;den=v['genuine_repair_denominator'] if genuine else n
                num=v['wrong_to_correct'] if genuine else v['patched_correct']
                ax.text(j,i,f'{num}/{den}\n{matrix[i,j]:.1f}%' if den else 'undefined\nn=0',ha='center',va='center',color='white' if matrix[i,j]>65 else 'black',fontsize=9)
        ax.set_xticks(range(3),config.EXITS);ax.set_yticks(range(4),labels)
        ax.set_title('Same-exit silent-wrong repair' if genuine else 'Fixed selected-cohort accuracy')
    save(fig,'exit_recovery')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    points(axes[0],[f'mean/{key}/correct' for key in ('R1_T1','R2_T2','R3_T3')],['R1 / T1','R2 / T2','R3 / T3'],100)
    points(axes[1],[f'mean/{key}/correct' for key in ('R1_T2','R2_T3')],['R1 / T2','R2 / T3'],100)
    for ax,title in zip(axes,['One core pass after restoration','Two core passes after restoration']):ax.set_title(title);ax.set_ylabel('Fixed-cohort accuracy (%)');ax.set_ylim(-1,101)
    fig.suptitle('Equal remaining computation view | different entrance depths remain');save(fig,'equal_post_restore_compute')
    keys=['R1_T1_to_T2','R1_T2_to_T3','R2_T2_to_T3'];fields=['correct_to_correct','correct_to_wrong','wrong_to_correct','wrong_to_wrong']
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key in zip(axes,keys):
        v=s['transitions'][key];ax.bar(range(4),[v[f] for f in fields],color=['C2','C3','C0','C7']);ax.set_xticks(range(4),['C to C','C to W','W to C','W to W'],rotation=25)
        ax.set_title(key.replace('_',' '));ax.set_ylabel('Questions');ax.set_ylim(bottom=0)
    fig.suptitle('Post-restoration retention and delayed correctness');save(fig,'recovery_retention')
    names=[c['id']+'_'+e for c in config.conditions() for e in c['exits']]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,region,field,title in zip(axes,['options','options','answer_readout'],['relative_delta_to_silent','normal_distance_over_silent_normal_gap','relative_delta_to_silent'],
            ['Options change / silent norm','Options distance to normal / baseline gap','Answer-readout change / silent norm']):
        points(ax,[f'state/{key}/{region}/{field}' for key in names],names);ax.set_title(title)
        ax.set_ylim(bottom=0);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    fig.suptitle('Post-gate states before the real coda | sensitivity is not proof of mediation');save(fig,'state_changes')
    categories=list(s['categories']['R1']);matrix=np.array([[s['categories'][c][g]['fixed_cohort_accuracy'] for g in categories] for c in arms],dtype=float)*100
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=100,cmap='YlGnBu',aspect='auto');fig.colorbar(im,ax=ax,label='T3 recovery (%)')
    for i,c in enumerate(arms):
        for j,g in enumerate(categories):
            v=s['categories'][c][g];ax.text(j,i,f'{v["patched_correct"]}/{v["n"]}',ha='center',va='center',color='white' if matrix[i,j]>65 else 'black')
    ax.set_yticks(range(4),labels);ax.set_xticks(range(len(categories)),categories,rotation=15,ha='right');ax.set_title('Selected MMAR categories | descriptive');save(fig,'category_recovery')
    return out
