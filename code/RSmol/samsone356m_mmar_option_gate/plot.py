"""MMAR scientific figures, PNG and SVG; units and paired intervals explicit."""
import numpy as np


def plot(folder,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    ids=list(s['conditions']);short=['all 1+2+3','only 1','only 2','only 3','1+2','1+3','2+3'];paths=[]
    colors=plt.get_cmap('tab10')(np.arange(7))
    def save(fig,name):
        for suffix in ('png','svg'):
            p=folder/(name+'.'+suffix);fig.savefig(p,dpi=170,bbox_inches='tight');paths.append(p.name)
        plt.close(fig)
    def estimates(ax,keys,labels,scale=1):
        x=np.arange(len(keys));v=[s['intervals'][k] for k in keys];y=np.array([a['mean'] for a in v])*scale
        lo=np.array([a['ci95'][0] for a in v])*scale;hi=np.array([a['ci95'][1] for a in v])*scale
        # Percentile intervals can exclude the point estimate in small fixtures.
        ax.vlines(x,lo,hi,color='C0');ax.scatter(x,y,color='C0',zorder=3);ax.set_xticks(x,labels,rotation=28,ha='right');ax.grid(axis='y',alpha=.2)
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,(field,title,scale) in zip(axes.flat,[('correct','T3 accuracy (%)',100),('gold_probability','T3 gold probability (%)',100),
            ('nll_conditional','T3 conditional NLL (nats)',1),('nll_full_vocab','T3 full-vocabulary NLL (nats)',1),
            ('entropy_normalized','T3 normalized option entropy',1),('label_mass','T3 label mass (%)',100)]):
        estimates(ax,[f'mean/{cid}/T3/{field}' for cid in ids],short,scale);ax.set_title(title)
        if field=='label_mass':
            ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.set_ylim(0,100)
    fig.suptitle('MMAR | Options gate updates retained | pointwise 95% CIs');save(fig,'final_condition_metrics')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,(field,title,scale) in zip(axes,[('correct','T3 accuracy delta (pp)',100),('gold_probability','T3 gold probability delta (pp)',100),('nll_conditional','T3 conditional NLL delta',1)]):
        estimates(ax,[f'delta/{cid}/T3/{field}' for cid in ids[1:]],short[1:],scale);ax.axhline(0,color='black',lw=.8);ax.set_title(title)
    fig.suptitle('Condition minus normal all-three baseline | question-paired 95% CIs');save(fig,'paired_vs_baseline')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,(field,title,scale) in zip(axes,[('correct','Accuracy (%)',100),('nll_conditional','Conditional NLL (nats)',1),('entropy_normalized','Normalized option entropy',1)]):
        for j,cid in enumerate(ids):
            y=[s['intervals'][f'mean/{cid}/{e}/{field}']['mean']*scale for e in ('T1','T2','T3')]
            ax.plot([1,2,3],y,marker='o',label=short[j],color=colors[j])
        ax.set_xticks([1,2,3],['T1','T2','T3']);ax.set_title(title);ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8);fig.suptitle('Same final-trained real coda at each post-gate exit');save(fig,'exit_trajectories')
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
    for ax,field,title in zip(axes,['raw_options_gate_mean','effective_options_gate_mean','options_relative_update'],
            ['Natural Options gate mean','Effective Options gate mean','Options boundary update / entry norm']):
        matrix=np.array([[s['gate_summary'][cid][str(t)][field]['mean'] for t in (1,2,3)] for cid in ids])
        im=ax.imshow(matrix,aspect='auto',vmin=0,cmap='viridis');fig.colorbar(im,ax=ax,shrink=.7)
        for i in range(7):
            for j in range(3):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white' if matrix[i,j]<matrix.max()*.6 else 'black',fontsize=8)
        ax.set_yticks(range(7),short);ax.set_xticks(range(3),['G1 @25','G2 @37','G3 @49']);ax.set_title(title)
    save(fig,'gate_effective_updates')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');x=np.arange(6)
    repairs=[s['paired_vs_baseline'][c]['T3']['wrong_to_correct'] for c in ids[1:]]
    harms=[s['paired_vs_baseline'][c]['T3']['correct_to_wrong'] for c in ids[1:]]
    ax.bar(x-.18,repairs,.36,label='Wrong to correct');ax.bar(x+.18,harms,.36,label='Correct to wrong')
    ax.set_xticks(x,short[1:]);ax.set_ylabel('Questions');ax.set_ylim(bottom=0);ax.set_title('T3 repairs and harms relative to all-three baseline');ax.legend();save(fig,'repairs_harms')
    fig,axes=plt.subplots(1,3,figsize=(11,4),layout='constrained')
    for ax,field,title,scale in zip(axes,['correct','gold_probability','nll_conditional'],['Accuracy interaction (pp)','Gold probability interaction (pp)','Conditional NLL interaction'],[100,100,1]):
        estimates(ax,[f'late_interaction/{e}/{field}' for e in ('T1','T2','T3')],['T1','T2','T3'],scale)
        ax.axhline(0,color='black',lw=.8);ax.set_title(title)
    fig.suptitle('Late G2/G3 suppression interaction: keep1 - keep13 - keep12 + baseline');save(fig,'late_gate_interaction')
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');categories=list(s['descriptive_groups'][ids[1]])[:4]
    matrix=np.array([[s['intervals'][f'category_delta/{cid}/{g}/correct']['mean']*100 for g in categories] for cid in ids[1:]])
    bound=max(float(np.abs(matrix).max()),.01);im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-bound,vmax=bound);fig.colorbar(im,ax=ax,label='Accuracy delta (pp)')
    for i in range(6):
        for j in range(4):ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center')
    ax.set_xticks(range(4),categories);ax.set_yticks(range(6),short[1:]);ax.set_title('T3 category deltas | descriptive groups, all questions included');save(fig,'category_deltas')
    return paths
