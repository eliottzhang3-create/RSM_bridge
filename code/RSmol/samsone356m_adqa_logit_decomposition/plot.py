"""Actual-exit diagnostics, geometry distributions, four corners and symmetric effects."""
from . import config


def plot(folder,summary,pairs):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=[];stats=summary['intervals'];names=list(pairs)
    def save(fig,name):
        fig.tight_layout(rect=(0,0,1,.94))
        for ext in ('png','svg'):
            path=folder/(name+'.'+ext);fig.savefig(path,dpi=160,bbox_inches='tight');output.append(path.name)
        plt.close(fig)
    def values(keys):
        rows=[stats[k] for k in keys]
        return np.array([r['mean'] if r['mean'] is not None else np.nan for r in rows]),np.array([r['ci95'] or [np.nan,np.nan] for r in rows]).T
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax,(field,label,scale) in zip(axes.flat,[('correct','Accuracy (%)',100),('gold_probability','Gold probability (%)',100),
        ('entropy_normalized','Normalized option entropy',1),('nll_conditional','Conditional gold NLL (nats)',1),
        ('nll_full_vocab','Full vocabulary gold NLL (nats)',1),('max_probability','Maximum option probability (%)',100)]):
        y,ci=values([f'{e}/{field}' for e in config.EXITS]);ax.plot(range(1,4),scale*y,'o-');ax.fill_between(range(1,4),scale*ci[0],scale*ci[1],alpha=.18)
        ax.set_title(label);ax.set_xticks([1,2,3],config.EXITS);ax.grid(alpha=.2)
    fig.suptitle('ADQA native / all3000 / same learned weights and real coda / pointwise paired95% CI');save(fig,'exit_trajectories')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for e in config.EXITS:
        mass=summary['exits_summary'][e]['label_mass']['quantiles'];x=list(range(9));axes[0].plot(x,[100*mass[str(q)] for q in (0,.01,.05,.25,.5,.75,.95,.99,1)],'o-',label=e)
    axes[0].set_xticks(range(9),['min','1%','5%','25%','50%','75%','95%','99%','max'],rotation=45);axes[0].set_title('Label mass quantiles (%)');axes[0].legend()
    minimum=min(summary['exits_summary'][e]['label_mass']['quantiles']['0'] for e in config.EXITS)
    axes[0].set_ylim(max(0.,min(99.,100*minimum-.05)),100.05)
    axes[0].ticklabel_format(axis='y',style='plain',useOffset=False)
    for ax,fields,title in ((axes[1],['nll_full_delta','nll_conditional_delta','leakage_delta'],'NLL change = conditional + leakage (nats)'),):
        for field in fields:
            y,ci=values([f'{p}/{field}' for p in names]);ax.plot(range(3),y,'o-',label=field);ax.fill_between(range(3),ci[0],ci[1],alpha=.12)
        ax.set_xticks(range(3),names,rotation=15);ax.axhline(0,color='black',ls='--');ax.set_title(title);ax.legend(fontsize=8)
    for field in ('nll_conditional','nll_full_vocab','leakage_nll'):
        y,_=values([f'{e}/{field}' for e in config.EXITS]);axes[2].plot(range(3),y,'o-',label=field)
    axes[2].set_xticks(range(3),config.EXITS);axes[2].set_title('Actual NLL and leakage (nats)');axes[2].legend(fontsize=8)
    fig.suptitle('Actual full-vocabulary outputs; conditional corners do not define vocabulary leakage');save(fig,'label_mass_and_nll')
    fig,axes=plt.subplots(3,3,figsize=(14,10))
    for col,(field,title) in enumerate((('radius_ratio','Centered radius ratio'),('cosine','Signed centered cosine'),('relative_residual','Orthogonal residual / target norm'))):
        for row,name in enumerate(names):
            x=[r[field] for r in pairs[name] if r[field] is not None]
            axes[row,col].hist(x,bins=40,color='#347c91');axes[row,col].set_title(name+' | '+title);axes[row,col].set_ylabel('Questions')
    fig.suptitle('Per-question option geometry; two-option cosine degeneracy retained; no threshold-based diagnosis');save(fig,'radial_angular_distributions')
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    corner_labels=['ss','ts','st','tt']
    for col,name in enumerate(names):
        for row,metric in enumerate(('entropy_normalized','nll_conditional')):
            y,ci=values([f'{name}/corner/{c}/{metric}' for c in corner_labels]);axes[row,col].plot(range(4),y,'o-');axes[row,col].fill_between(range(4),ci[0],ci[1],alpha=.18)
            axes[row,col].set_xticks(range(4),corner_labels);axes[row,col].set_title(name+' | '+metric);axes[row,col].grid(alpha=.2)
    fig.suptitle('Four corners: first index radius, second direction; ts radius-only, st direction-only');save(fig,'four_corner_metrics')
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    fields=['actual_delta','radius_shapley','direction_shapley','interaction']
    for col,name in enumerate(names):
        for row,metric in enumerate(('entropy_normalized','nll_conditional')):
            y,ci=values([f'{name}/{metric}/{f}' for f in fields]);axes[row,col].bar(range(4),y,color=['#777777','#247c9c','#d77a29','#8a6b9d'])
            # Draw interval endpoints directly: percentile intervals need not contain
            # the sample mean, so do not fabricate nonnegative errorbar magnitudes.
            axes[row,col].vlines(range(4),ci[0],ci[1],color='black');axes[row,col].axhline(0,color='black',lw=.8)
            axes[row,col].set_xticks(range(4),['actual','radius sym','direction sym','interaction'],rotation=20);axes[row,col].set_title(name+' | '+metric)
    fig.suptitle('Symmetric radius + direction = actual; interaction is separate and must not be added again');save(fig,'shapley_effects')
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,name in zip(axes,names):
        selected=[r for r in pairs[name] if r['defined']]
        for group,color in (('projection_amplified_alpha_gt1','#247c9c'),('positive_projection_alpha_le1','#d77a29'),('nonpositive_projection_alpha_le0','#8a6b9d')):
            x=[r for r in selected if r['projection_group']==group]
            ax.scatter([r['radius_ratio'] for r in x],[r['cosine'] for r in x],s=8,alpha=.35,color=color,label=group)
        ax.axhline(0,color='black',ls='--');ax.axvline(1,color='black',ls='--');ax.set_title(name);ax.set_xlabel('Radius ratio');ax.set_ylabel('Signed cosine');ax.legend(fontsize=6)
    fig.suptitle('Projection groups: alpha = radius ratio * cosine; groups are not labels for top1 reversal');save(fig,'projection_groups')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    labels=['correct->wrong','wrong->correct','wrong->other wrong','unchanged']
    for ax,name in zip(axes,names):
        r=pairs[name];counts=[sum(x['outcome']=='correct_to_wrong' for x in r),sum(x['outcome']=='wrong_to_correct' for x in r),
            sum(x['outcome']=='wrong_to_wrong' and x['top1_changed'] for x in r),sum(not x['top1_changed'] for x in r)]
        ax.bar(range(4),counts);ax.set_xticks(range(4),labels,rotation=25);ax.set_title(name);ax.set_ylabel('Questions')
    fig.suptitle('Actual decision changes; positive radius-only scaling cannot change the argmax');save(fig,'decision_transitions')
    return output
