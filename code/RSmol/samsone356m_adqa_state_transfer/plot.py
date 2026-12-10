"""Separate position-region curves; physical-layer alignment and actual donor execution coordinates."""
from . import config


def plot(folder,table,pairs,n,full_p):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files=[];colors={1:'#666666',2:'#1f77b4',3:'#d95f02'}
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):
            path=folder/(name+'.'+ext);fig.savefig(path,dpi=170,bbox_inches='tight');files.append(path.name)
        plt.close(fig)
    for region in config.REGIONS:
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
        for t in (1,2,3):
            rows=[r for r in table if r['region']==region and r['donor_pass']==t];x=[r['physical_layer'] for r in rows]
            for ax,m in zip(axes,('correct','gold_probability')):
                ax.plot(x,[100*r[m] for r in rows],'-o',color=colors[t],label=f'Loop pass {t} -> Full')
                ax.fill_between(x,[100*r[m+'_lo'] for r in rows],[100*r[m+'_hi'] for r in rows],color=colors[t],alpha=.13)
        axes[0].axhline(100,color='black',ls='--',label='Clean Full (selected cohort)')
        axes[1].axhline(100*full_p,color='black',ls='--',label='Clean Full mean')
        axes[0].set_ylabel('Retained accuracy (%)');axes[0].set_ylim(0,103)
        axes[1].set_ylabel('Gold letter probability (%)');axes[1].set_ylim(0,103)
        for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0].set_title(f'ADQA Full-correct N={n} | replace {region} post-block states')
        axes[1].set_xlabel('Recipient / donor physical layer (pass2 logical +12, pass3 +24; L25 pre-gate)')
        axes[1].set_xticks(config.LAYERS);save(fig,'transfer_'+region)
    fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True)
    for j,region in enumerate(config.REGIONS):
        for t in (2,3):
            rows=[r for r in pairs if r['region']==region and r['comparison']==f'pass{t}_minus_pass1'];x=[r['physical_layer'] for r in rows]
            for ax,m in zip(axes[:,j],('correct','gold_probability')):
                y=np.array([100*r[m+'_delta'] for r in rows]);lo=np.array([100*r[m+'_lo'] for r in rows]);hi=np.array([100*r[m+'_hi'] for r in rows])
                ax.plot(x,y,'-o',color=colors[t],label=f'pass{t} - pass1');ax.fill_between(x,lo,hi,color=colors[t],alpha=.14)
        axes[0,j].set_title(region)
        for ax in axes[:,j]:ax.axhline(0,color='black',ls='--');ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[1,j].set_xlabel('Physical layer');axes[1,j].set_xticks([14,17,20,23,25])
    axes[0,0].set_ylabel('Paired accuracy difference (pp)');axes[1,0].set_ylabel('Paired gold probability difference (pp)')
    fig.suptitle(f'All Full-correct questions N={n}; pointwise paired 95% CI; positive = later pass better')
    save(fig,'paired_vs_pass1')
    return files
