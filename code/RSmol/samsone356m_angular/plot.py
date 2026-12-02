"""CPU-only scientific PNG/SVG exports; preserve numerical outputs if unavailable."""
import csv
from pathlib import Path
from . import config, storage


def render(directory):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        return dict(status='UNAVAILABLE',error=repr(exc),action='Numeric results retained; rerun plot in an existing matplotlib environment.')
    directory=Path(directory);plots=directory/'plots';plots.mkdir(exist_ok=True)
    rows=list(csv.DictReader((directory/'curves.csv').open(encoding='utf-8-sig')))
    bounds=storage.read_json(directory/'boundaries.json');files=[]
    palette=['#176f9d','#b56339','#387d66','#8663a5']
    groups=[g for g in bounds if g not in ('correct_only_secondary','incorrect_only_secondary')]
    def group_label(g):return g.replace('_',' ')
    def subset(g,n=1):return [r for r in rows if r['group']==g and int(r['span'])==n]
    def save(name,fig):
        fig.tight_layout()
        for extension in ('png','svg'):
            path=plots/f'{name}.{extension}';fig.savefig(path,dpi=170,bbox_inches='tight');files.append(str(path))
        plt.close(fig)
    def axis(ax):
        ax.set_xlabel('Original physical layer j: distance h[j-1] to h[j]')
        ax.set_xlim(.5,config.LAYERS+.5);ax.set_xticks([1,5,10,15,20,25,32])
        ax.set_ylabel('Mean angular distance / pi');ax.grid(alpha=.2)
    fig,ax=plt.subplots(figsize=(11,4.6));a=subset('all');x=np.arange(1,config.LAYERS+1);y=[float(r['mean']) for r in a]
    ax.plot(x,y,'o-',ms=3,color=palette[0],label='All questions, mean')
    ax.fill_between(x,[float(r['ci_low']) for r in a],[float(r['ci_high']) for r in a],alpha=.18,color=palette[0],label='Question bootstrap 95% CI')
    r=bounds['all']['primary'].get('ranges')
    if r and r['status']=='CANDIDATE':
        ax.axvline(r['encoder_end']+.5,ls='--',color=palette[1],label='Encoder candidate boundary')
        ax.axvline(r['decoder'][0]-.5,ls='--',color=palette[2],label='Decoder candidate boundary')
        ax.axvspan(r['core'][0]-.5,r['core'][1]+.5,color=palette[2],alpha=.08)
    axis(ax);ax.legend(fontsize=8);ax.set_title('Last input token: adjacent raw boundary angles (n=1)');save('adjacent_all',fig)
    fig,ax=plt.subplots(figsize=(11,4.6))
    for i,g in enumerate(groups[1:]):
        a=subset(g);ax.plot(x,[float(r['mean']) for r in a],color=palette[i%4],label=f'{group_label(g)} (n={bounds[g]["n"]})')
        ax.fill_between(x,[float(r['ci_low']) for r in a],[float(r['ci_high']) for r in a],color=palette[i%4],alpha=.10)
    axis(ax);ax.legend(fontsize=8);ax.set_title('Original dataset groups; same question weighting');save('adjacent_groups',fig)
    fig,ax=plt.subplots(figsize=(11,4.6))
    for i,n in enumerate((1,3,4,5,6,8,10,12,15,16)):
        a=subset('all',n);ax.plot([int(r['physical_layer_first']) for r in a],[float(r['mean']) for r in a],label=f'span n={n}',lw=1.4)
    ax.set_xlabel('First crossed physical layer l+1');ax.set_ylabel('Mean d(h[l], h[l+n]) / pi');ax.set_title('Cross-layer spans from the SAME clean forward');ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8);save('span_curves',fig)
    matrix_rows=list(csv.DictReader((directory/'mean_distance_matrix.csv').open(encoding='utf-8-sig')))
    fig,axs=plt.subplots(1,len(groups),figsize=(4*len(groups),4),squeeze=False)
    for ax,g in zip(axs[0],groups):
        a=[float(r['mean_angle']) for r in matrix_rows if r['group']==g]
        im=ax.imshow(np.array(a).reshape(config.BOUNDARIES,config.BOUNDARIES),origin='lower',vmin=0,vmax=max(.01,max(float(r['mean_angle']) for r in matrix_rows)),cmap='viridis')
        ax.set_title(group_label(g),fontsize=10);ax.set_xlabel('State boundary b');ax.set_ylabel('State boundary a');ax.set_xticks([0,8,16,24,32]);ax.set_yticks([0,8,16,24,32])
        fig.colorbar(im,ax=ax,shrink=.8)
    save('boundary_distance_matrix',fig)
    fig,axs=plt.subplots(2,2,figsize=(11,7))
    main=bounds['all']['primary']
    for column,key in enumerate(('encoder','decoder')):
        value=main.get(key);ax=axs[0,column];ax2=axs[1,column]
        if value is None:
            ax.text(.1,.5,'No encoder knee; decoder not attempted',transform=ax.transAxes);ax2.axis('off');continue
        xx=value['x'];ax.plot(xx,value['raw'],'o-',ms=3,label='Raw mean');ax.plot(xx,value.get('fitted',value['raw']),'--',label='Degree-2 fit')
        if value['knee'] is not None:ax.axvline(value['knee'],ls=':',color=palette[1],label='Returned knee')
        ax.set_title(f'{key}: {value["status"]}',fontsize=9);ax.legend(fontsize=8);ax.grid(alpha=.2)
        if 'difference' in value:
            ax2.plot(value['x_normalized'],value['difference'],label='kneed transformed difference')
            ids=value['maxima_indices'];ax2.scatter(np.array(value['x_normalized'])[ids],value['thresholds'],s=18,label='Thresholds')
        ax2.legend(fontsize=8);ax2.grid(alpha=.2);ax2.set_xlabel('Normalized depth coordinate')
        ax.set_xlabel('Physical update layer' if key=='encoder' else 'Distance from end: 1=L32, 2=L31, ...')
    save('kneedle_diagnostics',fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,key in zip(axs,('encoder_end','decoder_length','core_length')):
        freqs=bounds['all']['stability']['frequencies'][key]
        labels=sorted(freqs,key=lambda k:999 if k=='None' else int(k));ax.bar(labels,[freqs[k]['fraction'] for k in labels],color=palette[0])
        ax.set_title(key.replace('_',' '));ax.set_ylabel('Fraction of ALL bootstrap repeats');ax.set_xlabel('None includes failed detection');ax.grid(axis='y',alpha=.2)
    save('bootstrap_boundaries',fig)
    norm_rows=list(csv.DictReader((directory/'norms.csv').open(encoding='utf-8-sig')))
    a=[r for r in norm_rows if r['group']=='all'];fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].plot(range(config.BOUNDARIES),[float(r['mean_norm']) for r in a]);axs[0].set_xlabel('State boundary b');axs[0].set_ylabel('Mean L2 norm')
    axs[1].plot(range(1,config.LAYERS+1),[float(r['relative_update_into_next_layer_mean']) for r in a[:-1]])
    axs[1].set_xlabel('Physical update layer');axs[1].set_ylabel('Mean ||h[j]-h[j-1]|| / ||h[j-1]||')
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle('Auxiliary magnitude diagnostics (not the ETD primary metric)');save('norm_and_relative_update',fig)
    fig,ax=plt.subplots(figsize=(11,4.6))
    for g in ('correct_only_secondary','incorrect_only_secondary'):
        if g not in bounds:continue
        a=subset(g);ax.plot(x,[float(r['mean']) for r in a],label=f'{g} n={bounds[g]["n"]}')
    axis(ax);ax.legend(fontsize=8);ax.set_title('Secondary conditional view; NOT used to select primary cohort');save('correct_incorrect_secondary',fig)
    return dict(status='PASS',files=files,interpretation='Knees are exploratory stage-boundary candidates, not verified fusion boundaries or optimal recurrent cores.')


def main(argv=None):
    from .arguments import parse
    a=parse(argv)
    if a.check_args:print(str(a.analysis_dir));return 0
    report=render(a.analysis_dir)
    print(__import__('json').dumps(report));return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
