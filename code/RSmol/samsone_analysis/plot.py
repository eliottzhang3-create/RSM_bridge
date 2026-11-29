"""Optional static scientific plots; numerical results never depend on matplotlib."""
import csv
from pathlib import Path


def render(directory,method):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:return dict(status='UNAVAILABLE',error=repr(exc),action='numeric CSV/NPZ remain complete; rerun plot in an environment with matplotlib')
    import numpy as np
    directory=Path(directory);folder=directory/'plots';folder.mkdir(exist_ok=True);saved=[]
    def save(fig,name):
        fig.tight_layout()
        for suffix in ('png','svg'):
            path=folder/f'{name}.{suffix}';fig.savefig(path,dpi=180);saved.append(str(path))
        plt.close(fig)
    def table(name):
        with (directory/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
    if method=='cka' and (directory/'cka_matrices.npz').exists():
        with np.load(directory/'cka_matrices.npz') as matrices:
            fig,axes=plt.subplots(1,2,figsize=(11,4))
            for name in matrices.files:
                if '_null_' in name:continue
                value=matrices[name]
                f,ax=plt.subplots(figsize=(6,5));im=ax.imshow(value,origin='lower',extent=(.5,30.5,.5,30.5),vmin=-1 if name.endswith('debiased') else 0,vmax=1,cmap='coolwarm')
                ax.set(xlabel='Layer',ylabel='Layer',title=name);f.colorbar(im,ax=ax,label='Linear CKA');save(f,name)
                axes[int(name.endswith('debiased'))].plot(range(1,30),np.diag(value,1),label=name.rsplit('_',1)[0])
            for ax,title in zip(axes,('Standard CKA','Debiased CKA')):ax.set(xlabel='Layer k (pair k, k+1)',ylabel='Adjacent CKA',title=title);ax.legend()
            save(fig,'adjacent_cka')
    elif method in ('ablation','triplet') and (directory/'accuracy.csv').exists():
        rows=table('accuracy.csv');groups=list(dict.fromkeys(r['group'] for r in rows));fig,axes=plt.subplots(2,1,figsize=(12,8))
        for group in groups:
            sub=[r for r in rows if r['group']==group];x=list(range(len(sub)))
            axes[0].plot(x,[100*float(r['accuracy']) for r in sub],marker='.',label=group)
            axes[1].plot(x,[100*float(r['accuracy_delta']) for r in sub],marker='.',label=group)
        labels=[r['condition'] for r in rows if r['group']=='all']
        for ax in axes:ax.set_xticks(range(len(labels)),labels,rotation=70);ax.legend();ax.grid(alpha=.2)
        axes[0].set(ylabel='Accuracy (%)',title='Independent layer bypass');axes[1].set(ylabel='Change from baseline (percentage points)');save(fig,'accuracy')
    elif method=='tracing' and (directory/'restoration.csv').exists():
        rows=table('restoration.csv');groups=list(dict.fromkeys(r['group'] for r in rows));fig,ax=plt.subplots(figsize=(10,5))
        for group in groups:
            sub=[r for r in rows if r['group']==group and r['mean']!='']
            if not sub:continue
            x=[int(r['layer']) for r in sub];y=[float(r['mean']) for r in sub]
            line=ax.plot(x,y,label=group)[0];ax.fill_between(x,[float(r['ci_low']) for r in sub],[float(r['ci_high']) for r in sub],color=line.get_color(),alpha=.15)
        ax.axhline(0,color='gray',lw=.7);ax.axhline(1,color='gray',lw=.7);ax.set(xlabel='Patched layer output',ylabel='Mean question RR (95% bootstrap CI)');ax.legend();save(fig,'restoration')
        matrix=np.load(directory/'rr_matrix.npy');limit=max(float(np.quantile(np.abs(matrix),.98)),1e-12)
        fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(matrix,aspect='auto',cmap='coolwarm',vmin=-limit,vmax=limit,extent=(.5,30.5,len(matrix)-.5,-.5))
        ax.set(xlabel='Patched layer',ylabel='Question (row_map.json order)',title='RR; color scale uses 98th percentile, saved values are unclipped');fig.colorbar(im,ax=ax);save(fig,'question_rr')
        fig,ax=plt.subplots(figsize=(9,4));prob=[r for r in table('probabilities.csv') if r['group']=='all']
        for name in ('p_clean','p_silence','p_patched'):ax.plot([int(r['layer']) for r in prob],[float(r[name]) for r in prob],label=name)
        ax.set(xlabel='Patched layer',ylabel='Mean full-vocabulary gold probability');ax.legend();save(fig,'probabilities')
    return dict(status='PASS',files=saved)


def main(argv=None):
    from . import arguments
    a=arguments.parse(argv)
    print(__import__('json').dumps(render(a.output_dir,a.method)));return 0


if __name__=='__main__':raise SystemExit(main())
