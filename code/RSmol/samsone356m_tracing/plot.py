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
    if method=='tracing' and (directory/'restoration.csv').exists():
        rows=table('restoration.csv');groups=list(dict.fromkeys(r['group'] for r in rows));fig,ax=plt.subplots(figsize=(10,5))
        for group in groups:
            sub=[r for r in rows if r['group']==group and r['mean']!='']
            if not sub:continue
            x=[int(r['layer']) for r in sub];y=[float(r['mean']) for r in sub]
            line=ax.plot(x,y,label=group)[0];ax.fill_between(x,[float(r['ci_low']) for r in sub],[float(r['ci_high']) for r in sub],color=line.get_color(),alpha=.15)
        ax.axhline(0,color='gray',lw=.7);ax.axhline(1,color='gray',lw=.7);ax.set(xlabel='Patched layer output',ylabel='Mean question RR (95% bootstrap CI)');ax.legend();save(fig,'restoration')
        matrix=np.load(directory/'rr_matrix.npy');limit=max(float(np.quantile(np.abs(matrix),.98)),1e-12)
        fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(matrix,aspect='auto',cmap='coolwarm',vmin=-limit,vmax=limit,extent=(.5,32.5,len(matrix)-.5,-.5))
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
