"""Two scientific figures: absolute accuracy and paired drop per window width."""
from pathlib import Path


def render(directory, report):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return dict(status='UNAVAILABLE', error=repr(exc),
                    action='Run analyze again in an existing matplotlib environment; no regeneration needed.')
    directory = Path(directory)
    files = []
    for width in (4,8):
        rows = [r for r in report['conditions'] if r['width']==width]
        if not rows:
            continue
        x = [r['start'] for r in rows]
        labels = [f'L{r["start"]}-{r["end"]}' for r in rows]
        fig, (upper, lower) = plt.subplots(2,1,figsize=(15,8),sharex=True,gridspec_kw={'height_ratios':[1.2,1]})
        upper.plot(x,[r['accuracy_percent'] for r in rows],color='#176b98',marker='o',ms=4,label='Window restored to released weights')
        upper.axhline(report['baseline_accuracy_percent'],ls='--',color='#414141',label='Complete fine-tuned baseline')
        upper.set_ylabel('Official MMAR accuracy (%)')
        upper.set_title(f'Samsone 356M single-pass S2: {width}-layer restoration windows (1000 questions)')
        upper.legend(fontsize=9)
        lower.bar(x,[r['drop_pp'] for r in rows],color=['#b45b39' if r['drop_pp']>=0 else '#308269' for r in rows],width=.75)
        lower.axhline(0,color='#414141',lw=.8)
        lower.set_ylabel('Baseline - restored accuracy (pp)')
        lower.set_xlabel('Original physical decoder layers restored; stride = 1')
        lower.set_xticks(x,labels,rotation=60,ha='right',fontsize=8)
        lower.set_xlim(.25,max(x)+.75)
        for ax in (upper,lower):
            ax.grid(axis='y',alpha=.2)
            ax.set_axisbelow(True)
        fig.tight_layout()
        for extension in ('png','svg'):
            path = directory/f'window{width}_mmar_accuracy.{extension}'
            fig.savefig(path,dpi=180,bbox_inches='tight')
            files.append(str(path))
        plt.close(fig)
    return dict(status='PASS',files=files)
