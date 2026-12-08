"""Scientific plots preserve signs, all 32 layers and undefined correlations."""
import numpy as np


def draw(directory, result, ks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rho = result['rho'].reshape(32, 15)
    limit = float(np.nanmax(np.abs(rho))) if np.isfinite(rho).any() else 1.
    limit = max(limit, .001)
    fig, ax = plt.subplots(figsize=(9, 10))
    data = ax.imshow(np.ma.masked_invalid(rho), aspect='auto', cmap='coolwarm', vmin=-limit, vmax=limit)
    ax.set(xticks=range(15), yticks=range(32), yticklabels=range(1, 33),
           xlabel='Query head index (0-based)', ylabel='Physical layer (1-based)',
           title='Samsone356M / MMAR: calibration signed Pearson correlation')
    fig.colorbar(data, ax=ax, label='Correlation with correctness')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(directory/('head_correlations.'+ext), dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(len(ks), 1, figsize=(12, 3.5*len(ks)), squeeze=False)
    for ax, k in zip(axes[:, 0], ks):
        rows = sorted((r for r in result['layer_rows'] if r['k'] == k), key=lambda r: r['layer'])
        x = np.arange(1, 33); count = np.asarray([r['count'] for r in rows])
        ax.bar(x, count, color='#246c9d')
        lows = [r['count_ci_low'] for r in rows]; highs = [r['count_ci_high'] for r in rows]
        if all(v is not None for v in lows+highs):
            ax.vlines(x, lows, highs, color='#b14a29', label='Recording bootstrap 95% interval')
        ax.set(xticks=x, xlabel='Physical layer (1-based)', ylabel='Selected heads',
               title=f'Global Top-{k}: head count by layer')
        ax.set_ylim(bottom=0); ax.legend(loc='upper left') if ax.get_legend_handles_labels()[0] else None
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(directory/('layer_counts.'+ext), dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4))
    for k in ks:
        rows = sorted((r for r in result['layer_rows'] if r['k'] == k), key=lambda r: r['layer'])
        ax.plot(range(1, 33), [r['bootstrap_layer_present_frequency'] if r['bootstrap_layer_present_frequency'] is not None else np.nan for r in rows],
                marker='.', label=f'K={k}')
    ax.set(xticks=range(1, 33), ylim=(0, 1.03), xlabel='Physical layer (1-based)',
           ylabel='Bootstrap inclusion frequency', title='At least one selected head in layer')
    ax.legend(); fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(directory/('layer_stability.'+ext), dpi=160)
    plt.close(fig)
