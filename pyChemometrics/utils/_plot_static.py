import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

from ._plot_data import (CLASS_COLORS, DIVERGING, GRID, INK, NEUTRAL, SECONDARY_INK, SEQUENTIAL, color_variable,
                         histogram, split_at_gaps, spread_points)

"""

Static version of the plots, with matplotlib. Each function has an equivalent in _plot_interactive, with the same arguments.
They draw in the axes provided (ax), or in a new figure, and return the axes.

"""

_MARKERS = 'os^DvPX*'
_SEQUENTIAL = LinearSegmentedColormap.from_list('sequential', SEQUENTIAL).with_extremes(bad=NEUTRAL)
_DIVERGING = LinearSegmentedColormap.from_list('diverging', DIVERGING)


def _axes(ax, title, xlabel, ylabel, grid='both', figsize=None):
    if ax is None:
        ax = plt.figure(figsize=figsize, layout='constrained').add_subplot()
    ax.set_title(title, loc='left', color=INK)
    ax.set_xlabel(xlabel, color=SECONDARY_INK)
    ax.set_ylabel(ylabel, color=SECONDARY_INK)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    return ax


def _label_points(ax, x, y, names, which):
    for idx in which:
        ax.annotate(str(names[idx]), (x[idx], y[idx]), xytext=(5, 5), textcoords='offset points', fontsize=8,
                    color=SECONDARY_INK)


def _colored_points(ax, x, y, color, color_label, **style):
    style = {'s': 45, 'edgecolors': 'white', 'linewidths': 0.8, 'zorder': 3, **style}
    if color is None:
        ax.scatter(x, y, color=CLASS_COLORS[0], **style)
        return
    classes, values = color_variable(color, len(x))
    if classes is None:
        points = ax.scatter(x, y, c=values, cmap=_SEQUENTIAL, plotnonfinite=True, **style)
        ax.figure.colorbar(points, ax=ax, label=color_label)
        return
    for idx, label in enumerate(classes):
        ax.scatter(x[values == idx], y[values == idx], color=CLASS_COLORS[idx % len(CLASS_COLORS)],
                   # Another marker if the colors have to be repeated
                   marker=_MARKERS[(idx + idx // len(CLASS_COLORS)) % len(_MARKERS)], label=str(label), **style)
    # Outside of the axes, to never hide a sample
    ax.legend(title=color_label, frameon=False, loc='upper left', bbox_to_anchor=(1, 1))


def scores(x, y, names, color, color_label, is_outside, limit, line, title, xlabel, ylabel, ax=None):
    ax = _axes(ax, title, xlabel, ylabel)
    _colored_points(ax, x, y, color, color_label)
    if limit is not None and limit.ndim == 1:
        for value in limit:
            ax.axhline(value, color=SECONDARY_INK, linestyle='--', linewidth=1.2)
    elif limit is not None:
        ax.axhline(0, color=GRID, zorder=1)
        ax.axvline(0, color=GRID, zorder=1)
        ax.plot(*limit.T, color=SECONDARY_INK, linestyle='--', linewidth=1.2)
    if line is not None:
        ax.plot(*line, color=SECONDARY_INK, linewidth=1.2)
    if is_outside is not None:
        ax.scatter(x[is_outside], y[is_outside], s=110, facecolors='none', edgecolors=INK, linewidths=1.2, zorder=4)
        _label_points(ax, x, y, names, np.where(is_outside)[0])
    return ax


def spectrum(xaxis, values, error, color, color_label, reverse, title, xlabel, ylabel, ax=None):
    ax = _axes(ax, title, xlabel, ylabel, grid='y', figsize=(9, 4))
    no_color = np.zeros(len(values))
    x, y, spread, shade = split_at_gaps(xaxis, values, no_color if error is None else error,
                                        no_color if color is None else color)
    ax.axhline(0, color=NEUTRAL, linewidth=0.8, zorder=1)
    if error is not None:
        ax.fill_between(x, y - spread, y + spread, color=NEUTRAL, alpha=0.35, linewidth=0)
    if color is None:
        ax.plot(x, y, color=CLASS_COLORS[0], linewidth=1.2)
    else:
        points = np.column_stack([x, y])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        lines = LineCollection(segments, cmap=_SEQUENTIAL, linewidths=1.2, norm=Normalize(*_color_limits(color, color_label)))
        # Each segment has the strongest color of its two ends, to not miss a peak with few points
        lines.set_array(np.fmax(shade[:-1], shade[1:]))
        ax.add_collection(lines)
        ax.autoscale_view()
        ax.figure.colorbar(lines, ax=ax, label=color_label)
    ax.margins(x=0.01)
    if reverse:
        ax.invert_xaxis()
    return ax


def _color_limits(color, color_label):
    return (0, 1) if color_label == '|correlation|' else (np.nanmin(color), np.nanmax(color))


def feature_map(x, y, values, names, top, title, xlabel, ylabel, value_label, ax=None):
    ax = _axes(ax, title, xlabel, ylabel, figsize=(8, 5))
    strength = np.abs(values) / np.max(np.abs(values))
    # The strongest are drawn last, on top of the others
    order = np.argsort(strength)
    limit = np.max(np.abs(values))
    points = ax.scatter(x[order], y[order], c=values[order], s=4 + 120 * strength[order], cmap=_DIVERGING, vmin=-limit,
                        vmax=limit, edgecolors='white', linewidths=0.4, zorder=3)
    ax.figure.colorbar(points, ax=ax, label=value_label)
    _label_points(ax, x, y, names, order[::-1][:top])
    return ax


def loadings_scatter(x, y, names, color, color_label, top, title, xlabel, ylabel, ax=None):
    ax = _axes(ax, title, xlabel, ylabel)
    ax.axhline(0, color=NEUTRAL, linewidth=0.8, zorder=1)
    ax.axvline(0, color=NEUTRAL, linewidth=0.8, zorder=1)
    _colored_points(ax, x, y, color, color_label, s=25, linewidths=0.3)
    # Each axis as a fraction of its largest value, as the two can have different units
    distance = (x / (np.max(np.abs(x)) or 1)) ** 2 + (y / (np.max(np.abs(y)) or 1)) ** 2
    _label_points(ax, x, y, names, np.argsort(distance)[::-1][:top])
    return ax


def ranked_bars(values, error, names, title, xlabel, ax=None):
    ax = _axes(ax, title, xlabel, '', grid='x', figsize=(6, 1.2 + 0.25 * len(values)))
    position = np.arange(len(values))
    ax.barh(position, values, xerr=error, height=0.7, color=CLASS_COLORS[0], ecolor=INK, error_kw={'linewidth': 1})
    ax.axvline(0, color=NEUTRAL, linewidth=0.8)
    ax.set_yticks(position, labels=[str(name) for name in names])
    ax.invert_yaxis()
    return ax


def component_bars(groups, cumulative, title, ylabel, suggested=None, ax=None):
    ax = _axes(ax, title, 'Number of components' if not cumulative else 'Component', ylabel, grid='y')
    width = 0.7 / len(groups)
    for idx, (name, values) in enumerate(groups.items()):
        position = np.arange(1, len(values) + 1)
        color = CLASS_COLORS[idx]
        ax.bar(position + (idx - (len(groups) - 1) / 2) * width, values, width=width, color=color, edgecolor='white',
               label=name)
        if cumulative:
            ax.plot(position, np.cumsum(values), 'o-', color=color, linewidth=1.5, markersize=6, markeredgecolor='white',
                    label=name + ', cumulative')
    ax.set_xticks(position)
    if suggested is not None:
        ax.axvline(suggested, color=SECONDARY_INK, linestyle='--', linewidth=1.2, label='Suggested number')
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    return ax


def round_boxes(metrics, pooled, title, ylabel, ax=None):
    ax = _axes(ax, title, '', ylabel, grid='y', figsize=(3.5 + 1.1 * len(metrics), 4.5))
    for offset, part, color in ((-0.2, 'Training', NEUTRAL), (0.2, 'Held-out', CLASS_COLORS[0])):
        for idx, rounds in enumerate(metrics.values()):
            values = rounds[part][np.isfinite(rounds[part])]
            line = {'color': color, 'linewidth': 1.4}
            ax.boxplot([values], positions=[idx + offset], widths=0.32, showfliers=False, manage_ticks=False, zorder=2,
                       boxprops=line, whiskerprops=line, capprops=line, medianprops={'color': INK, 'linewidth': 1.8})
            ax.scatter(idx + offset + spread_points(values.size, 0.2), values, s=18, color=color, alpha=0.7, linewidths=0,
                       zorder=3, label=part if idx == 0 else None)
    if pooled:
        position = [list(metrics).index(name) + 0.2 for name in pooled]
        ax.scatter(position, list(pooled.values()), marker='D', s=45, color=CLASS_COLORS[1], edgecolors='white', zorder=4,
                   label='Q2 (all rounds together)')
    ax.set_xticks(range(len(metrics)), labels=[name.replace(' (', '\n(') for name in metrics])
    ax.set_xlim(-0.6, len(metrics) - 0.4)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    return ax


def roc_curves(curves, title, xlabel, ylabel, ax=None):
    ax = _axes(ax, title, xlabel, ylabel)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle='--', linewidth=1.2, label='Random')
    for label, (rounds, auc, idx) in curves.items():
        color, mean, deviation = CLASS_COLORS[idx % len(CLASS_COLORS)], rounds.mean(axis=0), rounds.std(axis=0)
        # The curves always start at 0, even if some positive samples are found without false positives
        fpr = np.append(0, np.linspace(0, 1, mean.size))
        if len(curves) == 1:
            ax.plot(fpr, np.vstack([np.zeros(len(rounds)), rounds.T]), color=color, linewidth=0.6, alpha=0.35)
        if len(curves) <= 3:
            ax.fill_between(fpr[1:], np.maximum(mean - deviation, 0), np.minimum(mean + deviation, 1), color=color, alpha=0.15,
                            linewidth=0)
        ax.plot(fpr, np.append(0, mean), color=color, linewidth=2, linestyle='-' if idx < len(CLASS_COLORS) else ':',
                label='{0} (AUC {1:.2f} \u00b1 {2:.2f})'.format(label, auc.mean(), auc.std()))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    return ax


def null_distribution(values, observed, pvalue, title, xlabel, ylabel, ax=None):
    ax = _axes(ax, title, xlabel, ylabel, grid='y')
    counts, limits = histogram(values)
    ax.bar(limits[:-1], counts, width=np.diff(limits), align='edge', color=NEUTRAL, edgecolor='white', linewidth=0.8,
           label='Permuted Y ({0})'.format(len(values)))
    ax.axvline(observed, color=CLASS_COLORS[0], linewidth=2, label='Observed: {0:.2f}, p = {1:.2g}'.format(observed, pvalue))
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
    return ax
