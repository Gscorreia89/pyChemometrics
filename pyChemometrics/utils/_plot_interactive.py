import numpy as np

from ._plot_data import (CLASS_COLORS, DIVERGING, GRID, INK, NEUTRAL, SECONDARY_INK, SEQUENTIAL, color_variable,
                         histogram, split_at_gaps, spread_points)
from ._plot_static import _color_limits

try:
    import plotly.graph_objects as go
except ImportError as error:
    raise ImportError("The interactive plots require plotly: pip install pyChemometrics[interactive]") from error

"""

Interactive version of the plots, with plotly. Each function has an equivalent in _plot_static, with the same arguments, but
they return a plotly Figure.

"""

_MARKERS = ('circle', 'square', 'triangle-up', 'diamond', 'triangle-down', 'cross', 'x', 'star')


def _scale(colors):
    return [[position, color] for position, color in zip(np.linspace(0, 1, len(colors)), colors)]


def _figure(title, xlabel, ylabel):
    axis = {'gridcolor': GRID, 'zeroline': False, 'linecolor': NEUTRAL, 'color': SECONDARY_INK}
    return go.Figure(layout={'title': {'text': title}, 'template': 'plotly_white', 'font': {'color': INK},
                             'xaxis': {'title': {'text': xlabel}, **axis}, 'yaxis': {'title': {'text': ylabel}, **axis}})


def _scatter(x, **options):
    # WebGL is much faster with many points, but browsers only allow a few of these plots in each page
    return (go.Scattergl if len(x) > 2000 else go.Scatter)(x=x, **options)


def _line(x, y, **options):
    return go.Scatter(x=x, y=y, mode='lines', hoverinfo='skip', showlegend=False,
                      line={'color': SECONDARY_INK, 'width': 1.5, **options})


def _zero_lines(figure):
    figure.add_hline(0, line={'color': NEUTRAL, 'width': 1}, layer='below')
    figure.add_vline(0, line={'color': NEUTRAL, 'width': 1}, layer='below')


def _hover(xlabel, ylabel, extra=''):
    return '<b>%{text}</b><br>' + xlabel + ': %{x:.4~g}<br>' + ylabel + ': %{y:.4~g}' + extra + '<extra></extra>'


def _colored_points(figure, x, y, names, color, color_label, size=9):
    names = np.array([str(name) for name in names])
    xlabel, ylabel = figure.layout.xaxis.title.text, figure.layout.yaxis.title.text
    marker = {'size': size, 'line': {'color': 'white', 'width': 1}}
    if color is None:
        figure.add_trace(_scatter(x, y=y, text=names, mode='markers', marker={**marker, 'color': CLASS_COLORS[0]},
                                  hovertemplate=_hover(xlabel, ylabel), showlegend=False))
        return
    classes, values = color_variable(color, len(x))
    if classes is None:
        marker.update(color=values, colorscale=_scale(SEQUENTIAL), showscale=True, colorbar={'title': {'text': color_label}})
        figure.add_trace(_scatter(x, y=y, text=names, mode='markers', marker=marker, showlegend=False, hovertemplate=_hover(
            xlabel, ylabel, '<br>' + color_label + ': %{marker.color:.4~g}')))
        return
    for idx, label in enumerate(classes):
        points = values == idx
        symbol = _MARKERS[(idx + idx // len(CLASS_COLORS)) % len(_MARKERS)]
        figure.add_trace(_scatter(
            x[points], y=y[points], text=names[points], mode='markers', name=str(label), showlegend=True,
            marker={**marker, 'color': CLASS_COLORS[idx % len(CLASS_COLORS)], 'symbol': symbol},
            hovertemplate=_hover(xlabel, ylabel, '<br>' + color_label + ': ' + str(label))))
    figure.update_layout(legend_title_text=color_label)


def scores(x, y, names, color, color_label, is_outside, limit, line, title, xlabel, ylabel):
    figure = _figure(title, xlabel, ylabel)
    if limit is not None and limit.ndim == 1:
        for value in limit:
            figure.add_hline(value, line={'color': SECONDARY_INK, 'width': 1.5, 'dash': 'dash'})
    elif limit is not None:
        _zero_lines(figure)
        figure.add_trace(_line(*limit.T, dash='dash'))
    if line is not None:
        figure.add_trace(_line(*line))
    _colored_points(figure, x, y, names, color, color_label)
    if is_outside is not None and np.any(is_outside):
        figure.add_trace(go.Scatter(x=x[is_outside], y=y[is_outside], mode='markers', hoverinfo='skip',
                                    name='Outside of the limit',
                                    # The legend would be on top of the color bar of a continuous variable
                                    showlegend=color is None or color_variable(color, len(x))[0] is not None,
                                    marker={'symbol': 'circle-open', 'size': 15, 'color': INK, 'line': {'width': 1.5}}))
    return figure


def spectrum(xaxis, values, error, color, color_label, reverse, title, xlabel, ylabel):
    figure = _figure(title, xlabel, ylabel)
    no_color = np.zeros(len(values))
    x, y, spread, shade = split_at_gaps(xaxis, values, no_color if error is None else error,
                                        no_color if color is None else color)
    figure.add_hline(0, line={'color': NEUTRAL, 'width': 1}, layer='below')
    if error is not None:
        # Each region between gaps is a separate area
        for region in np.split(np.arange(x.size), np.where(np.isnan(y))[0]):
            region = region[np.isfinite(y[region])]
            figure.add_trace(go.Scatter(x=np.concatenate([x[region], x[region][::-1]]), hoverinfo='skip', fill='toself',
                                        y=np.concatenate([(y + spread)[region], (y - spread)[region][::-1]]), mode='lines',
                                        line={'width': 0}, fillcolor='rgba(154, 154, 154, 0.35)', showlegend=False))
    hover = _hover(xlabel, ylabel).split('<br>', 1)[1]
    if color is not None:
        # A plotly line has a single color, so there is a line for each of 20 intervals of the color scale
        low, high = _color_limits(color, color_label)
        strongest = np.fmax(shade[:-1], shade[1:])
        interval = np.clip(np.nan_to_num((strongest - low) / ((high - low) or 1)) * 20, 0, 19).astype(int)
        for level in np.unique(interval):
            start = np.where((interval == level) & np.isfinite(y[:-1]) & np.isfinite(y[1:]))[0]
            nothing = np.full(start.size, np.nan)
            figure.add_trace(_scatter(np.column_stack([x[start], x[start + 1], nothing]).ravel(),
                                      y=np.column_stack([y[start], y[start + 1], nothing]).ravel(), mode='lines',
                                      line={'color': _interpolate((level + 0.5) / 20), 'width': 1.5}, hoverinfo='skip',
                                      showlegend=False))
        hover = hover.replace('<extra>', '<br>' + color_label + ': %{customdata:.3~g}<extra>')
        # Only to show the color scale
        figure.add_trace(go.Scatter(x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip', marker={
            'color': [low], 'cmin': low, 'cmax': high, 'colorscale': _scale(SEQUENTIAL), 'showscale': True,
            'colorbar': {'title': {'text': color_label}}}))
    # With colors this line is invisible, and only has the values to show at the cursor
    figure.add_trace(_scatter(x, y=y, mode='lines', customdata=shade, hovertemplate=hover, showlegend=False,
                              line={'color': CLASS_COLORS[0], 'width': 1.5}, opacity=1 if color is None else 0))
    figure.update_layout(hovermode='x')
    if reverse:
        figure.update_xaxes(autorange='reversed')
    return figure


def _interpolate(position):
    levels = np.array([[int(color[idx:idx + 2], 16) for idx in (1, 3, 5)] for color in SEQUENTIAL])
    return 'rgb({0:.0f}, {1:.0f}, {2:.0f})'.format(*(np.interp(position, np.linspace(0, 1, len(levels)), channel)
                                                     for channel in levels.T))


def feature_map(x, y, values, names, top, title, xlabel, ylabel, value_label):
    figure = _figure(title, xlabel, ylabel)
    limit = np.max(np.abs(values))
    order = np.argsort(np.abs(values))
    figure.add_trace(_scatter(
        x[order], y=y[order], text=[str(names[idx]) for idx in order], mode='markers', showlegend=False,
        marker={'color': values[order], 'opacity': 1, 'size': 3 + 12 * np.sqrt(np.abs(values[order]) / limit), 'cmin': -limit, 'cmax': limit,
                'colorscale': _scale(DIVERGING), 'line': {'color': 'white', 'width': 0.5}, 'showscale': True,
                'colorbar': {'title': {'text': value_label}}},
        hovertemplate=_hover(xlabel, ylabel, '<br>' + value_label + ': %{marker.color:.3~g}').replace('.4~g', '.7~g')))
    return figure


def loadings_scatter(x, y, names, color, color_label, top, title, xlabel, ylabel):
    figure = _figure(title, xlabel, ylabel)
    _zero_lines(figure)
    _colored_points(figure, x, y, names, color, color_label, size=7)
    return figure


def ranked_bars(values, error, names, title, xlabel):
    figure = _figure(title, xlabel, '')
    figure.add_trace(go.Bar(x=values, y=np.arange(len(values)), orientation='h', marker_color=CLASS_COLORS[0], showlegend=False,
                            error_x=None if error is None else {'array': error, 'color': INK, 'thickness': 1},
                            text=[str(name) for name in names], textposition='none',
                            hovertemplate='<b>%{text}</b><br>' + xlabel + ': %{x:.4~g}<extra></extra>'))
    figure.update_yaxes(autorange='reversed', tickvals=np.arange(len(values)), ticktext=[str(name) for name in names])
    figure.update_layout(height=150 + 24 * len(values), bargap=0.3)
    return figure


def component_bars(groups, cumulative, title, ylabel, suggested=None):
    figure = _figure(title, 'Number of components' if not cumulative else 'Component', ylabel)
    for idx, (name, values) in enumerate(groups.items()):
        position = np.arange(1, len(values) + 1)
        figure.add_trace(go.Bar(x=position, y=values, name=name, marker_color=CLASS_COLORS[idx],
                                hovertemplate='Component %{x}<br>%{y:.1%}'))
        if cumulative:
            figure.add_trace(go.Scatter(x=position, y=np.cumsum(values), name=name + ', cumulative', mode='lines+markers',
                                        line={'color': CLASS_COLORS[idx], 'width': 2}, marker={'size': 8},
                                        hovertemplate='Components 1 to %{x}<br>%{y:.1%}'))
    if suggested is not None:
        figure.add_vline(suggested, line={'color': SECONDARY_INK, 'width': 1.5, 'dash': 'dash'},
                         annotation_text='Suggested number')
    figure.update_xaxes(tickvals=position)
    figure.update_layout(bargap=0.3, bargroupgap=0.05)
    return figure


def round_boxes(metrics, pooled, title, ylabel):
    figure = _figure(title, '', ylabel)
    for offset, part, color in ((-0.2, 'Training', NEUTRAL), (0.2, 'Held-out', CLASS_COLORS[0])):
        for idx, (name, rounds) in enumerate(metrics.items()):
            cv_round = np.where(np.isfinite(rounds[part]))[0]
            values = rounds[part][cv_round]
            group = {'legendgroup': part, 'name': part}
            figure.add_trace(go.Box(y=values, x0=idx + offset, width=0.32, boxpoints=False, line={'color': color, 'width': 1.5},
                                    fillcolor='rgba(0, 0, 0, 0)', showlegend=False, hoverinfo='skip', **group))
            figure.add_trace(go.Scatter(x=idx + offset + spread_points(values.size, 0.2), y=values, mode='markers',
                                        marker={'color': color, 'size': 6, 'opacity': 0.7}, text=cv_round + 1,
                                        hovertemplate=name + ', round %{text}: %{y:.3f}<extra>' + part + '</extra>',
                                        showlegend=idx == 0, **group))
    if pooled:
        figure.add_trace(go.Scatter(x=[list(metrics).index(name) + 0.2 for name in pooled], y=list(pooled.values()),
                                    mode='markers', name='Q2 (all rounds together)', hovertemplate='%{y:.3f}',
                                    marker={'symbol': 'diamond', 'size': 10, 'color': CLASS_COLORS[1],
                                            'line': {'color': 'white', 'width': 1}}))
    figure.update_xaxes(tickvals=list(range(len(metrics))), ticktext=list(metrics), range=[-0.6, len(metrics) - 0.4])
    return figure


def roc_curves(curves, title, xlabel, ylabel):
    figure = _figure(title, xlabel, ylabel)
    figure.add_trace(_line([0, 1], [0, 1], color=NEUTRAL, dash='dash').update(name='Random', showlegend=True))
    for label, (rounds, auc, idx) in curves.items():
        color, mean, deviation = CLASS_COLORS[idx % len(CLASS_COLORS)], rounds.mean(axis=0), rounds.std(axis=0)
        # The curves always start at 0, even if some positive samples are found without false positives
        fpr, group = np.append(0, np.linspace(0, 1, mean.size)), {'legendgroup': str(label)}
        if len(curves) == 1:
            for idx_round, tpr in enumerate(rounds):
                figure.add_trace(go.Scatter(x=fpr, y=np.append(0, tpr), mode='lines', opacity=0.35, showlegend=False,
                                            line={'color': color, 'width': 1}, hoverinfo='skip', **group))
        if len(curves) <= 3:
            lower, upper = np.maximum(mean - deviation, 0), np.minimum(mean + deviation, 1)
            figure.add_trace(go.Scatter(x=np.append(fpr[1:], fpr[:0:-1]), y=np.append(lower, upper[::-1]), mode='lines',
                                        fill='toself', fillcolor=color, opacity=0.15, line={'width': 0}, hoverinfo='skip',
                                        showlegend=False, **group))
        name = '{0} (AUC {1:.2f} \u00b1 {2:.2f})'.format(label, auc.mean(), auc.std())
        figure.add_trace(go.Scatter(x=fpr, y=np.append(0, mean), mode='lines', name=name, showlegend=True,
                                    line={'color': color, 'width': 2.5, 'dash': 'solid' if idx < len(CLASS_COLORS) else 'dot'},
                                    hovertemplate='False positive rate: %{x:.2f}<br>True positive rate: %{y:.2f}', **group))
    figure.update_xaxes(range=[-0.02, 1.02], constrain='domain')
    figure.update_yaxes(range=[-0.02, 1.02], scaleanchor='x')
    return figure


def null_distribution(values, observed, pvalue, title, xlabel, ylabel):
    figure = _figure(title, xlabel, ylabel)
    counts, limits = histogram(values)
    figure.add_trace(go.Bar(x=(limits[:-1] + limits[1:]) / 2, y=counts, width=np.diff(limits), marker={
        'color': NEUTRAL, 'line': {'color': 'white', 'width': 1}}, name='Permuted Y ({0})'.format(len(values)),
        customdata=np.column_stack([limits[:-1], limits[1:]]),
        hovertemplate='%{customdata[0]:.3f} to %{customdata[1]:.3f}: %{y}<extra></extra>'))
    figure.add_trace(go.Scatter(x=[observed, observed], y=[0, 1.05 * counts.max()], mode='lines',
                                name='Observed: {0:.2f}, p = {1:.2g}'.format(observed, pvalue), hoverinfo='name',
                                line={'color': CLASS_COLORS[0], 'width': 2.5}))
    return figure
