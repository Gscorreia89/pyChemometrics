import importlib
from abc import ABCMeta

import matplotlib.pyplot as plt
import numpy as np

from ..utils import _plot_static
from ..utils._dataframes import accept_dataframes
from ..utils._plot_data import hotelling_limit


class PlotMixin(metaclass=ABCMeta):
    """

    Mixin Class containing general plotting methods.
    Underlying plotting mixin classes can re-use and override if needed.

    """

    @staticmethod
    def _lineplots(mean, error=None, xaxis=None):
        fig, ax = plt.subplots()
        if xaxis is None:
            ax.plot(mean)
            xaxis = range(mean.size)
        else:
            ax.plot(xaxis, mean)
        if error is not None:
            ax.fill_between(xaxis, mean - error, mean + error, alpha=0.2, color='red')
        return fig, ax

    @staticmethod
    def _barplots(mean, error=None, xaxis=None):
        fig, ax = plt.subplots()
        if xaxis is None:
            xaxis = range(mean.size)

        if error is None:
            ax.bar(xaxis, height=mean)
        else:
            ax.bar(xaxis, height=mean, yerr=error)
        return fig, ax

    @staticmethod
    def _plots(interactive, ax=None):
        """

        :return: The module with the functions to draw the static or the interactive plots.
        """
        if not interactive:
            return _plot_static
        if ax is not None:
            raise ValueError("ax is a matplotlib object, so it can't be used in an interactive plot")
        # Only imported here because plotly is optional
        return importlib.import_module('pyChemometrics.utils._plot_interactive')

    @staticmethod
    def _finish(figure, interactive, ax):
        # The same as the other plots, but a figure of the user is not shown, as more could still be added to it
        if not interactive and ax is None:
            plt.show()
        return figure

    def _check_comps(self, comps, n_comps, maximum=2):
        comps = [comps] if np.ndim(comps) == 0 else list(comps)
        if not 1 <= len(comps) <= maximum or min(comps) < 0 or max(comps) >= n_comps:
            raise ValueError("The number of components to plot must not exceed {0} and the component choice cannot "
                             "exceed the number of components in the model".format(maximum))
        return comps

    def _score_figure(self, scores, comps, axis_names, title, color=None, color_label='', labels=None, alpha=0.05,
                      interactive=False, ax=None, reference=None):
        """

        Draw one or two sets of scores with the Hotelling T2 limit, and a circle around the samples outside of it.

        :param numpy.ndarray scores: The scores of the samples to plot, for all the components of the model
        :param comps: One or two components to plot
        :param axis_names: The names of these components
        :param numpy.ndarray reference: Scores used to calculate the limit, by default the ones in the plot.
        :return: matplotlib axes or plotly Figure
        """
        is_outside, limit = hotelling_limit((scores if reference is None else reference)[:, comps], alpha)
        points = scores[:, comps]
        names = self._sample_names(labels, len(points))
        x, y = points.T if len(comps) == 2 else (np.arange(len(points)), points[:, 0])
        xlabel, ylabel = axis_names if len(comps) == 2 else ('Sample Index', axis_names[0])
        figure = self._plots(interactive, ax).scores(x, y, names, color, color_label, is_outside(points), limit, None, title,
                                                     xlabel, ylabel, **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)

    @staticmethod
    def _sample_names(labels, n_samples):
        names = np.arange(n_samples) if labels is None else np.asarray(labels)
        if len(names) != n_samples:
            raise ValueError("There are {0} labels for {1} samples".format(len(names), n_samples))
        return names

    def plot_loadings(self, comps=None, kind='spectrum', parameter='p', xaxis=None, yaxis=None, color=None, color_label='',
                      names=None, back_scale=False, cross_val=False, sigma=2, top=None, response=1, interactive=False, ax=None):
        """

        Plot the loadings, or another parameter with one value per X variable, in the way which suits the type of data:

        - 'spectrum': a line, for data where neighbouring variables are related (UV, IR, Raman...).
        - 'nmr': the same, with the ppm from right to left.
        - 'lcms': a map with the retention time (xaxis) and m/z (yaxis) of each feature. The color is the sign and
          magnitude, and the size the magnitude.
        - 'bar': the variables with the largest absolute values, for data with few or named variables.
        - 'scatter': one component against another, where variables close to each other have similar profiles.

        In the 'spectrum' and 'nmr' plots the default color is the absolute correlation of each variable with the scores of the
        component, which shows the reliable signals independently of their intensity.

        :param comps: Component to plot, starting from 0 as in plot_scores, or two components for 'scatter'.
        :param str kind: 'spectrum', 'nmr', 'lcms', 'bar' or 'scatter'.
        :param str parameter: 'p' for the loadings. The PLS models also have 'w', 'ws', 'beta' and 'VIP', and the last two
            are for the whole model instead of a component.
        :param xaxis: ppm, wavenumber or retention time of each variable. The default for spectra are the names of the
            variables in the DataFrame used to fit the model, if these are numbers.
        :param yaxis: m/z of each variable, for 'lcms'.
        :param color: Values, or classes in the 'scatter' plot, to color the variables. Use False for a single color.
        :param str color_label: Name of the color variable.
        :param names: Names of the variables. The default are the ones in the DataFrame used to fit the model.
        :param bool back_scale: Multiply 'p' or 'w' by the scale of each variable, to recover the shape of the spectra
            in models with unit variance or Pareto scaling.
        :param bool cross_val: Plot the mean of the cross-validation rounds with the jackknife standard errors. Only for
            'spectrum', 'nmr' and 'bar'.
        :param sigma: Number of standard errors to show.
        :param int top: Number of variables shown in 'bar' (20 by default), or with their name in the static version of
            'lcms' and 'scatter' (5 by default).
        :param int response: Y variable for beta, starting from 1.
        :param bool interactive: Use plotly instead of matplotlib, to zoom and to see the values of each variable.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        if kind not in ('spectrum', 'nmr', 'lcms', 'bar', 'scatter'):
            raise ValueError("kind must be one of spectrum, nmr, lcms, bar, scatter")
        plots, options = self._plots(interactive, ax), {} if interactive else {'ax': ax}
        n_axes = 2 if kind == 'scatter' else 1
        comps = self._check_comps(tuple(range(n_axes)) if comps is None else comps, self.ncomps, n_axes)
        if len(comps) != n_axes:
            raise ValueError("The scatter plot needs two components")
        if cross_val and kind in ('lcms', 'scatter'):
            raise ValueError("cross_val is only available for spectrum, nmr and bar")
        whole_model = parameter in self._whole_model_parameters
        if whole_model and kind == 'scatter':
            raise ValueError("{0} doesn't have components to plot against each other".format(parameter))

        values, errors = zip(*[self._variable_parameter(parameter, comp, response, cross_val) for comp in comps])
        n_vars = len(values[0])
        if back_scale:
            scale = self._variable_scale(parameter)
            values = [value * scale for value in values]
            errors = [None if error is None else error * scale for error in errors]
        error = None if errors[0] is None else sigma * errors[0]
        labels = [parameter if whole_model else "{0}, component {1}".format(parameter, comp + 1) for comp in comps]
        if parameter == 'beta' and self.beta_coeffs.shape[1] > 1:
            labels = ["beta, Y variable {0}".format(response)]
        if back_scale:
            labels = [label + ", back-scaled" for label in labels]

        def per_variable(argument, data):
            if len(data) != n_vars:
                raise ValueError("{0} has {1} values, but there are {2} variables".format(argument, len(data), n_vars))
            return np.asarray(data)

        fitted_names = getattr(self, 'feature_names_in_', None)
        if names is None:
            names = fitted_names if fitted_names is not None else np.arange(n_vars)
        names = per_variable('names', names)
        single_color = color is False
        color = None if color is None or single_color else per_variable('color', color)

        if kind in ('spectrum', 'nmr'):
            if xaxis is None and fitted_names is not None:
                try:
                    xaxis = fitted_names.astype(float)
                except (TypeError, ValueError):
                    pass
            if color is None and not single_color and not whole_model:
                color = np.abs(self._component_correlation(comps[0]))
                color_label = '|correlation|'
            title = "{0} ({1})".format(self._parameter_titles[parameter], labels[0])
            unit = 'Variable No' if xaxis is None else 'Chemical shift (ppm)' if kind == 'nmr' else 'Variable'
            xaxis = np.arange(n_vars) if xaxis is None else per_variable('xaxis', xaxis)
            figure = plots.spectrum(xaxis, values[0], error, color, color_label, kind == 'nmr', title, unit, labels[0], **options)
        elif kind == 'lcms':
            if xaxis is None or yaxis is None:
                raise ValueError("The lcms plot needs the retention time (xaxis) and m/z (yaxis) of each variable")
            figure = plots.feature_map(per_variable('xaxis', xaxis), per_variable('yaxis', yaxis), values[0], names,
                                       5 if top is None else top, self._parameter_titles[parameter], 'Retention time', 'm/z',
                                       labels[0], **options)
        elif kind == 'bar':
            largest = np.argsort(-np.abs(values[0]), kind='stable')[:20 if top is None else top]
            figure = plots.ranked_bars(values[0][largest], None if error is None else error[largest], names[largest],
                                       self._parameter_titles[parameter], labels[0], **options)
        else:
            figure = plots.loadings_scatter(*values, names, color, color_label, 5 if top is None else top,
                                            self._parameter_titles[parameter], *labels, **options)
        return self._finish(figure, interactive, ax)

    # Parameters with one value per variable for the whole model, and not for each component
    _whole_model_parameters = ('beta', 'VIP')
    _parameter_titles = {'p': 'Loadings', 'w': 'Weights', 'ws': 'Rotations', 'beta': 'Regression coefficients',
                         'VIP': 'Variable importance in projection'}

    def _variable_scale(self, parameter):
        scaler = getattr(self, 'x_scaler', None) or self.scaler
        if parameter not in ('p', 'w'):
            raise ValueError("back_scale is only available for p and w")
        if not hasattr(scaler, 'scale_'):
            raise ValueError("back_scale needs a scaler which divides each variable by a constant (scale_)")
        return 1 if scaler.scale_ is None else scaler.scale_

    def _loading_correlation(self, loadings, scores):
        """

        Correlation of each variable (after scaling) with the scores of a component. The scores are orthogonal, so it is
        p_j * ||t|| / ||x_j||.
        """
        results = self.modelParameters.get('PLS', self.modelParameters)
        norm = np.sqrt(results['SSVX'])
        # Constant variables have no correlation with anything
        return np.divide(loadings * np.sqrt(np.sum(scores ** 2)), norm, out=np.zeros(len(norm)), where=norm > 1e-10 * norm.max())

    def plot_explained_variance(self, cumulative=True, interactive=False, ax=None):
        """

        Bars with the proportion of the variance in the data which is described by each component. This is how well the
        components describe the samples used to fit the model, and it always increases with more of them. Use scree_plot to
        choose their number, as it compares the predictions for samples which were left out.

        :param bool cumulative: Add a line with the total up to each component.
        :param bool interactive: Use plotly instead of matplotlib.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        figure = self._plots(interactive, ax).component_bars(
            self._explained_by_component(), cumulative, 'Variance explained', 'Proportion of the variance',
            **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)

    def plot_cv_metrics(self, metrics=None, interactive=False, ax=None):
        """

        Box and whiskers plot of the performance in each cross-validation round, with one point per round, for the training
        samples and for the ones held out. A large difference between the two means that the model is overfitted.

        More rounds, for example with RepeatedKFold, give a better idea of how much the result depends on the way the
        samples are split. The rounds share most of the training samples, so the boxes are not confidence intervals.

        :param metrics: List with some of the metrics in cvParameters['Rounds']. By default, R2X for PCA, R2Y and R2X for PLS,
            and the classification metrics for the classifiers.
        :param bool interactive: Use plotly instead of matplotlib.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        if self.cvParameters is None:
            raise ValueError("Run cross_validation before plotting its results")
        rounds = self.cvParameters['Rounds']
        if metrics is None:
            # The R2 of the classifiers is for the 0-1 coding of the classes, which is only an intermediate result
            selected = [name for name in rounds if name not in ('R2Y', 'R2X') or len(rounds) <= 2]
        else:
            metrics = [metrics] if isinstance(metrics, str) else list(metrics)
            # The AUC of each class in multiclass models is also found by AUC
            selected = [name for metric in metrics for name in rounds if name == metric or name.startswith(metric + ' (')]
            unknown = [metric for metric in metrics if not any(name.split(' (')[0] == metric or name == metric for name in rounds)]
            if unknown:
                raise ValueError("Unknown metrics: {0}. Available: {1}".format(', '.join(unknown), ', '.join(rounds)))
        # Some are not defined, such as the R2 of a single sample, or the MCC of more than 2 classes
        selected = {name: rounds[name] for name in selected if np.any(np.isfinite(rounds[name]['Held-out']))}
        if not selected:
            raise ValueError("None of the metrics can be calculated in the test sets, which might be too small. "
                             "Use a cross-validation method with more samples in each test set")
        results = self.cvParameters.get('PLS', self.cvParameters)
        pooled = {name: results['Q2' + name[-1]] for name in selected if name in ('R2X', 'R2Y')}
        figure = self._plots(interactive, ax).round_boxes(
            selected, pooled, 'Cross-validation', 'R2' if len(pooled) == len(selected) else 'Value',
            **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)

    @accept_dataframes
    def plot_dmodx(self, x, alpha=0.05):
        """

        Plot a figure with DmodX values and the F-statistic critical line.

        :param numpy.ndarray x: Data matrix [n samples, m variables]
        :param float alpha: Significance level
        :return: Plot with DmodX values and critical line
        """

        try:
            dmodx = self.dmodx(x)

            dcrit = self._dmodx_fcrit(x, alpha)
            outlier_idx = self.outlier(x, measure='DmodX', alpha=alpha)
            plt.figure()
            x_axis = np.array([x for x in range(x.shape[0])])
            plt.plot(x_axis, dmodx, 'o')
            plt.plot(x_axis[outlier_idx], dmodx[outlier_idx], 'rx')
            plt.xlabel('Sample Index')
            plt.ylabel('DmodX')
            plt.hlines(dcrit, xmin=0, xmax= x.shape[0], color='r', linestyles='--')
            plt.show()
            return None
        except TypeError as terr:
            raise terr
        except ValueError as verr:
            raise verr

    def plot_leverages(self):
        """
        Leverage (h) per observation, with a red line at their mean, (number of components + 1)/number of samples.
        :return: Plot with observation leverages (h)
        """
        plt.figure()
        lev = self.leverages()
        plt.xlabel('Sample Index')
        plt.ylabel('Leverage')
        plt.bar(x=range(lev.size), height=lev)
        plt.hlines(y=np.mean(lev), xmin=0, xmax=lev.size, colors='r', linestyles='--')
        plt.show()
        return None
