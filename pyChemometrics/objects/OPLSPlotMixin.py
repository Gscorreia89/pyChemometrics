from abc import ABCMeta

import matplotlib.pyplot as plt
import numpy as np

from pyChemometrics.objects.PLSPlotMixin import PLSPlotMixin
from pyChemometrics.objects.PlotMixin import PlotMixin


class OPLSPlotMixin(PlotMixin, metaclass=ABCMeta):
    """

    Mixin Class with the plotting methods of the ChemometricsOrthogonalPLS objects.

    In plot_loadings, plot_explained_variance and the other methods shared with the PCA and PLS objects, component 0 is the
    predictive one, and components 1, 2... are the orthogonal ones.

    """

    def plot_scores(self, orthogonal_component=1, color=None, color_label='', labels=None, held_out=False, alpha=0.05,
                    interactive=False, ax=None):
        """

        Score plot of the predictive component against one of the orthogonal components, with the Hotelling T2 limit. The
        samples outside of it have a circle, and about 5% are expected there with the default alpha.

        The scores of the samples used to fit the model always look better than those of new samples, and can separate
        the classes even in random data. Use held_out=True to see the samples as predicted by models which didn't use them.

        :param int orthogonal_component: Orthogonal component for the vertical axis, starting from 1. In a model without
            orthogonal components, the predictive scores are plotted against the position of the samples.
        :param color: Variable used to color points: class labels, or a continuous variable (non-integer numbers, or more than
            10 different integers)
        :param str color_label: Name of the color variable
        :param labels: Names of the samples, by default their position
        :param bool held_out: Plot the scores obtained for each sample during cross-validation, when it was not used to fit
            the model (the average, if this happened more than once). The limit is the one from the fitted model.
        :param float alpha: Significance level of the Hotelling T2 limit
        :param bool interactive: Use plotly instead of matplotlib, to zoom and to see the name of each sample
        :param ax: matplotlib axes where to draw, by default in a new figure
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        comps = [0]
        if self.ncomps > 1:
            if not 1 <= orthogonal_component < self.ncomps:
                raise ValueError("orthogonal_component must be between 1 and {0}".format(self.ncomps - 1))
            comps.append(orthogonal_component)
        explained = self._explained_by_component()['X']
        names = ["Tpred"] + ["Tortho{0}".format(comp) for comp in comps[1:]]
        values, title, reference = self.scores_t, "Orthogonal PLS scores", self.scores_t
        if held_out:
            if self.cvParameters is None:
                raise ValueError("Run cross_validation before plotting its results")
            values, title = self.cvParameters['Held_Out_Scores_t'], title + ", held-out samples"
            axis_names = names
        else:
            axis_names = ["{0} ({1:.1%} of the variance of X)".format(name, explained[comp])
                          for name, comp in zip(names, comps)]
        return self._score_figure(values, comps, axis_names, title, color, color_label, labels, alpha, interactive, ax,
                                  reference)

    def _variable_parameter(self, parameter, comp, response, cross_val):
        """

        :return: Values of the parameter for each X variable, and their jackknife standard errors or None
        """
        names = {'p': 'Loadings_p', 'w': 'Weights_w', 'ws': 'Rotations_ws', 'beta': 'Beta', 'VIP': 'VIP',
                 'VIP_pred': 'VIP_Predictive', 'VIP_ortho': 'VIP_Orthogonal'}
        if parameter not in names:
            raise ValueError("parameter must be one of {0}, which have one value per X variable".format(', '.join(names)))
        # beta and the VIP (total, of the predictive component, or of all the orthogonal ones) are not for a component
        column = 0 if parameter in self._whole_model_parameters else comp
        if not cross_val:
            vip = {'VIP': 'total', 'VIP_pred': 'predictive', 'VIP_ortho': 'orthogonal'}
            if parameter in vip:
                return self.VIP(vip[parameter]), None
            values = {'p': self.loadings_p, 'w': self.weights_w, 'ws': self.rotations_ws, 'beta': self.beta_coeffs}
            return values[parameter][:, column], None
        if self.cvParameters is None:
            raise ValueError("Run cross_validation before plotting its results")
        # The classifier keeps the results of the PLS model separately
        results = self.cvParameters.get('PLS', self.cvParameters)
        mean, error = results['Mean_' + names[parameter]], results['Stdev_' + names[parameter]]
        return mean.reshape(len(mean), -1)[:, column], error.reshape(len(error), -1)[:, column]

    _whole_model_parameters = ('beta', 'VIP', 'VIP_pred', 'VIP_ortho')
    _parameter_titles = {**PlotMixin._parameter_titles, 'VIP_pred': 'Variable importance in projection, predictive',
                         'VIP_ortho': 'Variable importance in projection, orthogonal'}

    def _component_correlation(self, comp):
        return self._loading_correlation(self.loadings_p[:, comp], self.scores_t[:, comp])

    def plot_splot(self, names=None, color=None, color_label='', top=None, interactive=False, ax=None):
        """

        S-plot of the predictive component (Wiklund et al., Anal. Chem. 80 (2008) 115-122). Each point is an X variable:
        the horizontal axis is its covariance with the predictive scores, p[1] = t'x / (n - 1), which grows with the size
        of its contribution, and the vertical axis is its correlation with them, p(corr)[1], which shows how reliable it
        is. Both are calculated with X as scaled by the model.

        The plot is meant for mean centred or Pareto scaled data, where the variables with a large contribution and a high
        correlation are in the two ends of the S. With unit variance scaling the covariance is proportional to the
        correlation, and all the points are in a straight line.

        The correlation has no significance level here, and it is higher by chance when there are few samples. See the
        jackknife standard errors (cross_val=True in plot_loadings) and the permutation test for the uncertainty.

        :param names: Names of the variables. The default are the ones in the DataFrame used to fit the model.
        :param color: Values or classes to color the variables.
        :param str color_label: Name of the color variable.
        :param int top: Number of variables shown with their name in the static plot (5 by default): the ones furthest
            from the centre, with each axis as a fraction of its largest absolute value.
        :param bool interactive: Use plotly instead of matplotlib, to zoom and to see the name of each variable.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        scores = self.scores_t[:, 0]
        # p = X't / t't, and the scores have zero mean
        covariance = self.loadings_p[:, 0] * np.sum(scores ** 2) / (len(scores) - 1)
        correlation = self._component_correlation(0)
        n_vars = len(covariance)

        def per_variable(argument, data):
            if len(data) != n_vars:
                raise ValueError("{0} has {1} values, but there are {2} variables".format(argument, len(data), n_vars))
            return np.asarray(data)

        if names is None:
            fitted_names = getattr(self, 'feature_names_in_', None)
            names = fitted_names if fitted_names is not None else np.arange(n_vars)
        names = per_variable('names', names)
        color = None if color is None else per_variable('color', color)
        figure = self._plots(interactive, ax).loadings_scatter(
            covariance, correlation, names, color, color_label, 5 if top is None else top, "S-plot, predictive component",
            "Covariance with the predictive scores, p[1]", "Correlation with the predictive scores, p(corr)[1]",
            **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)

    def _explained_by_component(self):
        # From X = TP' and Y = TQ', as the scores of all the components are orthogonal to each other. Only the predictive
        # component explains Y
        results = self.modelParameters.get('PLS', self.modelParameters)
        return {'X': self._explained_ss('x') / results['SSX'], 'Y': self._explained_ss('y') / results['SSY']}

    # Histogram of the permuted values of a metric, drawn from the output of permutation_test as for the PLS models
    plot_permutation_test = PLSPlotMixin.plot_permutation_test

    def plot_model_parameters(self, parameter='w_pred', orthogonal_component=1, cross_val=False, sigma=2, bar=False,
                              xaxis=None):
        """

        Plot one of the model parameters. See plot_loadings for plots adapted to each type of data.

        :param str parameter: 'w_pred' and 'p_pred', the weights and loadings of the predictive component, 'w_ortho' and
            'p_ortho', those of an orthogonal component, 'beta', the regression coefficients, 'VIP' (total), 'VIP_pred' (of the
            predictive component) or 'VIP_ortho' (of all the orthogonal components).
        :param int orthogonal_component: Orthogonal component to plot, starting from 1. Only for w_ortho and p_ortho.
        :param bool cross_val: Plot the mean of the cross-validation rounds, with the jackknife standard errors.
        :param sigma: Number of standard errors to show.
        :param bool bar: Use bars instead of a line.
        :param xaxis: Values for the horizontal axis, such as the ppm or m/z. By default, the position of the variables.
        :return: Plot with the model parameter.
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        choices = {'w_pred': ('w', 0), 'p_pred': ('p', 0), 'w_ortho': ('w', orthogonal_component),
                   'p_ortho': ('p', orthogonal_component), 'beta': ('beta', 0), 'VIP': ('VIP', 0), 'VIP_pred': ('VIP_pred', 0),
                   'VIP_ortho': ('VIP_ortho', 0)}
        if parameter not in choices:
            raise ValueError("parameter must be one of " + ', '.join(choices))
        orthogonal = parameter in ('w_ortho', 'p_ortho')
        if orthogonal and not 1 <= orthogonal_component < self.ncomps:
            raise ValueError("This model has {0} orthogonal component(s)".format(self.ncomps - 1))
        values, error = self._variable_parameter(*choices[parameter], 1, cross_val)
        if error is not None:
            error = sigma * error

        if bar is False:
            self._lineplots(values, error=error, xaxis=xaxis)
        # To use with barplots for other types of data
        else:
            self._barplots(values, error=error, xaxis=xaxis)

        plt.xlabel("X Variable No")
        if orthogonal:
            plt.ylabel("{0} for Orthogonal PLS component {1}".format(parameter, orthogonal_component))
        else:
            plt.ylabel("{0} for Orthogonal PLS model".format(parameter))
        plt.show()
        return None
