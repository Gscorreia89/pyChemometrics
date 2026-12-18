from abc import ABCMeta

import matplotlib.pyplot as plt
import numpy as np

from pyChemometrics.objects.PlotMixin import PlotMixin


class PLSPlotMixin(PlotMixin, metaclass=ABCMeta):
    """

    Mixin Class with the plotting methods of the ChemometricsPLS objects.

    """

    def plot_scores(self, comps=None, color=None, color_label='', labels=None, scores='t', held_out=False, alpha=0.05,
                    interactive=False, ax=None):
        """

        Score plot, with the Hotelling T2 limit for the T and U scores. The samples outside of it have a circle, and about 5%
        are expected there with the default alpha.

        The T scores of the samples used to fit the model always look better than those of new samples, and can separate
        the classes even in random data. Use held_out=True to see the samples as predicted by models which didn't use them.

        :param comps: One or two components to plot, starting from 0. Only one for scores='tu'.
        :param color: Variable used to color points: class labels, or a continuous variable (non-integer numbers, or more than
            10 different integers)
        :param str color_label: Name of the color variable
        :param labels: Names of the samples, by default their position
        :param str scores: 't' for the scores of X, 'u' for the scores of Y, or 'tu' for one against the other in the same
            component, with a line for the inner relation between them (U = Tb)
        :param bool held_out: Plot the T scores obtained for each sample during cross-validation, when it was not used to fit
            the model (the average, if this happened more than once). The limit is the one from the fitted model.
        :param float alpha: Significance level of the Hotelling T2 limit
        :param bool interactive: Use plotly instead of matplotlib, to zoom and to see the name of each sample
        :param ax: matplotlib axes where to draw, by default in a new figure
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        if scores not in ('t', 'u', 'tu'):
            raise ValueError("scores must be t, u or tu")
        if held_out and scores != 't':
            raise ValueError("held_out is only available for the T scores")
        if comps is None:
            comps = [0] if scores == 'tu' else list(range(min(2, self.ncomps)))
        comps = self._check_comps(comps, self.ncomps, 1 if scores == 'tu' else 2)

        if scores == 'tu':
            t, u = self.scores_t[:, comps[0]], self.scores_u[:, comps[0]]
            ends = np.array([t.min(), t.max()])
            line = ends, ends * np.dot(t, u) / np.dot(t, t)
            figure = self._plots(interactive, ax).scores(
                t, u, self._sample_names(labels, len(t)), color, color_label, None, None, line, "PLS inner relation",
                "t{0}".format(comps[0] + 1), "u{0}".format(comps[0] + 1), **({} if interactive else {'ax': ax}))
            return self._finish(figure, interactive, ax)

        values, title = (self.scores_t, "PLS X scores (T)") if scores == 't' else (self.scores_u, "PLS Y scores (U)")
        if scores == 't':
            explained = self._explained_by_component()['X']
            axis_names = ["t{0} ({1:.1%} of the variance of X)".format(comp + 1, explained[comp]) for comp in comps]
        else:
            axis_names = ["u{0}".format(comp + 1) for comp in comps]
        reference = values
        if held_out:
            if self.cvParameters is None:
                raise ValueError("Run cross_validation before plotting its results")
            values, title = self.cvParameters['Held_Out_Scores_t'], title + ", held-out samples"
            axis_names = ["t{0}".format(comp + 1) for comp in comps]
        return self._score_figure(values, comps, axis_names, title, color, color_label, labels, alpha, interactive, ax,
                                  reference)

    def _variable_parameter(self, parameter, comp, response, cross_val):
        """

        :return: Values of the parameter for each X variable, and their jackknife standard errors or None
        """
        if parameter not in ('p', 'w', 'ws', 'beta', 'VIP'):
            raise ValueError("parameter must be one of p, w, ws, beta, VIP, which have one value per X variable")
        return self._parameter_values(parameter, comp + 1, response, cross_val)

    def _component_correlation(self, comp):
        return self._loading_correlation(self.loadings_p[:, comp], self.scores_t[:, comp])

    def _explained_by_component(self):
        # From X = TP' and Y = TQ'. This is the part of X in the components, and not the part predicted from Y (R2X)
        results = self.modelParameters.get('PLS', self.modelParameters)
        return {'X': self._explained_ss('x') / results['SSX'], 'Y': self._explained_ss('y') / results['SSY']}

    def plot_permutation_test(self, result, metric='Q2Y', interactive=False, ax=None):
        """

        Histogram of a metric in the models with permuted Y, and a line with its value in the model with the real Y. If the
        model is better than random, the line is to the right of (almost) all the permuted ones.

        The smallest possible p-value is 1/(number of permutations + 1).

        :param tuple result: The output from permutation_test.
        :param str metric: 'Q2Y' or 'R2Y_Test' in PLS regression, and 'Q2Y', 'AUC', 'f1' or 'Accuracy' in the classifiers.
        :param bool interactive: Use plotly instead of matplotlib.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        null, pvalues = result
        if metric not in pvalues:
            raise ValueError("metric must be one of " + ', '.join(pvalues))
        if np.isnan(pvalues[metric]):
            raise ValueError("{0} is not defined with this cross-validation method, which might have too few samples in each "
                             "test set".format(metric))
        values = null[metric][np.isfinite(null[metric])]
        figure = self._plots(interactive, ax).null_distribution(
            values, null['Observed'][metric], pvalues[metric], 'Permutation test', metric, 'Number of permutations',
            **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)

    def plot_model_parameters(self, parameter='w', component=1, cross_val=False, sigma=2, bar=False, xaxis=None,
                              response=1):
        """

        Plot one of the model parameters.

        :param str parameter: With one value per X variable: the weights 'w', loadings 'p', rotations 'ws', coefficients
            'beta' or 'VIP'. With one value per Y variable: the weights 'c', loadings 'q' or rotations 'cs'.
        :param int component: Component to plot, starting from 1. Not used for beta and VIP, which are for the whole model.
        :param bool cross_val: Plot the mean of the cross-validation rounds, with the jackknife standard errors.
        :param sigma: Number of standard errors to show.
        :param bool bar: Use bars instead of a line.
        :param xaxis: Values for the horizontal axis, such as the ppm or m/z. By default, the position of the variables.
        :param int response: Y variable for beta, starting from 1.
        :return: Plot with the model parameter.
        """
        values, error = self._parameter_values(parameter, component, response, cross_val)
        if error is not None:
            error = sigma * error

        if bar is False:
            self._lineplots(values, error=error, xaxis=xaxis)
        # To use with barplots for other types of data
        else:
            self._barplots(values, error=error, xaxis=xaxis)

        plt.xlabel("{0} Variable No".format('Y' if parameter in ['c', 'q', 'cs'] else 'X'))
        if parameter == 'VIP':
            plt.ylabel("VIP for PLS model")
        elif parameter == 'beta':
            plt.ylabel("beta for PLS model, Y variable {0}".format(response))
        else:
            plt.ylabel("{0} for PLS component {1}".format(parameter, component))
        plt.show()
        return None

    def _parameter_values(self, parameter, component, response, cross_val):
        """

        :return: Values of one of the parameters described in plot_model_parameters, and the jackknife standard errors or None
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        names = {'w': 'Weights_w', 'p': 'Loadings_p', 'ws': 'Rotations_ws', 'c': 'Weights_c', 'q': 'Loadings_q',
                 'cs': 'Rotations_cs', 'beta': 'Beta', 'VIP': 'VIP'}
        if parameter not in names:
            raise ValueError("parameter must be one of " + ', '.join(names))
        if not 1 <= component <= self.ncomps:
            raise ValueError("component must be between 1 and {0}".format(self.ncomps))
        if not 1 <= response <= self.beta_coeffs.shape[1]:
            raise ValueError("response must be between 1 and {0}".format(self.beta_coeffs.shape[1]))

        if cross_val is True:
            if self.cvParameters is None:
                raise ValueError("Run cross_validation before plotting its results")
            # The classifiers keep the results of the PLS model separately
            results = self.cvParameters.get('PLS', self.cvParameters)
            values, error = results['Mean_' + names[parameter]], results['Stdev_' + names[parameter]]
            if parameter == 'beta' and 'PLS' in self.cvParameters:
                # These have one row per Y variable in the classifiers
                values, error = values.T, error.T
        else:
            values = {'w': self.weights_w, 'p': self.loadings_p, 'ws': self.rotations_ws, 'c': self.weights_c,
                      'q': self.loadings_q, 'cs': self.rotations_cs, 'beta': self.beta_coeffs}
            values, error = self.VIP() if parameter == 'VIP' else values[parameter], None

        # One column per component, or per Y variable for beta
        column = {'beta': response, 'VIP': 1}.get(parameter, component) - 1
        values = values.reshape(len(values), -1)[:, column]
        if error is not None:
            error = error.reshape(len(error), -1)[:, column]
        return values, error
