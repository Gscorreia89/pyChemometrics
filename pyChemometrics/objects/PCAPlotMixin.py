from abc import ABCMeta
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as st
from pyChemometrics.objects.PlotMixin import PlotMixin
from ..utils import _plot_static
from ..utils._dataframes import accept_dataframes
from ..utils._diagnostics import suggested_ncomps
from ..utils._splits import FixedSplits


class PCAPlotMixin(PlotMixin, metaclass=ABCMeta):
    """

    Mixin Class to add plotting methods to ChemometricsPCA objects if desired.

    """

    def plot_scores(self, comps=(0, 1), color=None, color_label='', labels=None, alpha=0.05, interactive=False, ax=None):
        """

        Score plot with the Hotelling T2 limit. The samples outside of it have a circle, and about 5% are expected there with
        the default alpha.

        :param comps: One or two components to plot, starting from 0
        :param color: Variable used to color points: class labels, or a continuous variable (non-integer numbers, or more than
            10 different integers)
        :param str color_label: Name of the color variable
        :param labels: Names of the samples, by default their position
        :param float alpha: Significance level of the Hotelling T2 limit
        :param bool interactive: Use plotly instead of matplotlib, to zoom and to see the name of each sample
        :param ax: matplotlib axes where to draw, by default in a new figure
        :return: matplotlib axes or plotly Figure
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        comps = self._check_comps(comps, self.scores.shape[1])
        axis_names = ["PC {0} ({1:.1%} of the variance)".format(comp + 1, self.modelParameters['VarExpRatio'][comp])
                      for comp in comps]
        return self._score_figure(self.scores, comps, axis_names, "PCA scores", color, color_label, labels, alpha,
                                  interactive, ax)

    def _variable_parameter(self, parameter, comp, response, cross_val):
        """

        :return: Values of the parameter for each variable, and their jackknife standard errors or None
        """
        if parameter != 'p':
            raise ValueError("parameter must be p, the only one available in PCA")
        if self.loadings is None:
            raise ValueError("This PCA algorithm has no loadings")
        if not cross_val:
            return self.loadings[comp], None
        if self.cvParameters is None:
            raise ValueError("Run cross_validation before plotting its results")
        return self.cvParameters['Mean_Loadings'][comp], self.cvParameters['Stdev_Loadings'][comp]

    def _component_correlation(self, comp):
        return self._loading_correlation(self.loadings[comp], self.scores[:, comp])

    def _explained_by_component(self):
        return {'X': self.modelParameters['VarExpRatio']}

    def plot_model_parameters(self, parameter='p', component=1, cross_val=False, sigma=2, bar=False, xaxis=None):

        choices = {'p': self.loadings}
        choices_cv = {'p': 'Loadings'}

        # decrement component to adjust for python indexing
        component -= 1
        if cross_val is True:
            mean = self.cvParameters['Mean_' + choices_cv[parameter]][component]
            error = sigma * self.cvParameters['Stdev_' + choices_cv[parameter]][component]
        else:
            error = None
            mean = choices[parameter][component, :]

        if bar is False:
            self._lineplots(mean, error=error, xaxis=xaxis)
        # To use with barplots for other types of data
        else:
            self._barplots(mean, error=error, xaxis=xaxis)

        plt.xlabel("Variable No")
        plt.ylabel("{0} for PCA component {1}".format(parameter, (component + 1)))
        plt.show()

        return None

    @accept_dataframes
    def scree_plot(self, x, total_comps=5, cv_method=None, groups=None):
        """

        Plot of the R2X and Q2X per number of component to aid in the selection of the component number.

        :param x: Data matrix [n samples, m variables]
        :param total_comps: Maximum number of components to fit
        :param cv_method: scikit-learn Base Cross-Validator to use, by default a random 7-fold,
            or GroupKFold if there are groups
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            kept together, so cv_method must do that too (GroupKFold, LeaveOneGroupOut...).
        :return: Figure with R2X and Q2X Goodness of fit metrics per component
        """
        # Same splits for all, so that the differences are only due to the number of components
        splits = FixedSplits(cv_method, x, groups)
        r2, q2 = np.array(list(self._goodness_by_ncomps(x, total_comps, splits))).T

        suggested = suggested_ncomps(q2)
        _plot_static.component_bars({'R2X': r2, 'Q2X': q2}, False, 'Selection of the number of components', 'R2X/Q2X', suggested)
        if suggested is None:
            print("Consider exploring a higher level of components")
        else:
            print("Q2X measure stabilizes (increase of less than 5% of previous value or decrease) "
                  "at component {0}".format(suggested))
        plt.show()

        return None

    @accept_dataframes
    def repeated_cv(self, x, total_comps=7, repeats=15, cv_method=None, groups=None):
        """

        Perform repeated cross-validation and plot Q2X values and their distribution (violin plot) per component
        number to help select the appropriate number of components.

        :param x: Data matrix [n samples, m variables]
        :param total_comps: Maximum number of components to fit
        :param repeats: Number of CV procedure repeats
        :param cv_method: scikit-learn Base Cross-Validator to use, by default a random 7-fold,
            or GroupKFold if there are groups
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            kept together, so cv_method must do that too (GroupKFold, LeaveOneGroupOut...).
        :return: Violin plot with Q2X values and distribution per component number.
        """

        q2x = np.zeros((total_comps, repeats))

        for rep in range(repeats):
            # Different splits in each repeat, but the same for all the component numbers
            splits = FixedSplits(cv_method, x, groups)
            q2x[:, rep] = [q2 for _, q2 in self._goodness_by_ncomps(x, total_comps, splits)]

        plt.figure()
        ax = sns.violinplot(data=q2x.T, palette="Set1")
        ax = sns.swarmplot(data=q2x.T, edgecolor="black", color='black')
        ax.set_xticks(range(total_comps), labels=range(1, total_comps + 1))
        plt.xlabel("Number of components")
        plt.ylabel("Q2X")
        plt.show()

        return q2x
