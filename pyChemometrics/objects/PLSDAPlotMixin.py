from abc import ABCMeta

import numpy as np

from .PLSPlotMixin import PLSPlotMixin


class PLSDAPlotMixin(PLSPlotMixin, metaclass=ABCMeta):
    """

    Mixin Class with the plotting methods which are only for the classifiers.

    """

    def plot_roc(self, classes=None, interactive=False, ax=None):
        """

        ROC curves of the held-out samples in cross-validation: the mean of all the rounds, with an area of one standard
        deviation around it. With a single curve, there is also a thin line for each round.

        With 2 classes, the second one in sorted order is the positive. With more there is one curve per class, against all
        the others.

        :param classes: For models with more than 2 classes, the ones to plot. By default, all of them.
        :param bool interactive: Use plotly instead of matplotlib.
        :param ax: matplotlib axes where to draw, by default in a new figure.
        :return: matplotlib axes or plotly Figure
        """
        if self.cvParameters is None:
            raise ValueError("Run cross_validation before plotting its results")
        results = self.cvParameters[self._classifier_key]
        # One row per round, and then one per class if there are more than 2
        rounds, auc = results['ROC_Rounds'], self.cvParameters['Rounds']
        names = [name for name in auc if name.startswith('AUC')]
        if len(names) == 1:
            if classes is not None:
                raise ValueError("With 2 classes there is a single ROC curve")
            curves = {'Mean': (rounds, auc['AUC']['Held-out'], 0)}
        else:
            labels = [name[len('AUC ('):-1] for name in names]
            selected = labels if classes is None else [str(label) for label in np.atleast_1d(classes)]
            unknown = [label for label in selected if label not in labels]
            if unknown:
                raise ValueError("Unknown classes: {0}. Available: {1}".format(', '.join(unknown), ', '.join(labels)))
            # The position is kept, so that the color of a class doesn't depend on the other ones in the plot
            curves = {label: (rounds[:, idx], auc[names[idx]]['Held-out'], idx)
                      for idx, label in enumerate(labels) if label in selected}
        # Not defined in test sets without samples of the class, or with nothing else
        curves = {label: (tpr[np.isfinite(values)], values[np.isfinite(values)], idx)
                  for label, (tpr, values, idx) in curves.items() if np.any(np.isfinite(values))}
        if not curves:
            raise ValueError("There are no ROC curves, because none of the test sets has samples from different classes. "
                             "Use a cross-validation method with more samples in each test set")
        figure = self._plots(interactive, ax).roc_curves(curves, 'ROC curve, held-out samples', 'False positive rate',
                                                         'True positive rate', **({} if interactive else {'ax': ax}))
        return self._finish(figure, interactive, ax)
