import numpy as np
from sklearn import metrics
from sklearn.base import ClassifierMixin

from .ChemometricsOrthogonalPLS import ChemometricsOrthogonalPLS
from .ChemometricsPLS import _nan_mean_std
from .ChemometricsScaler import ChemometricsScaler
from .PLSDAPlotMixin import PLSDAPlotMixin
from ..utils._dataframes import accept_dataframes
from ..utils._diagnostics import classification_metrics
from ..utils._splits import FixedSplits, check_groups, default_cv

__author__ = 'gscorreia89'


class ChemometricsOrthogonalPLSDA(ClassifierMixin, ChemometricsOrthogonalPLS, auto_wrap_output_keys=None):
    """

    Chemometrics Orthogonal PLS-DA object - Similar to ChemometricsOrthogonalPLS, but with extra functions to handle
    Y vectors encoding class membership and classification assessment metrics.

    Only for 2 classes, as the orthogonal PLS algorithm is for a single Y variable. The first class (in sorted order)
    is encoded as 0 and the second as 1, and a sample is assigned to the second class when its predicted Y is above
    0.5. The predictive scores therefore increase from the first to the second class.

    The results of the orthogonal PLS model are stored under the 'PLS' key of modelParameters and cvParameters, and the
    classification metrics under the 'DA' key, as in ChemometricsPLSDA.

    :param int ncomps: Total number of components: 1 predictive and ncomps - 1 orthogonal.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :raise TypeError: If the scaler object is not of the right class.
    """

    # Key under which classification metrics are stored in modelParameters and cvParameters
    _classifier_key = 'DA'

    def __init__(self, ncomps=2, xscaler=ChemometricsScaler(scale_power=1)):
        # The 0-1 coding of the classes is only mean centered
        super().__init__(ncomps=ncomps, xscaler=xscaler, yscaler=None)
        self.classes_ = None
        self.n_classes = None

    def _reset(self):
        super()._reset()
        self.classes_ = None
        self.n_classes = None

    @accept_dataframes
    def fit(self, x, y, **fit_params):
        """

        Perform model fitting on the provided x and y data and calculate basic goodness-of-fit metrics.
        Similar to scikit-learn's BaseEstimator method.

        :param x: Data matrix to fit the Orthogonal PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Class of each sample, with 2 different classes.
        :type y: numpy.ndarray, shape [n_samples]
        :return: Fitted model.
        :raise ValueError: If there aren't exactly 2 classes, or any problem occurs during fitting.
        """
        x, y = self._check_x(x), self._class_labels(y)
        classes = np.unique(y)
        if classes.size != 2:
            raise ValueError("Orthogonal PLS-DA is only available for 2 classes, and y has {0}. The algorithm is for a "
                             "single Y variable, and more classes need one for each".format(classes.size))
        # Any cross-validation results are from the previous fit
        self.cvParameters = None
        self.classes_, self.n_classes = classes, 2
        y_pls = self._numeric_y(y)
        self._fit_algorithm(x, y_pls, **fit_params)
        statistics = self._model_statistics(x, y_pls)
        # S0X stored at top level so the inherited dmodx() can find it, and also with the other results of the model
        self.modelParameters = {'S0X': statistics['S0X'], 'PLS': statistics,
                                self._classifier_key: classification_metrics(self.classes_, y, self.predict(x),
                                                                             self._class_score(x))}
        return self

    @staticmethod
    def _class_labels(y):
        """

        Convert the class information supplied by the user to a vector of labels.

        :param y: Vector of class labels, or dummy matrix with one column per class.
        :return: Class label of each sample (the column index in case of a dummy matrix).
        :rtype: numpy.ndarray, shape [n_samples]
        """
        y = np.asarray(y)
        if y.ndim > 1 and y.shape[1] > 1:
            if not (np.all(np.isin(y, [0, 1])) and np.all(y.sum(axis=1) == 1)):
                raise ValueError('Please supply a vector of class labels or a dummy matrix with a single 1 per row')
            return np.argmax(y, axis=1)
        return y.ravel()

    def _numeric_y(self, y):
        """

        Numeric version of the class labels used in the model: a column with 0 for the first class and 1 for the second.

        :raise ValueError: If y contains classes which the model does not know.
        """
        y = self._class_labels(y)
        if not np.all(np.isin(y, self.classes_)):
            raise ValueError('y contains classes not seen when fitting the model')
        return (y == self.classes_[1]).astype(float).reshape(-1, 1)

    def _class_score(self, x):
        """

        Continuous class score used to obtain the ROC curves: the predicted Y, around 0 for the first class and 1 for
        the second.
        """
        return self._predict_y(x).ravel()

    @accept_dataframes
    def predict(self, x):
        """

        Predict the class of each sample.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :return: Predicted class labels.
        :rtype: numpy.ndarray, shape [n_samples]
        :raise AttributeError: Calling the method without fitting the model before.
        """
        if self._isfitted is False:
            raise AttributeError("Model is not fitted")
        # The first class is encoded as 0 and the second as 1, and each sample gets the closest one
        return self.classes_[(self._class_score(x) > 0.5).astype(int)]

    @accept_dataframes
    def score(self, x, y, sample_weight=None):
        """

        Accuracy of the class predictions. Equivalent to the scikit-learn ClassifierMixin score method.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Class of each sample.
        :type y: numpy.ndarray, shape [n_samples]
        :param sample_weight: Optional sample weights to use in scoring.
        :type sample_weight: numpy.ndarray, shape [n_samples] or None
        :return: Proportion of samples assigned to the right class.
        :rtype: float
        """
        return metrics.accuracy_score(self._class_labels(y), self.predict(x), sample_weight=sample_weight)

    @property
    def y_scaler(self):
        return self._y_scaler

    @y_scaler.setter
    def y_scaler(self, scaler):
        """

        The Y scaler is always mean centering, as Y is the 0-1 coding of the classes. The value is ignored.
        """
        self._y_scaler = ChemometricsScaler(0, with_std=False, with_mean=True)
        self._reset()

    def _class_splits(self, x, y, cv_method, groups):
        """

        Cross-validation splits for the class labels y. The default is a random 7-fold, which is stratified by class
        only when groups are given.

        :raise ValueError: If a training set does not have both classes.
        """
        groups = check_groups(groups, len(x))
        if cv_method is None:
            cv_method = default_cv(7, groups, classes=y)
        splits = FixedSplits(cv_method, x, groups, y)
        if any(np.unique(y[train]).size != 2 for train, _ in splits.split()):
            raise ValueError('A cross-validation training set does not contain both classes. Use less splits or a '
                             'stratified method, like StratifiedKFold (or StratifiedGroupKFold if there are groups)')
        return splits

    def _selection_splits(self, x, y, cv_method, groups):
        y = self._class_labels(y)
        return self._numeric_y(y), self._class_splits(x, y, cv_method, groups)

    @accept_dataframes
    def cross_validation(self, x, y, cv_method=None, outputdist=False, groups=None):
        """

        Cross-validation method for the model. Calculates Q2, the classification metrics for the held-out samples, and
        cross-validated estimates for all model parameters.

        The results of the orthogonal PLS model are under the 'PLS' key (see ChemometricsOrthogonalPLS.cross_validation),
        and the mean and standard deviation between rounds of the classification metrics under the 'DA' key. The values of
        each round are in 'Rounds'.

        The results from any previous cross-validation are replaced, and they are removed when the model is fitted again.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Class of each sample.
        :type y: numpy.ndarray, shape [n_samples]
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            StratifiedGroupKFold if there are groups (with less folds if a class has less than 7 groups).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param bool outputdist: Output the values of every cross-validation round.
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, otherwise the results are too optimistic. cv_method must do that too
            (StratifiedGroupKFold, LeaveOneGroupOut...).
        :type groups: array-like, shape [n_samples], or None
        :return: Adds a dictionary cvParameters to the object, containing the cross validation results
        :raise TypeError: If the cv_method passed is not a scikit-learn CrossValidator object.
        :raise ValueError: If the data are invalid, or a training set does not have both classes.
        """
        if cv_method is not None and not (hasattr(cv_method, 'split') and hasattr(cv_method, 'get_n_splits')):
            raise TypeError("Scikit-learn cross-validation object please")
        x, y = self._check_x(x), self._class_labels(y)
        # Check if global model is fitted... and if not, fit it using all of X
        if self._isfitted is False:
            self.fit(x, y)
        y_pls = self._numeric_y(y)

        splits = self._class_splits(x, y, cv_method, groups)

        training, held_out = [], []

        def classify(cv_model, train, test):
            for part, samples in ((training, train), (held_out, test)):
                found = classification_metrics(self.classes_, y[samples], cv_model.predict(x[samples]),
                                               cv_model._class_score(x[samples]))
                # Use the indexes in the original samples
                found['MisclassifiedSamples'] = samples[found['MisclassifiedSamples']]
                found['ClassPredictions'] = [*zip(samples, found['ClassPredictions'])]
                part.append(found)

        pls_results = self._cross_validate(x, y_pls, splits, outputdist, classify)
        rounds = pls_results.pop('Rounds')
        names = {'Accuracy': 'Accuracy', 'Precision': 'Precision', 'Recall': 'Recall', 'F1': 'f1', 'MatthewsMCC': 'MCC',
                 '0-1Loss': '0-1Loss', 'AUC': 'AUC'}
        key, results = self._classifier_key, {}
        for metric, name in names.items():
            values = {'Training': np.array([found[metric] for found in training]),
                      'Held-out': np.array([found[metric] for found in held_out])}
            if metric != '0-1Loss':
                rounds['MCC' if metric == 'MatthewsMCC' else metric] = values
            # The AUC is not defined in test sets without samples of both classes
            results['Mean_' + name], results['Stdev_' + name] = _nan_mean_std(values['Held-out'])
            if outputdist:
                results['CV_Test' + name], results['CV_Train' + name] = values['Held-out'], values['Training']
        # One row per round, with the true positive rate in a common grid of false positive rates
        results['ROC_Rounds'] = np.array([found['ROC'][1] for found in held_out])
        results['Mean_ROC'], results['Stdev_ROC'] = _nan_mean_std(results['ROC_Rounds'])
        if outputdist:
            for part, label in ((held_out, 'Test'), (training, 'Train')):
                results['CV_' + label + 'ROC'] = [found['ROC'] for found in part]
                results['CV_' + label + 'ConfusionMatrix'] = [found['ConfusionMatrix'] for found in part]
                results['CV_' + label + 'SamplePrediction'] = [found['ClassPredictions'] for found in part]
                results['CV_' + label + 'Misclassifiedsamples'] = [found['MisclassifiedSamples'] for found in part]

        self.cvParameters = {'PLS': pls_results, key: results, 'Rounds': rounds,
                             'Held_Out_Scores_t': pls_results.pop('Held_Out_Scores_t')}
        return None

    _permutation_metrics = ('Q2Y', 'AUC', 'f1', 'Accuracy')

    @accept_dataframes
    def permutation_test(self, x, y, nperms=1000, cv_method=None, groups=None):
        """

        Permutation test for the classifier. Outputs permuted null distributions for model performance metrics (Q2Y, AUC,
        accuracy, f1, ...) and most model parameters, with p-values for Q2Y, AUC, f1 and Accuracy.

        The model is fitted and cross-validated with the classes in a random order, many times. The observed values are
        calculated with the same cv_method and groups as the permuted ones, and returned under the 'Observed' key.

        With groups, whole groups exchange their classes, instead of the samples. The replicates of a subject are not
        independent, and shuffling them separately gives p-values which are too small.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Class of each sample.
        :type y: numpy.ndarray, shape [n_samples]
        :param int nperms: Number of permutations to perform.
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            StratifiedGroupKFold if there are groups (with less folds if a class has less than 7 groups).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param groups: Group of each sample, as in cross_validation. All the samples of a group must have the same class.
        :type groups: array-like, shape [n_samples], or None
        :return: Permuted null distributions (with the observed metrics under 'Observed'), and the permutation p-values.
        :rtype: tuple of 2 dict
        """
        return super().permutation_test(x, y, nperms=nperms, cv_method=cv_method, groups=groups)

    def _permutation_y(self, y):
        return self._class_labels(y)

    def _permutation_values(self):
        values = super()._permutation_values()
        results = self.cvParameters[self._classifier_key]
        for name in ('Accuracy', 'f1', 'Precision', 'Recall', '0-1Loss', 'AUC'):
            values[name] = float(results['Mean_' + name])
        return values

    # The ROC curves of the held-out samples, drawn from cvParameters in the same way as for the PLS classifiers
    plot_roc = PLSDAPlotMixin.plot_roc

    def __sklearn_clone__(self):
        new = super().__sklearn_clone__()
        new.classes_ = None
        new.n_classes = None
        return new
