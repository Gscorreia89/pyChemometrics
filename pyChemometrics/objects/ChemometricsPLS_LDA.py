from sklearn.base import TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from .ChemometricsPLSDA import ChemometricsPLSDA
from .ChemometricsScaler import ChemometricsScaler
from ..utils._dataframes import accept_dataframes

__author__ = 'gd2212'


class ChemometricsPLS_LDA(ChemometricsPLSDA):
    """

    ChemometricsPLS_LDA object - PLS followed by Quadratic (default) or Linear Discriminant Analysis on the PLS scores.
    The PLS model, the cross-validation and the permutation test are the same as in ChemometricsPLSDA, and only the
    classification rule changes. Classification metrics are stored under the 'DA' key.

    :param int ncomps: Number of PLS components desired.
    :param sklearn._PLS pls_algorithm: Scikit-learn PLS algorithm to use. Only PLSRegression is supported.
    :param da_algorithm: Scikit-learn QuadraticDiscriminantAnalysis or LinearDiscriminantAnalysis class, or a function
     returning a configured object.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param yscaler: Not used, as y contains class labels. Kept for compatibility.
    :type yscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param kwargs pls_type_kwargs: Keyword arguments to be passed during initialization of pls_algorithm. The defaults
        for NIPALS are tol=1e-12 and max_iter=5000, as in ChemometricsPLS.
    :raise TypeError: If the pca_algorithm or scaler objects are not of the right class.
    """

    def __init__(self, ncomps=2, pls_algorithm=PLSRegression, da_algorithm=QuadraticDiscriminantAnalysis,
                 xscaler=ChemometricsScaler(), yscaler=None, **pls_type_kwargs):
        super().__init__(ncomps=ncomps, pls_algorithm=pls_algorithm, xscaler=xscaler, **pls_type_kwargs)
        da_algorithm = da_algorithm()
        if not isinstance(da_algorithm, (LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)):
            raise TypeError("Scikit-learn discriminant analysis model please")
        if not (isinstance(yscaler, TransformerMixin) or yscaler is None):
            raise TypeError("Scikit-learn Transformer-like object or None")
        self.da_algorithm = da_algorithm

    @accept_dataframes
    def fit(self, x, y, **fit_params):
        """

        Perform model fitting on the provided x and y data and calculate basic goodness-of-fit metrics.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Vector of class labels or dummy matrix.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, n_classes].
        :param kwargs fit_params: Keyword arguments to be passed to the .fit() method of the core sklearn model.
        :return: Fitted model.
        :raise ValueError: If any problem occurs during fitting.
        """
        super().fit(x, y, **fit_params)
        self.modelParameters[self._classifier_key]['Probability'] = self.da_algorithm.predict_proba(self.scores_t)
        return self

    def __sklearn_clone__(self):
        new = super().__sklearn_clone__()
        new.da_algorithm = clone(self.da_algorithm)
        return new

    def _fit_classifier(self, y):
        self.da_algorithm.fit(self.scores_t, y)

    def _class_score(self, x):
        return self.da_algorithm.decision_function(self.transform(x))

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
        return self.da_algorithm.predict(self.transform(x))
