from sklearn.base import BaseEstimator, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression

from .ChemometricsPLSDA import ChemometricsPLSDA
from .ChemometricsScaler import ChemometricsScaler
from ..utils._dataframes import accept_dataframes

__author__ = 'gd2212'


class ChemometricsPLS_Logistic(ChemometricsPLSDA):
    """

    ChemometricsPLS_Logistic object - PLS followed by Logistic Regression on the PLS scores. The PLS model, the
    cross-validation and the permutation test are the same as in ChemometricsPLSDA, and only the
    classification rule changes. Classification metrics are stored under the 'Logistic' key.

    :param int ncomps: Number of PLS components desired.
    :param sklearn._PLS pls_algorithm: Scikit-learn PLS algorithm to use. Only PLSRegression is supported.
    :param logreg_algorithm: Scikit-learn logistic regression class, or a function returning a configured object.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param kwargs pls_type_kwargs: Keyword arguments to be passed during initialization of pls_algorithm. The defaults
        for NIPALS are tol=1e-12 and max_iter=5000, as in ChemometricsPLS.
    :raise TypeError: If the pca_algorithm or scaler objects are not of the right class.
    """

    """
    PLS - DA (y with dummy matrix) followed by Logistic Regression
    The PLS scores are provided to a logistic regression model (multinomial if there are more than 2 classes).
    Notice that the default scikit-learn LogisticRegression applies a L2 penalty. Since PLS components have orthogonal
    scores, and this is a dimensionality reduction method, regularization is not strictly necessary. To change it use,
    for example, logreg_algorithm=lambda: LogisticRegression(alpha=1e-6), or C=1e6 before scikit-learn 1.10.
    Interpretation of the model is performed as follows:
    1) Idenfitying the regression coefficients from the Logistic regression models which are relevant.
    2) Analise the PLS weight and loading vectors associated with the scores passed to the LogisticRegression model.
    """

    _classifier_key = 'Logistic'

    def __init__(self, ncomps=2, pls_algorithm=PLSRegression, logreg_algorithm=LogisticRegression,
                 xscaler=ChemometricsScaler(), **pls_type_kwargs):
        super().__init__(ncomps=ncomps, pls_algorithm=pls_algorithm, xscaler=xscaler, **pls_type_kwargs)
        logreg_algorithm = logreg_algorithm()
        if not isinstance(logreg_algorithm, BaseEstimator):
            raise TypeError("Scikit-learn LogisticRegression please")
        self.logreg_algorithm = logreg_algorithm

    @property
    def logistic_coefs(self):
        """

        Logistic regression coefficients, one per PLS component. None if the model is not fitted.
        """
        return None if self.n_classes is None else self.logreg_algorithm.coef_

    def __sklearn_clone__(self):
        new = super().__sklearn_clone__()
        new.logreg_algorithm = clone(self.logreg_algorithm)
        return new

    def _fit_classifier(self, y):
        self.logreg_algorithm.fit(self.scores_t, y)

    def _class_score(self, x):
        return self.logreg_algorithm.decision_function(self.transform(x))

    def _classifier_coefs(self):
        return self.logistic_coefs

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
        return self.logreg_algorithm.predict(self.transform(x))
