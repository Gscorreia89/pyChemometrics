from copy import deepcopy

import numpy as np
from sklearn import metrics
from sklearn.base import TransformerMixin, ClassifierMixin, clone
from sklearn.cross_decomposition import PLSRegression

from .ChemometricsPLS import (NIPALS_DEFAULTS, ChemometricsPLS, _inner_relations, _mean_per_sample, _nan_mean_std, _permutation_pvalue,
                              _r2_held_out, _tss)
from .ChemometricsScaler import ChemometricsScaler
from .PLSDAPlotMixin import PLSDAPlotMixin
from ..utils._dataframes import accept_dataframes
from ..utils._diagnostics import classification_metrics, sample_position
from ..utils._splits import FixedSplits, check_groups, check_same_y, default_cv, jackknife_se, permute_y

__author__ = 'gd2212'


class ChemometricsPLSDA(ClassifierMixin, PLSDAPlotMixin, ChemometricsPLS, auto_wrap_output_keys=None):
    """

    Chemometrics PLS-DA object - Similar to ChemometricsPLS, but with extra functions to handle
    Y vectors encoding class membership and classification assessment metrics.

    :param int ncomps: Number of PLS components desired.
    :param sklearn._PLS pls_algorithm: Scikit-learn PLS algorithm to use. Only PLSRegression is supported.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param yscaler: Scaler object for the Y data vector/matrix.
    :type yscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param kwargs pls_type_kwargs: Keyword arguments to be passed during initialization of pls_algorithm. The defaults
        for NIPALS are tol=1e-12 and max_iter=5000, as in ChemometricsPLS.
    :raise TypeError: If the pca_algorithm or scaler objects are not of the right class.
    """

    """
    PLS-DA (y with dummy matrix), where the predicted y from PLS response is converted into a class membership 
    prediction using the scores and a simple rule (proximity to class centroid in score space, calculated in training).
    
    The underlying PLS model is exactly the same as standard PLS, and this objects inherits from ChemometricsPLS, the main 
    difference in the PLS algorithm is the automated generation of dummy Y matrices. 
    See:
    - Indhal et. al., From dummy regression to prior probabilities in PLS-DA, Journal of Chemometrics, 2007
    - Barker, Matthew, Rayens, William, Partial least squares for discrimination, Journal of Chemometrics, 2003
    - Brereton, Richard G. Lloyd, Gavin R., Partial least squares discriminant analysis: Taking the magic away, 
    Journal of Chemometrics, 2014
    Model performance metrics employed are the Q2Y, Area under the curve and ROC curves, f1 measure, balanced accuracy,
    precision, recall, confusion matrices and 0-1 loss. Although the Q2Y is seen, specific metrics for
    classification problems are recommended.

    Subclasses can replace the classification rule, keeping the PLS model and all the validation code, by overriding
    _fit_classifier, _class_score and predict (see ChemometricsPLS_Logistic and ChemometricsPLS_LDA).
    """

    # Key under which classification metrics are stored in modelParameters and cvParameters
    _classifier_key = 'DA'

    def __init__(self, ncomps=2, pls_algorithm=PLSRegression,
                 xscaler=ChemometricsScaler(scale_power=1), **pls_type_kwargs):
        """

        :param ncomps:
        :param pls_algorithm:
        :param logreg_algorithm:
        :param xscaler:
        :param pls_type_kwargs:
        """
        try:
            # Perform the check with is instance but avoid abstract base class runs.
            pls_algorithm = pls_algorithm(ncomps, scale=False, **{**NIPALS_DEFAULTS, **pls_type_kwargs})
            if not isinstance(pls_algorithm, PLSRegression):
                raise TypeError("Only PLSRegression is supported as the pls_algorithm")
            if not (isinstance(xscaler, TransformerMixin) or xscaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")

            # 2 blocks of data = two scaling options in PLS but here...
            if xscaler is None:
                xscaler = ChemometricsScaler(0, with_std=False)

            # Secretly declared here so calling methods from parent ChemometricsPLS class is possible
            self._y_scaler = ChemometricsScaler(0, with_std=False, with_mean=True)
            # Force y_scaling scaling to false, as this will be handled by the provided scaler or not
            # in PLS_DA/Logistic/LDA the y scaling is not used anyway,
            # but the interface is respected nevertheless

            self.pls_algorithm = pls_algorithm
            self.classes_ = None
            self.class_means = None
            self._ncomps = ncomps
            # Keep an unfitted copy, so that fitting never changes the scaler of another model (or the default one)
            self._x_scaler = clone(xscaler, safe=False)
            self._reset()

        except TypeError as terp:
            raise terp

    @accept_dataframes
    def fit(self, x, y, **fit_params):
        """

        Perform model fitting on the provided x and y data and calculate basic goodness-of-fit metrics.
        Similar to scikit-learn's BaseEstimator method.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features].
        :param kwargs fit_params: Keyword arguments to be passed to the .fit() method of the core sklearn model.
        :return: Fitted model.
        :raise ValueError: If any problem occurs during fitting.
        """
        try:
            # Any cross-validation results are from the previous fit
            self.cvParameters = None

            # Not so important as don't expect a user applying a single x variable to a multivariate regression
            # method, but for consistency/testing purposes
            if x.ndim == 1:
                x = x.reshape(-1, 1)
            # Scaling for the classifier setting proceeds as usual for the X block
            xscaled = self.x_scaler.fit_transform(x)

            # On the fly detection of binary vs multiclass classification, and of dummy matrices
            # From here on y is a vector of class labels, and y_pls its numeric version, as used by the PLS algorithm:
            # a single 0-1 column for 2 classes, or a dummy matrix with one column per class
            # If the user wants OneVsRest, etc, provide a different binary labelled y vector to use it instead.
            y, self.classes_ = self._class_labels(y)
            self.n_classes = self.classes_.size
            if self.n_classes < 2:
                raise ValueError('At least 2 classes are required')
            y_pls = self._encode_y(y)
            y_scaled = self.y_scaler.fit_transform(y_pls)

            # The PLS algorithm either gets a single vector in binary classification or a
            # Dummy matrix for the multiple classification case

            self._set_centers(xscaled, y_scaled)
            self.pls_algorithm.fit(xscaled, y_scaled, **fit_params)

            # Expose the model parameters - Same as in ChemometricsPLS
            self.loadings_p = self.pls_algorithm.x_loadings_
            self.loadings_q = self.pls_algorithm.y_loadings_
            self.weights_w = self.pls_algorithm.x_weights_
            self.weights_c = self.pls_algorithm.y_weights_
            self.rotations_ws = self.pls_algorithm.x_rotations_
            self.scores_t = self.pls_algorithm.x_scores_
            self.scores_u = self.pls_algorithm.y_scores_
            self.rotations_cs, self.b_u, self.b_t = _inner_relations(y_scaled - self._y_center, self.scores_t,
                                                                     self.weights_c, self.loadings_q)
            self.beta_coeffs = self.pls_algorithm.coef_.T

            # Get the mean score per class to use in prediction
            # To use im a simple rule on how to turn PLS prediction into a classifier for multiclass PLS-DA
            self.class_means = np.array([self.scores_t[y == label].mean(axis=0) for label in self.classes_])
            self._fit_classifier(y)

            # Needs to come here for the method shortcuts down the line to work...
            self._isfitted = True

            # Calculate RSSy/RSSx, R2Y/R2X
            # Method inheritance from parent, as in this case we really want the "PLS" only metrics
            R2Y = ChemometricsPLS.score(self, x=x, y=y_pls, block_to_score='y')
            R2X = ChemometricsPLS.score(self, x=x, y=y_pls, block_to_score='x')

            class_metrics = self._class_metrics(y, self.predict(x), self._class_score(x))

            # Obtain residual sum of squares for whole data set and per component
            # Same as Chemometrics PLS, this is so we can use VIP's and other metrics as usual
            cm_fit = self._cummulativefit(x, y_pls)

            resid_ssx = self._residual_ssx(x)
            self._training_position = sample_position(self.transform(x), resid_ssx)
            s0 = self._residual_sd(resid_ssx)

            # Assemble the dictionary for storing the model parameters
            # S0X stored at top level so inherited dmodx() can find it, and also in PLS sub-dict
            self.modelParameters = {'S0X': s0,
                                    'PLS': {'R2Y': R2Y, 'R2X': R2X, 'SSX': cm_fit['SSX'], 'SSY': cm_fit['SSY'],
                                            'SSVX': _tss(self._scale_x(x)),
                                            'SSXcomp': cm_fit['SSXcomp'], 'SSYcomp': cm_fit['SSYcomp'],
                                            'S0X': s0},
                                    self._classifier_key: class_metrics}
            return self

        except ValueError as verr:
            raise verr

    @staticmethod
    def _class_labels(y):
        """

        Convert the class information supplied by the user to a vector of labels.

        :param y: Vector of class labels or dummy matrix, with one column per class.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, n_classes]
        :return: Class label of each sample (the column index in case of a dummy matrix) and sorted unique labels.
        :rtype: tuple of numpy.ndarray, shape [[n_samples], [n_classes]]
        :raise ValueError: If y is a matrix but not a valid dummy matrix.
        """
        y = np.asarray(y)
        if y.ndim > 1 and y.shape[1] > 1:
            if not (np.all(np.isin(y, [0, 1])) and np.all(y.sum(axis=1) == 1)):
                raise ValueError('Please supply a vector of class labels or a dummy matrix with a single 1 per row')
            return np.argmax(y, axis=1), np.arange(y.shape[1])
        y = y.ravel()
        return y, np.unique(y)

    def _encode_y(self, y):
        """

        Numeric version of the class labels used in the PLS model. Columns always follow the classes seen during
        fitting, even when some of these are not present in y.

        :param numpy.ndarray y: Vector of class labels or dummy matrix.
        :return: A single 0-1 column for 2 classes, or a dummy matrix for more than 2.
        :rtype: numpy.ndarray, shape [n_samples, 1] or [n_samples, n_classes]
        :raise ValueError: If y contains classes which the model does not know.
        """
        y, labels = self._class_labels(y)
        if not np.all(np.isin(labels, self.classes_)):
            raise ValueError('y contains classes not seen when fitting the model')
        dummy = (y[:, np.newaxis] == self.classes_).astype(float)
        return dummy if self.n_classes > 2 else dummy[:, [1]]

    def _fit_classifier(self, y):
        """

        Hook to fit a classifier on the PLS scores. Nothing else is required for PLS-DA.

        :param numpy.ndarray y: Vector of class labels.
        """

    def _class_score(self, x):
        """

        Continuous class score used to obtain the ROC curves.

        :param numpy.ndarray x: Data matrix.
        :return: Score for the second class in binary classification, or one column per class.
        :rtype: numpy.ndarray, shape [n_samples] or [n_samples, n_classes]
        """
        return ChemometricsPLS.predict(self, x)

    def _classifier_coefs(self):
        """

        Coefficients of the classifier fitted on the PLS scores, if there are any.

        :return: None or numpy.ndarray, shape [n_functions, n_comps]
        """
        return None

    def _class_metrics(self, y, y_pred, class_score):
        """

        Classification metrics. In binary classification the second class (in sorted order) is the positive one,
        for more classes precision, recall and f1 are weighted averages, and there is one ROC curve per class.

        :param numpy.ndarray y: Vector with the true class labels.
        :param numpy.ndarray y_pred: Vector with the predicted class labels.
        :param numpy.ndarray class_score: Output from _class_score.
        :return: Dictionary with the classification metrics. ROC and AUC are NaN where a class, or all the others,
            are missing from y, as these are not defined in that case.
        :rtype: dict
        """
        return classification_metrics(self.classes_, y, y_pred, class_score)

    @accept_dataframes
    def fit_transform(self, x, y, **fit_params):
        """

        Fit a model to supplied data and return the scores. Equivalent to scikit-learn's TransformerMixin method.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features].
        :param kwargs fit_params: Optional keyword arguments to be passed to the pls_algorithm .fit() method.
        :return: Latent Variable scores (T) for the X matrix and for the Y vector/matrix (U).
        :rtype: tuple of numpy.ndarray, shape [[n_tscores], [n_uscores]]
        :raise ValueError: If any problem occurs during fitting.
        """

        try:
            # Self explanatory - the scaling and sorting out of the Y vector will be handled inside
            self.fit(x, y, **fit_params)
            return self.transform(x, y)

        except ValueError as verr:
            raise verr

    @accept_dataframes
    def transform(self, x=None, y=None):
        """

        Calculate the scores of any samples from the original data. Equivalent to sklearn's TransformerMixin method.

        With x and y, the result is the same as scores_t and scores_u for the samples used to fit the model. The U scores
        of each component are from the part of Y which is left after the previous components, and that part depends on the
        T scores, so the U scores need both x and y.

        With y only, the result is YC*, the projection of Y which is used to predict X from Y. These are not the U scores,
        although with a single Y variable the first component of both is proportional to Y.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Data matrix: class labels or dummy matrix.
        :type y: numpy.ndarray, shape [n_samples, n_features] or None
        :return: T scores if only x is provided, T and U scores for x and y, or YC* if only y is provided.
        :rtype: numpy.ndarray, shape [n_samples, n_comps], or tuple with 2 of them
        :raise ValueError: If dimensions of input data are mismatched.
        :raise AttributeError: When calling the method before the model is fitted.
        """

        try:
            # Check if model is fitted
            if self._isfitted is True:
                # With X and Y, the scores of both
                if (x is not None) and (y is not None):
                    if x.ndim == 1:
                        x = x.reshape(-1, 1)
                    scores_t = np.dot(self._scale_x(x), self.rotations_ws)
                    return scores_t, self._u_scores(scores_t, self._scale_y(self._encode_y(y)))
                # If nothing is passed at all, complain and do nothing
                elif (x is None) and (y is None):
                    raise ValueError("Provide one of the data blocks, x or y")
                # If only Y is given, return its projection YC*
                elif x is None:
                    # y can be a vector of class labels or a dummy matrix. It is possible for the model to be fitted to
                    # a larger number of classes than what is being passed here
                    y = self._scale_y(self._encode_y(y))
                    # Taking advantage of rotations_y
                    # Otherwise this would be the full calculation Y*C*pinv(Q'C)
                    return np.dot(y, self.rotations_cs)

                # If X is given, return T
                elif y is None:
                    # Comply with the sklearn scaler behaviour and X scaling - business as usual
                    if x.ndim == 1:
                        x = x.reshape(-1, 1)
                    xscaled = self._scale_x(x)
                    # Taking advantage of the rotation_x
                    # Otherwise this would be the full calculation T = X*W*pinv(P'W)
                    T = np.dot(xscaled, self.rotations_ws)
                    return T
            else:
                raise AttributeError('Model not fitted')
        except ValueError as verr:
            raise verr
        except AttributeError as atter:
            raise atter

    @accept_dataframes
    def inverse_transform(self, t=None, u=None):
        """

        Transform scores to the original data space using their corresponding loadings.
        Same logic as in scikit-learn's TransformerMixin method.

        :param t: T scores corresponding to the X data matrix.
        :type t: numpy.ndarray, shape [n_samples, n_comps] or None
        :param u: Y scores corresponding to the Y data vector/matrix.
        :type u: numpy.ndarray, shape [n_samples, n_comps] or None
        :return x: X Data matrix in the original data space.
        :rtype: numpy.ndarray, shape [n_samples, n_features] or None
        :return y: Y Data matrix in the original data space.
        :rtype: numpy.ndarray, shape [n_samples, n_features] or None
        :raise ValueError: If dimensions of input data are mismatched.
        :raise AttributeError: When calling the method before the model is fitted.
        """
        try:
            if not self._isfitted:
                raise AttributeError('Model is not fitted')
            else:
                if t is not None and u is not None:
                    raise ValueError("Provide only one of t and u, not both")
                # If nothing is passed at all, complain and do nothing
                elif t is None and u is None:
                    raise ValueError("Provide the scores to transform, t or u")
                # If T is given, return U
                elif t is not None:
                    # Calculate X from T using X = TP'
                    xpred = np.dot(t, self.loadings_p.T)
                    if self.x_scaler is not None:
                        xscaled = self._unscale_x(xpred)
                    else:
                        xscaled = xpred

                    return xscaled

                # If U is given, return T
                # This might be a bit weird in dummy matrices/etc, but kept here for "symmetry" with
                # parent ChemometricsPLS implementation
                elif u is not None:
                    # Calculate Y from U - using Y = UQ'
                    ypred = np.dot(u, self.loadings_q.T)
                    return ypred

        except ValueError as verr:
            raise verr

    @accept_dataframes
    def score(self, x, y, sample_weight=None):
        """

        Predict and calculate the R2 for the model using one of the data blocks (X or Y) provided.
        Equivalent to the scikit-learn ClassifierMixin score method.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features] or None
        :param str block_to_score: Which of the data blocks (X or Y) to calculate the R2 goodness of fit.
        :param sample_weight: Optional sample weights to use in scoring.
        :type sample_weight: numpy.ndarray, shape [n_samples] or None
        :return R2Y: The model's R2Y, calculated by predicting Y from X and scoring.
        :rtype: float
        :return R2X: The model's R2X, calculated by predicting X from Y and scoring.
        :rtype: float
        :raise ValueError: If block to score argument is not acceptable or date mismatch issues with the provided data.
        """
        try:
            return metrics.accuracy_score(self._class_labels(y)[0], self.predict(x), sample_weight=sample_weight)
        except ValueError as verr:
            raise verr

    @accept_dataframes
    def predict(self, x):
        """

        Predict the values in one data block using the other. Same as its scikit-learn's RegressorMixin namesake method.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features] or None
        :return: Predicted data block (X or Y) obtained from the other data block.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        :raise ValueError: If no data matrix is passed, or dimensions mismatch issues with the provided data.
        :raise AttributeError: Calling the method without fitting the model before.
        """

        try:
            if self._isfitted is False:
                raise AttributeError("Model is not fitted")

            # The first class is encoded as 0 and the second as 1
            if self.n_classes == 2:
                y_pred = ChemometricsPLS.predict(self, x)
                class_pred = self.classes_[np.argmin(np.abs(y_pred - np.array([0, 1])), axis=1)]

            else:
                # Euclidean distance to mean of class for multiclass PLS-DA
                # project X onto T - so then we can get
                pred_scores = self.transform(x)
                # prediction rule - find the closest class mean (centroid) for each sample in the score space
                closest_class_mean = lambda x: np.argmin(np.linalg.norm((x - self.class_means), axis=1))
                class_pred = self.classes_[np.apply_along_axis(closest_class_mean, axis=1, arr=pred_scores)]
            return class_pred

        except ValueError as verr:
            raise verr
        except AttributeError as atter:
            raise atter

    def _reset(self):
        super()._reset()
        self.n_classes = None

    @property
    def y_scaler(self):
        try:
            return self._y_scaler
        except AttributeError as atre:
            raise atre

    @y_scaler.setter
    def y_scaler(self, scaler):
        """

        Setter for the Y data block scaler.

        :param scaler: The object which will handle data scaling.
        :type scaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None
        :raise AttributeError: If there is a problem changing the scaler and resetting the model.
        :raise TypeError: If the new scaler provided is not a valid object.
        """
        try:
            # ignore the value -
            self._y_scaler = ChemometricsScaler(0, with_std=False, with_mean=True)
            self._isfitted = False
            return None

        except AttributeError as atre:
            raise atre
        except TypeError as typerr:
            raise typerr

    @accept_dataframes
    def cross_validation(self, x, y, cv_method=None, outputdist=False, groups=None, **crossval_kwargs):
        """

        Cross-validation method for the model. Calculates Q2 and cross-validated estimates for all model parameters.

        Q2Y and Q2X are 1 - PRESS/SS, with both sums over the values in the test sets, in the scale of the respective
        training set. SS is the variation around the mean of the whole dataset. The R2Y and R2X of the held-out samples of
        each round (MeanR2Y_Test, MeanR2X_Test, Rounds) are instead around the mean of the training samples of that
        round, which uses nothing from the held-out ones.

        The results from any previous cross-validation are replaced, and they are removed when the model is fitted again.

        The ``Stdev_`` values of the model parameters (loadings, weights, rotations, coefficients and VIP) are Martens jackknife standard errors, to be used
        as their uncertainty. For the performance metrics, these are standard deviations between cross-validation rounds.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features]
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            StratifiedGroupKFold if there are groups (with less folds if a class has less than 7 groups).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param bool outputdist: Output the whole distribution for. Useful when ShuffleSplit or CrossValidators other than KFold.
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, otherwise the results are too optimistic. cv_method must do that too
            (StratifiedGroupKFold, LeaveOneGroupOut...).
        :type groups: array-like, shape [n_samples], or None
        :param kwargs crossval_kwargs: Keyword arguments to be passed to the sklearn.Pipeline during cross-validation
        :return:
        :rtype: dict
        :raise TypeError: If the cv_method passed is not a scikit-learn CrossValidator object.
        :raise ValueError: If the x and y data matrices are invalid.
        """

        try:
            if cv_method is not None and not (hasattr(cv_method, 'split') and hasattr(cv_method, 'get_n_splits')):
                raise TypeError("Scikit-learn cross-validation object please")

            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False or self.loadings_p is None:
                self.fit(x, y)

            # Make a copy of the object, to ensure the internal state of the object is not modified during
            # the cross_validation method call
            cv_pipeline = deepcopy(self)
            # The parameters of each round are compared with those from all the samples in x and y, which might not be the
            # data used to fit this model
            full_model = deepcopy(self)
            full_model.fit(x, y, **crossval_kwargs)
            if x.ndim > 1:
                x_nvars = x.shape[1]
            else:
                x_nvars = 1

            # Vector of class labels, and its numeric version for the PLS part: a single column for 2 classes or
            # a dummy matrix for more
            y = self._class_labels(y)[0]
            y_pls = full_model._encode_y(y)
            y_nvars = y_pls.shape[1]

            groups = check_groups(groups, len(x))
            if cv_method is None:
                cv_method = default_cv(7, groups, classes=y)
            splits = FixedSplits(cv_method, x, groups, y)
            # Number of splits
            ncvrounds = splits.get_n_splits()

            # Initialize list structures to contain the fit
            cv_loadings_p = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_loadings_q = np.zeros((ncvrounds, y_nvars, self.ncomps))
            cv_weights_w = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_weights_c = np.zeros((ncvrounds, y_nvars, self.ncomps))
            cv_train_scores_t = list()
            cv_train_scores_u = list()

            # CV test scores more informative for ShuffleSplit than KFold but kept here anyway
            cv_test_scores_t = list()
            cv_test_scores_u = list()
            cv_train_idx = list()
            cv_test_idx = list()

            cv_rotations_ws = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_rotations_cs = np.zeros((ncvrounds, y_nvars, self.ncomps))
            cv_betacoefs = np.zeros((ncvrounds, y_nvars, x_nvars))
            cv_vipsw = np.zeros((ncvrounds, x_nvars))
            cv_coefs = list()

            cv_trainprecision = np.zeros(ncvrounds)
            cv_trainrecall = np.zeros(ncvrounds)
            cv_trainaccuracy = np.zeros(ncvrounds)
            cv_trainauc = np.zeros((ncvrounds, y_nvars))
            cv_trainmatthews_mcc = np.zeros(ncvrounds)
            cv_trainzerooneloss = np.zeros(ncvrounds)
            cv_trainf1 = np.zeros(ncvrounds)
            cv_trainclasspredictions = list()
            cv_trainroc_curve = list()
            cv_trainconfusionmatrix = list()
            cv_trainmisclassifiedsamples = list()

            cv_testprecision = np.zeros(ncvrounds)
            cv_testrecall = np.zeros(ncvrounds)
            cv_testaccuracy = np.zeros(ncvrounds)
            cv_testauc = np.zeros((ncvrounds, y_nvars))
            cv_testmatthews_mcc = np.zeros(ncvrounds)
            cv_testzerooneloss = np.zeros(ncvrounds)
            cv_testf1 = np.zeros(ncvrounds)
            cv_testclasspredictions = list()
            cv_testroc_curve = list()
            cv_testconfusionmatrix = list()
            cv_testmisclassifiedsamples = list()

            # Initialise predictive residual sum of squares variable (for whole CV routine)
            pressy = 0
            pressx = 0

            # Sum of Squares of the same test set values around the mean of the whole dataset. It is obtained in each round
            # because every training set has its own scaling, which is also the one of the PRESS, and some methods
            # (like ShuffleSplit) don't test every sample exactly once
            ssy = 0
            ssx = 0

            # As assessed in the test set..., opposed to PRESS
            R2X_training = np.zeros(ncvrounds)
            R2Y_training = np.zeros(ncvrounds)
            # R2X and R2Y assessed in the test set
            R2X_test = np.zeros(ncvrounds)
            R2Y_test = np.zeros(ncvrounds)

            for cvround, train_testidx in enumerate(splits.split()):
                # split the data explicitly
                train = train_testidx[0]
                test = train_testidx[1]

                # Check dimensions for the indexing
                ytrain = y[train]
                ytest = y[test]
                if x_nvars == 1:
                    xtrain = x[train]
                    xtest = x[test]
                else:
                    xtrain = x[train, :]
                    xtest = x[test, :]

                if np.unique(ytrain).size != full_model.n_classes:
                    raise ValueError('A cross-validation training set does not contain all the classes. '
                                     'Use less splits or a stratified method, like StratifiedKFold (or StratifiedGroupKFold '
                                     'if there are groups)')

                cv_pipeline.fit(xtrain, ytrain, **crossval_kwargs)
                # Prepare the scaled X and Y test data

                # Comply with the sklearn scaler behaviour
                if xtest.ndim == 1:
                    xtest = xtest.reshape(-1, 1)
                    xtrain = xtrain.reshape(-1, 1)
                # Fit the training data


                xtest_scaled = cv_pipeline._scale_x(xtest)

                R2X_training[cvround] = ChemometricsPLS.score(cv_pipeline, xtrain, y_pls[train], 'x')
                R2Y_training[cvround] = ChemometricsPLS.score(cv_pipeline, xtrain, y_pls[train], 'y')

                yplstest = y_pls[test]
                ytest_scaled = cv_pipeline._scale_y(yplstest)

                # Use super here  for Q2
                ypred = ChemometricsPLS.predict(cv_pipeline, x=xtest, y=None)
                xpred = ChemometricsPLS.predict(cv_pipeline, x=None, y=yplstest)

                xpred = cv_pipeline._scale_x(xpred)
                ypred = cv_pipeline._scale_y(ypred)

                curr_pressx = np.sum(np.square(xtest_scaled - xpred))
                curr_pressy = np.sum(np.square(ytest_scaled - ypred))

                # Around the mean of the training samples, which uses nothing from the held-out ones
                R2X_test[cvround] = _r2_held_out(xtest_scaled, xpred, cv_pipeline._scale_x(xtrain))
                R2Y_test[cvround] = _r2_held_out(ytest_scaled, ypred, cv_pipeline._scale_y(y_pls[train]))

                pressx += curr_pressx
                pressy += curr_pressy
                ssx += np.sum(np.square(xtest_scaled - np.mean(cv_pipeline._scale_x(x), axis=0)))
                ssy += np.sum(np.square(ytest_scaled - np.mean(cv_pipeline._scale_y(y_pls), axis=0)))

                # Scores of this fold, for the samples used in training and for the held out samples
                cv_train_scores_t.append(cv_pipeline.scores_t)
                cv_train_scores_u.append(cv_pipeline.scores_u)
                cv_test_scores_t.append(ChemometricsPLS.transform(cv_pipeline, xtest))
                cv_test_scores_u.append(cv_pipeline._u_scores(cv_test_scores_t[-1], ytest_scaled))
                cv_train_idx.append(train)
                cv_test_idx.append(test)

                cv_loadings_p[cvround, :, :] = cv_pipeline.loadings_p
                cv_loadings_q[cvround, :, :] = cv_pipeline.loadings_q
                cv_weights_w[cvround, :, :] = cv_pipeline.weights_w
                cv_weights_c[cvround, :, :] = cv_pipeline.weights_c
                cv_rotations_ws[cvround, :, :] = cv_pipeline.rotations_ws
                cv_rotations_cs[cvround, :, :] = cv_pipeline.rotations_cs
                cv_betacoefs[cvround, :, :] = cv_pipeline.beta_coeffs.T
                cv_vipsw[cvround, :] = cv_pipeline.VIP()
                cv_coefs.append(cv_pipeline._classifier_coefs())

                # Training metrics
                train_metrics = cv_pipeline.modelParameters[self._classifier_key]
                cv_trainaccuracy[cvround] = train_metrics['Accuracy']
                cv_trainprecision[cvround] = train_metrics['Precision']
                cv_trainrecall[cvround] = train_metrics['Recall']
                cv_trainauc[cvround, :] = train_metrics['AUC']
                cv_trainf1[cvround] = train_metrics['F1']
                cv_trainmatthews_mcc[cvround] = train_metrics['MatthewsMCC']
                cv_trainzerooneloss[cvround] = train_metrics['0-1Loss']

                # Check this indexes, same as CV scores
                cv_trainmisclassifiedsamples.append(
                    train[train_metrics['MisclassifiedSamples']])
                cv_trainclasspredictions.append(
                    [*zip(train, train_metrics['ClassPredictions'])])

                cv_trainroc_curve.append(train_metrics['ROC'])
                cv_trainconfusionmatrix.append(train_metrics['ConfusionMatrix'])

                # Test metrics
                y_pred = cv_pipeline.predict(xtest)
                test_metrics = cv_pipeline._class_metrics(ytest, y_pred, cv_pipeline._class_score(xtest))
                cv_testaccuracy[cvround] = test_metrics['Accuracy']
                cv_testprecision[cvround] = test_metrics['Precision']
                cv_testrecall[cvround] = test_metrics['Recall']
                cv_testauc[cvround, :] = test_metrics['AUC']
                cv_testf1[cvround] = test_metrics['F1']
                cv_testmatthews_mcc[cvround] = test_metrics['MatthewsMCC']
                cv_testzerooneloss[cvround] = test_metrics['0-1Loss']
                cv_testroc_curve.append(test_metrics['ROC'])
                cv_testconfusionmatrix.append(test_metrics['ConfusionMatrix'])
                # Use the indexes in the original samples
                cv_testmisclassifiedsamples.append(test[test_metrics['MisclassifiedSamples']])
                cv_testclasspredictions.append([*zip(test, y_pred)])

            # Do a proper investigation on how to get CV scores decently
            # Align model parameters to account for sign indeterminacy.
            # The criteria here used is to select the sign that gives a more similar profile (by L1 distance) to the loadings from
            # on the model fitted with the whole data. Any other parameter can be used, but since the loadings in X capture
            # the covariance structure in the X data block, in theory they should have more pronounced features even in cases of
            # null X-Y association, making the sign flip more resilient.
            cv_signs = np.ones((ncvrounds, self.ncomps))
            for cvround in range(0, ncvrounds):
                for currload in range(0, self.ncomps):
                    # evaluate based on loadings _p
                    choice = np.argmin(
                        np.array([np.sum(np.abs(full_model.loadings_p[:, currload] - cv_loadings_p[cvround, :, currload])),
                                  np.sum(np.abs(
                                      full_model.loadings_p[:, currload] - cv_loadings_p[cvround, :, currload] * -1))]))
                    if choice == 1:
                        cv_signs[cvround, currload] = -1
                        cv_loadings_p[cvround, :, currload] = -1 * cv_loadings_p[cvround, :, currload]
                        cv_loadings_q[cvround, :, currload] = -1 * cv_loadings_q[cvround, :, currload]
                        cv_weights_w[cvround, :, currload] = -1 * cv_weights_w[cvround, :, currload]
                        cv_weights_c[cvround, :, currload] = -1 * cv_weights_c[cvround, :, currload]
                        cv_rotations_ws[cvround, :, currload] = -1 * cv_rotations_ws[cvround, :, currload]
                        cv_rotations_cs[cvround, :, currload] = -1 * cv_rotations_cs[cvround, :, currload]

            # Apply the same signs to the scores, and pair each row with its sample index. One list per CV round.
            cv_train_scores_t, cv_train_scores_u, cv_test_scores_t, cv_test_scores_u = (
                [[*zip(idx, scores * signs)] for idx, scores, signs in zip(indices, cv_scores, cv_signs)]
                for indices, cv_scores in ((cv_train_idx, cv_train_scores_t), (cv_train_idx, cv_train_scores_u),
                                           (cv_test_idx, cv_test_scores_t), (cv_test_idx, cv_test_scores_u)))

            # Calculate Q-squareds
            q_squaredy = 1 - (pressy / ssy)
            q_squaredx = 1 - (pressx / ssx)

            # The R2 is not defined if the held-out values are all equal to the training mean
            mean_r2x_test, stdev_r2x_test = _nan_mean_std(R2X_test)
            mean_r2y_test, stdev_r2y_test = _nan_mean_std(R2Y_test)

            def standard_error(cv_values, full_value):
                return jackknife_se(cv_values, full_value, x.shape[0], [len(idx) for idx in cv_train_idx])

            # Store everything...
            key = self._classifier_key
            self.cvParameters = {'PLS': {'Q2X': q_squaredx, 'Q2Y': q_squaredy,
                                         'MeanR2X_Training': np.mean(R2X_training),
                                         'MeanR2Y_Training': np.mean(R2Y_training),
                                         'StdevR2X_Training': np.std(R2X_training),
                                         'StdevR2Y_Training': np.std(R2Y_training),
                                         'MeanR2X_Test': mean_r2x_test,
                                         'MeanR2Y_Test': mean_r2y_test,
                                         'StdevR2X_Test': stdev_r2x_test,
                                         'StdevR2Y_Test': stdev_r2y_test}, key: {}}
            # One value per round for each metric. With more than 2 classes there is one AUC per class
            auc_names = ['AUC'] if full_model.n_classes == 2 else ['AUC ({0})'.format(c) for c in full_model.classes_]
            self.cvParameters['Rounds'] = {
                name: {'Training': training, 'Held-out': held_out} for name, training, held_out in
                [('R2Y', R2Y_training, R2Y_test), ('R2X', R2X_training, R2X_test),
                 ('Accuracy', cv_trainaccuracy, cv_testaccuracy), ('Precision', cv_trainprecision, cv_testprecision),
                 ('Recall', cv_trainrecall, cv_testrecall), ('F1', cv_trainf1, cv_testf1),
                 ('MCC', cv_trainmatthews_mcc, cv_testmatthews_mcc), *zip(auc_names, cv_trainauc.T, cv_testauc.T)]}
            self.cvParameters['Held_Out_Scores_t'] = _mean_per_sample(cv_test_scores_t, x.shape[0])
            # Means and standard deviations...
            self.cvParameters['PLS']['Mean_Loadings_q'] = cv_loadings_q.mean(0)
            self.cvParameters['PLS']['Stdev_Loadings_q'] = standard_error(cv_loadings_q, full_model.loadings_q)
            self.cvParameters['PLS']['Mean_Loadings_p'] = cv_loadings_p.mean(0)
            self.cvParameters['PLS']['Stdev_Loadings_p'] = standard_error(cv_loadings_p, full_model.loadings_p)
            self.cvParameters['PLS']['Mean_Weights_c'] = cv_weights_c.mean(0)
            self.cvParameters['PLS']['Stdev_Weights_c'] = standard_error(cv_weights_c, full_model.weights_c)
            self.cvParameters['PLS']['Mean_Weights_w'] = cv_weights_w.mean(0)
            self.cvParameters['PLS']['Stdev_Weights_w'] = standard_error(cv_weights_w, full_model.weights_w)
            self.cvParameters['PLS']['Mean_Rotations_ws'] = cv_rotations_ws.mean(0)
            self.cvParameters['PLS']['Stdev_Rotations_ws'] = standard_error(cv_rotations_ws, full_model.rotations_ws)
            self.cvParameters['PLS']['Mean_Rotations_cs'] = cv_rotations_cs.mean(0)
            self.cvParameters['PLS']['Stdev_Rotations_cs'] = standard_error(cv_rotations_cs, full_model.rotations_cs)
            self.cvParameters['PLS']['Mean_Beta'] = cv_betacoefs.mean(0)
            self.cvParameters['PLS']['Stdev_Beta'] = standard_error(cv_betacoefs, full_model.beta_coeffs.T)
            self.cvParameters['PLS']['Mean_VIP'] = cv_vipsw.mean(0)
            self.cvParameters['PLS']['Stdev_VIP'] = standard_error(cv_vipsw, full_model.VIP())
            self.cvParameters[key]['Mean_MCC'] = cv_testmatthews_mcc.mean(0)
            self.cvParameters[key]['Stdev_MCC'] = cv_testmatthews_mcc.std(0)
            self.cvParameters[key]['Mean_Recall'] = cv_testrecall.mean(0)
            self.cvParameters[key]['Stdev_Recall'] = cv_testrecall.std(0)
            self.cvParameters[key]['Mean_Precision'] = cv_testprecision.mean(0)
            self.cvParameters[key]['Stdev_Precision'] = cv_testprecision.std(0)
            self.cvParameters[key]['Mean_Accuracy'] = cv_testaccuracy.mean(0)
            self.cvParameters[key]['Stdev_Accuracy'] = cv_testaccuracy.std(0)
            self.cvParameters[key]['Mean_f1'] = cv_testf1.mean(0)
            self.cvParameters[key]['Stdev_f1'] = cv_testf1.std(0)
            self.cvParameters[key]['Mean_0-1Loss'] = cv_testzerooneloss.mean(0)
            self.cvParameters[key]['Stdev_0-1Loss'] = cv_testzerooneloss.std(0)
            # ROC curves are not defined for a class in the test sets where it is missing, so these are left out
            # The ROC averages have one row per class if there are more than 2 classes
            cv_testtpr = np.array([roc[1] if full_model.n_classes == 2 else [class_roc[1] for class_roc in roc]
                                   for roc in cv_testroc_curve])
            self.cvParameters[key]['Mean_AUC'], self.cvParameters[key]['Stdev_AUC'] = _nan_mean_std(cv_testauc)
            self.cvParameters[key]['Mean_ROC'], self.cvParameters[key]['Stdev_ROC'] = _nan_mean_std(cv_testtpr)
            self.cvParameters[key]['ROC_Rounds'] = cv_testtpr
            if cv_coefs[0] is not None:
                # There is one coefficient per component, so these follow the sign of the scores
                cv_coefs = np.array(cv_coefs) * cv_signs[:, np.newaxis, :]
                self.cvParameters[key]['Mean_Coefs'] = cv_coefs.mean(0)
                self.cvParameters[key]['Stdev_Coefs'] = standard_error(cv_coefs, full_model._classifier_coefs())
                if outputdist is True:
                    self.cvParameters[key]['CV_Coefs'] = cv_coefs
            # TODO add cv scores averaging and stdev properly
            # Means and standard deviations...
            # self.cvParameters['Mean_Scores_t'] = cv_scores_t.mean(0)
            # self.cvParameters['Stdev_Scores_t'] = cv_scores_t.std(0)
            # self.cvParameters['Mean_Scores_u'] = cv_scores_u.mean(0)
            # self.cvParameters['Stdev_Scores_u'] = cv_scores_u.std(0)
            # Save everything found during CV
            if outputdist is True:
                self.cvParameters['PLS']['CVR2X_Training'] = R2X_training
                self.cvParameters['PLS']['CVR2Y_Training'] = R2Y_training
                self.cvParameters['PLS']['CVR2X_Test'] = R2X_test
                self.cvParameters['PLS']['CVR2Y_Test'] = R2Y_test
                self.cvParameters['PLS']['CV_Loadings_q'] = cv_loadings_q
                self.cvParameters['PLS']['CV_Loadings_p'] = cv_loadings_p
                self.cvParameters['PLS']['CV_Weights_c'] = cv_weights_c
                self.cvParameters['PLS']['CV_Weights_w'] = cv_weights_w
                self.cvParameters['PLS']['CV_Rotations_ws'] = cv_rotations_ws
                self.cvParameters['PLS']['CV_Rotations_cs'] = cv_rotations_cs
                self.cvParameters['PLS']['CV_TestScores_t'] = cv_test_scores_t
                self.cvParameters['PLS']['CV_TestScores_u'] = cv_test_scores_u
                self.cvParameters['PLS']['CV_TrainScores_t'] = cv_train_scores_t
                self.cvParameters['PLS']['CV_TrainScores_u'] = cv_train_scores_u
                self.cvParameters['PLS']['CV_Beta'] = cv_betacoefs
                self.cvParameters['PLS']['CV_VIPw'] = cv_vipsw

                # CV Test set metrics - The metrics which matter to benchmark classifier
                self.cvParameters[key]['CV_TestMCC'] = cv_testmatthews_mcc
                self.cvParameters[key]['CV_TestRecall'] = cv_testrecall
                self.cvParameters[key]['CV_TestPrecision'] = cv_testprecision
                self.cvParameters[key]['CV_TestAccuracy'] = cv_testaccuracy
                self.cvParameters[key]['CV_Testf1'] = cv_testf1
                self.cvParameters[key]['CV_Test0-1Loss'] = cv_testzerooneloss
                self.cvParameters[key]['CV_TestROC'] = cv_testroc_curve
                self.cvParameters[key]['CV_TestConfusionMatrix'] = cv_testconfusionmatrix
                self.cvParameters[key]['CV_TestSamplePrediction'] = cv_testclasspredictions
                self.cvParameters[key]['CV_TestMisclassifiedsamples'] = cv_testmisclassifiedsamples
                self.cvParameters[key]['CV_TestAUC'] = cv_testauc
                # CV Train parameters - so we can keep a look on model performance in training set
                self.cvParameters[key]['CV_TrainMCC'] = cv_trainmatthews_mcc
                self.cvParameters[key]['CV_TrainRecall'] = cv_trainrecall
                self.cvParameters[key]['CV_TrainPrecision'] = cv_trainprecision
                self.cvParameters[key]['CV_TrainAccuracy'] = cv_trainaccuracy
                self.cvParameters[key]['CV_Trainf1'] = cv_trainf1
                self.cvParameters[key]['CV_Train0-1Loss'] = cv_trainzerooneloss
                self.cvParameters[key]['CV_TrainROC'] = cv_trainroc_curve
                self.cvParameters[key]['CV_TrainConfusionMatrix'] = cv_trainconfusionmatrix
                self.cvParameters[key]['CV_TrainSamplePrediction'] = cv_trainclasspredictions
                self.cvParameters[key]['CV_TrainMisclassifiedsamples'] = cv_trainmisclassifiedsamples
                self.cvParameters[key]['CV_TrainAUC'] = cv_trainauc
            return None

        except TypeError as terp:
            raise terp

    @accept_dataframes
    def permutation_test(self, x, y, nperms=1000, cv_method=None, groups=None, **permtest_kwargs):
        """

        Permutation test for the classifier. Outputs permuted null distributions for model performance metrics (Q2X/Q2Y)
        and many other model parameters.

        The observed values are calculated with the same cv_method and groups as the permuted ones, so these can be different
        from the ones in cvParameters, which don't change. They are returned under the 'Observed' key.

        With groups, whole groups exchange their classes, instead of the samples. The replicates of a subject are not
        independent, and shuffling them separately gives p-values which are too small.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features]
        :param int nperms: Number of permutations to perform.
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            StratifiedGroupKFold if there are groups (with less folds if a class has less than 7 groups).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, otherwise the results are too optimistic. cv_method must do that too
            (StratifiedGroupKFold, LeaveOneGroupOut...).
            All the samples of a group must have the same class.
        :type groups: array-like, shape [n_samples], or None
        :param kwargs permtest_kwargs: Keyword arguments to be passed to the .fit() method during cross-validation and model fitting.
        :return: Permuted null distributions for model parameters and the permutation p-value for the Q2Y value.
        :rtype: dict
        """
        try:
            # Check if global model is fitted... and if not, fit it to provided x and y
            if self._isfitted is False or self.loadings_p is None:
                self.fit(x, y, **permtest_kwargs)
            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            permute_class = deepcopy(self)

            if x.ndim > 1:
                x_nvars = x.shape[1]
            else:
                x_nvars = 1

            y = self._class_labels(y)[0]
            y_nvars = self._encode_y(y).shape[1]

            groups = check_groups(groups, len(x))
            check_same_y(y, groups)
            # The observed values, to compare with the null distributions
            observed = deepcopy(self)
            observed.cross_validation(x, y, cv_method=cv_method, groups=groups, **permtest_kwargs)

            # Initialize data structures for permuted distributions
            perm_loadings_q = np.zeros((nperms, y_nvars, self.ncomps))
            perm_loadings_p = np.zeros((nperms, x_nvars, self.ncomps))
            perm_weights_c = np.zeros((nperms, y_nvars, self.ncomps))
            perm_weights_w = np.zeros((nperms, x_nvars, self.ncomps))
            perm_rotations_cs = np.zeros((nperms, y_nvars, self.ncomps))
            perm_rotations_ws = np.zeros((nperms, x_nvars, self.ncomps))
            perm_beta = np.zeros((nperms, x_nvars, y_nvars))
            perm_vipsw = np.zeros((nperms, x_nvars))

            permuted_R2Y = np.zeros(nperms)
            permuted_R2X = np.zeros(nperms)
            permuted_Q2Y = np.zeros(nperms)
            permuted_Q2X = np.zeros(nperms)
            permuted_R2Y_test = np.zeros(nperms)
            permuted_R2X_test = np.zeros(nperms)

            perm_testprecision = np.zeros(nperms)
            perm_testrecall = np.zeros(nperms)
            perm_testaccuracy = np.zeros(nperms)
            perm_testauc = np.zeros(nperms)
            perm_testzerooneloss = np.zeros(nperms)
            perm_testf1 = np.zeros(nperms)
            perm_testroc_curve = list()
            perm_testconfusionmatrix = list()

            for permutation in range(0, nperms):
                perm_y = permute_y(y, groups)
                # ... Fit model and replace original data
                permute_class.fit(x, perm_y, **permtest_kwargs)
                permute_class.cross_validation(x, perm_y, cv_method=cv_method, groups=groups, **permtest_kwargs)
                permuted_R2Y[permutation] = permute_class.modelParameters['PLS']['R2Y']
                permuted_R2X[permutation] = permute_class.modelParameters['PLS']['R2X']
                permuted_Q2Y[permutation] = permute_class.cvParameters['PLS']['Q2Y']
                permuted_Q2X[permutation] = permute_class.cvParameters['PLS']['Q2X']
                permuted_R2Y_test[permutation] = permute_class.cvParameters['PLS']['MeanR2Y_Test']
                permuted_R2X_test[permutation] = permute_class.cvParameters['PLS']['MeanR2X_Test']

                # Store the loadings for each permutation component-wise
                perm_loadings_q[permutation, :, :] = permute_class.loadings_q
                perm_loadings_p[permutation, :, :] = permute_class.loadings_p
                perm_weights_c[permutation, :, :] = permute_class.weights_c
                perm_weights_w[permutation, :, :] = permute_class.weights_w
                perm_rotations_cs[permutation, :, :] = permute_class.rotations_cs
                perm_rotations_ws[permutation, :, :] = permute_class.rotations_ws
                perm_beta[permutation, :, :] = permute_class.beta_coeffs
                perm_vipsw[permutation, :] = permute_class.VIP()
                perm_testauc[permutation] = float(np.mean(permute_class.cvParameters[self._classifier_key]['Mean_AUC']))
                perm_testprecision[permutation] = permute_class.cvParameters[self._classifier_key]['Mean_Precision']
                perm_testrecall[permutation] = permute_class.cvParameters[self._classifier_key]['Mean_Recall']
                perm_testf1[permutation] = permute_class.cvParameters[self._classifier_key]['Mean_f1']
                perm_testzerooneloss[permutation] = permute_class.cvParameters[self._classifier_key]['Mean_0-1Loss']
                perm_testaccuracy[permutation] = permute_class.cvParameters[self._classifier_key]['Mean_Accuracy']

            # Align model parameters due to sign indeterminacy.
            # Solution provided is to select the sign that gives a more similar profile to the
            # Loadings calculated with the whole data.
            for perm_round in range(0, nperms):
                for currload in range(0, self.ncomps):
                    # evaluate based on loadings _p
                    choice = np.argmin(np.array(
                        [np.sum(np.abs(self.loadings_p[:, currload] - perm_loadings_p[perm_round, :, currload])),
                         np.sum(np.abs(self.loadings_p[:, currload] - perm_loadings_p[perm_round, :, currload] * -1))]))
                    if choice == 1:
                        perm_loadings_p[perm_round, :, currload] = -1 * perm_loadings_p[perm_round, :, currload]
                        perm_loadings_q[perm_round, :, currload] = -1 * perm_loadings_q[perm_round, :, currload]
                        perm_weights_w[perm_round, :, currload] = -1 * perm_weights_w[perm_round, :, currload]
                        perm_weights_c[perm_round, :, currload] = -1 * perm_weights_c[perm_round, :, currload]
                        perm_rotations_ws[perm_round, :, currload] = -1 * perm_rotations_ws[perm_round, :, currload]
                        perm_rotations_cs[perm_round, :, currload] = -1 * perm_rotations_cs[perm_round, :, currload]

            # Pack everything into a dictionary data structure and return

            permutationTest = dict()
            permutationTest['R2Y'] = permuted_R2Y
            permutationTest['R2X'] = permuted_R2X
            permutationTest['Q2Y'] = permuted_Q2Y
            permutationTest['Q2X'] = permuted_Q2X
            permutationTest['R2Y_Test'] = permuted_R2Y_test
            permutationTest['R2X_Test'] = permuted_R2X_test
            permutationTest['Loadings_p'] = perm_loadings_p
            permutationTest['Loadings_q'] = perm_loadings_q
            permutationTest['Weights_c'] = perm_weights_c
            permutationTest['Weights_w'] = perm_weights_w
            permutationTest['Rotations_ws'] = perm_rotations_ws
            permutationTest['Rotations_cs'] = perm_rotations_cs
            permutationTest['Beta'] = perm_beta
            permutationTest['VIPw'] = perm_vipsw
            permutationTest['Accuracy'] = perm_testaccuracy
            permutationTest['f1'] = perm_testf1
            permutationTest['Precision'] = perm_testprecision
            permutationTest['Recall'] = perm_testrecall
            permutationTest['0-1Loss'] = perm_testzerooneloss
            permutationTest['ConfusionMatrix'] = perm_testconfusionmatrix
            permutationTest['AUC'] = perm_testauc
            permutationTest['ROC'] = perm_testroc_curve

            # Calculate p-value for some of the metrics of interest
            obs_q2y = observed.cvParameters['PLS']['Q2Y']
            obs_AUC = float(np.mean(observed.cvParameters[self._classifier_key]['Mean_AUC']))
            obs_f1 = observed.cvParameters[self._classifier_key]['Mean_f1']
            obs_accuracy = observed.cvParameters[self._classifier_key]['Mean_Accuracy']
            permutationTest['Observed'] = {'Q2Y': obs_q2y, 'AUC': obs_AUC, 'f1': obs_f1, 'Accuracy': obs_accuracy}
            pvals = dict()
            pvals['Q2Y'] = _permutation_pvalue(permuted_Q2Y, obs_q2y)
            pvals['AUC'] = _permutation_pvalue(perm_testauc, obs_AUC)
            pvals['f1'] = _permutation_pvalue(perm_testf1, obs_f1)
            pvals['Accuracy'] = _permutation_pvalue(perm_testaccuracy, obs_accuracy)

            return permutationTest, pvals

        except ValueError as exp:
            raise exp

    def __sklearn_clone__(self):
        new = super().__sklearn_clone__()
        new.classes_ = None
        new.class_means = None
        return new

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result
