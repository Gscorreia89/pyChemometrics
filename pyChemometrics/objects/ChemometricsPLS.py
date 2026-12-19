from copy import copy, deepcopy

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin, clone, is_classifier
from sklearn.cross_decomposition import PLSRegression

from .ChemometricsScaler import ChemometricsScaler
from .PLSPlotMixin import PLSPlotMixin
from ..utils import _plot_static
from ..utils._dataframes import accept_dataframes
from ..utils._diagnostics import explained_per_variable, in_training, sample_position, suggested_ncomps
from ..utils._splits import FixedSplits, check_groups, check_same_y, jackknife_se, permute_y

__author__ = 'gd2212'

# Default components for the Hotelling T2 ellipse
_FIRST_TWO = (0, 1)


# The mixins have to come before BaseEstimator, for scikit-learn to identify the type of model
# auto_wrap_output_keys=None: the set_output wrapper from scikit-learn requires the first argument of transform to be
# given by position, and here it is optional, as either x or y can be transformed
class ChemometricsPLS(RegressorMixin, TransformerMixin, PLSPlotMixin, BaseEstimator, auto_wrap_output_keys=None):
    """

    ChemometricsPLS object - Wrapper for sklearn.cross_decomposition PLS algorithms, with tailored methods
    for Chemometric Data analysis.

    :param int ncomps: Number of PLS components desired.
    :param sklearn._PLS pls_algorithm: Scikit-learn PLS algorithm to use. Only PLSRegression is supported.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param yscaler: Scaler object for the Y data vector/matrix.
    :type yscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param kwargs pls_type_kwargs: Keyword arguments to be passed during initialization of pls_algorithm. The default
        tolerance of the NIPALS iterations is tol=1e-12, with max_iter=5000, stricter than in scikit-learn (1e-06 and 500),
        where models with more than one Y variable have weights with errors of about 1e-4.
    :raise TypeError: If the pca_algorithm or scaler objects are not of the right class.
    """

    """
    This object is designed to fit PLSRegression with one or multiple Y (PLS1/PLS2).
    Nomenclature is as follows:
    X - T Scores - Projections of X, called T
    Y - U Scores - Projections of Y, called U
    X - Loadings P - Vector/multivariate directions associated with T on X are called P (equivalent to PCA)
    Y - Loadings Q - Vector/multivariate directions associated with U on Y are called q
    X - Weights W - Weights/directions of maximum covariance with Y of the X block are called W
    Y - Weights C - Weights/directions of maximum covariance with X of the Y block block are called C
    X - Rotations W*/Ws/R - The rotation of X variables to LV space W(P'W)^-1
    Y - Rotations C*/Cs - The rotation of Y variables to LV space C(Q'C)^-1
    T = X W(P'W)^-1 = XW* (W* : p x k matrix)
    U: u_a = Y_a c_a / (c_a'c_a), where Y_a = Y - t_1 q_1' - ... - t_(a-1) q_(a-1)' is what is left of Y after the previous
    components. Unlike T, these can't be obtained from Y alone.
    YC* (C* : q x k matrix) is the projection of Y used to predict X from Y. It is not the same as U (see transform).
    Loadings and weights after the first component do not represent
    the original variables. The SIMPLS-style (similar interpretation but not the same Rotations that would be obtained from 
    using the SIMPLS algorithm) W*/Ws and C*/Cs act as weight vectors
    which relate to the original X and Y variables, and not to their deflated versions.
    For more information see Sijmen de Jong, "SIMPLS: an alternative approach to partial least squares regression", Chemometrics
    and Intelligent Laboratory Systems 1992
    "Inner" relation regression coefficients of T b_t: U = Tb_t
    "Inner" relation regression coefficients of U b_U: T = Ub_u
    These are obtained by regressing the U's and T's, applying standard linear regression to them.
    B = pinv(X'X)X'Y
    b_t = pinv(T'T)T'U
    b_u = pinv(U'U)U'T
    or in a form usually seen in PLS NIPALS algorithms: b_t are the betas from regressing T on U - t'u/u'u
    and b_u are the betas from regressing U on T - u't/t't

    In summary, there are various ways to approach the model. Following a general nomenclature applicable
    for both single and block Y:
    For predictions, the model assumes the Latent variable formulation and uses an "inner relation"
    between the latent variable projections, where U = Tb_t and T = Ub_u.
    Therefore, prediction using the so-called "mixed relations" (relate T with U and subsequently Y/relate
    U with T and subsequently X), works through the following formulas
    Y = T*b_t*C' + G
    X = U*b_u*P' + H
    The b_u and b_s are effectively "regression coefficients" between the latent variable scores
    
    In parallel, we can think in terms of "outer relations", data decompositions or linear approximations to
    the original data blocks, similar to PCA components
    Y = UQ' + F
    X = TP' + E
    For PLS regression with single y, Y = UC' + F = Y = UQ' + F, due to Q = C, but not necessarily true for
    multi Y, so Q' is used here. Notice that this formula cannot be used directly to
    predict Y from X and vice-versa, the inner relation regression using latent variable scores is necessary.
    
    Finally, assuming PLSRegression (single or multi Y, but asymmetric deflation):
    The PLS model can be approached from a multivariate regression/regularized regression point of view,
    where Y is related to the original X variables, through regression coefficients Beta,
    bypassing the latent variable definition and concepts.
    Y = XBQ', Y = XB, where B are the regression coefficients and B = W*Q' (the W*/ws is the SIMPLS-like R rotation,
    the x_rotation in sklearn default PLS algorithms).
    The Betas (regression coefficients) obtained in this manner directly relate the original X variables
    to the prediction of Y.
    
    This MLR (multivariate linear regression) approach to PLS has the advantage of exposing the PLS betas and PLS mechanism
    as a biased regression applying a degree of shrinkage, which decreases with the number of components
    all the way up to B(OLS), when Number of Components = number of variables/columns.
    
    See:
    Frank, Ildiko E. Friedman, Jerome H., A Statistical View of Some Chemometrics Regression Tools, 1993
    de Jong, PLS shrinks, Journal of Chemometrics, 1995 
    Nicole Kramer, An Overview on the Shrinkage Properties of Partial Least Squares Regression, 
    Computational Statistics, 2007
    """

    # scikit-learn algorithm which the methods of this class are written for
    _algorithm_type = PLSRegression

    def __init__(self, ncomps=2, pls_algorithm=PLSRegression, xscaler=ChemometricsScaler(), yscaler=None,
                 **pls_type_kwargs):

        try:

            # Perform the check with is instance but avoid abstract base class runs.
            pls_algorithm = pls_algorithm(ncomps, scale=False, **{**NIPALS_DEFAULTS, **pls_type_kwargs})
            if not isinstance(pls_algorithm, self._algorithm_type):
                raise TypeError("Only {0} is supported as the pls_algorithm".format(self._algorithm_type.__name__))
            if not (isinstance(xscaler, TransformerMixin) or xscaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")
            if not (isinstance(yscaler, TransformerMixin) or yscaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")
            # 2 blocks of data = two scaling options
            if xscaler is None:
                xscaler = ChemometricsScaler(0, with_std=False)
                # Force scaling to false, as this will be handled by the provided scaler or not
            if yscaler is None:
                yscaler = ChemometricsScaler(0, with_std=False)

            self.pls_algorithm = pls_algorithm
            self._ncomps = ncomps
            # Keep an unfitted copy, so that fitting never changes the scaler of another model (or the default one)
            self._x_scaler = clone(xscaler, safe=False)
            self._y_scaler = clone(yscaler, safe=False)
            self._reset()

        except TypeError as terp:
            raise terp

    def _reset(self):
        """

        Remove everything obtained by fitting the model. The settings are kept.
        """
        self._isfitted = False
        self.pls_algorithm = clone(self.pls_algorithm, safe=True)
        self.scores_t = None
        self.scores_u = None
        self.weights_w = None
        self.weights_c = None
        self.loadings_p = None
        self.loadings_q = None
        self.rotations_ws = None
        self.rotations_cs = None
        self.b_u = None
        self.b_t = None
        self.beta_coeffs = None
        self.modelParameters = None
        self.cvParameters = None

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
            # This scaling check is always performed to ensure running model with scaling or with scaling == None
            # always gives consistent results (the same type of data scale used fitting will be expected or returned
            # by all methods of the ChemometricsPLS object)
            # For no scaling, mean centering is performed nevertheless - sklearn objects
            # do this by default, this is solely to make everything ultra clear and to expose the
            # interface for potential future modification
            # Comply with the sklearn-scaler behaviour convention

            if y.ndim == 1:
                y = y.reshape(-1, 1)
            # Not so important as don't expect a user applying a single x variable to a multivariate regression
            # method, but for consistency/testing purposes
            if x.ndim == 1:
                x = x.reshape(-1, 1)

            # Any cross-validation results are from the previous fit
            self.cvParameters = None
            self._fit_algorithm(x, y, **fit_params)

            # Calculate RSSy/RSSx, R2Y/R2X, for the whole blocks and for each variable
            y_observed, y_predicted = self._observed_and_predicted(x, y, 'y')
            x_observed, x_predicted = self._observed_and_predicted(x, y, 'x')

            # Obtain residual sum of squares for whole data set and per component
            cm_fit = self._cummulativefit(x, y)

            self.modelParameters = {'R2Y': _r2(y_observed, y_predicted), 'R2X': _r2(x_observed, x_predicted),
                                    'R2VY': explained_per_variable(y, _rss(y_observed, y_predicted), _tss(y_observed)),
                                    'R2VX': explained_per_variable(x, _rss(x_observed, x_predicted), _tss(x_observed)),
                                    'SSVX': _tss(x_observed), 'SSX': cm_fit['SSX'], 'SSY': cm_fit['SSY'],
                                    'SSXcomp': cm_fit['SSXcomp'], 'SSYcomp': cm_fit['SSYcomp']}

            resid_ssx = self._residual_ssx(x)
            self._training_position = sample_position(self.transform(x), resid_ssx)
            self.modelParameters['S0X'] = self._residual_sd(resid_ssx)
            return self

        except ValueError as verr:
            raise verr

    def _fit_algorithm(self, x, y, **fit_params):
        """

        Fit only the scalers and the PLS algorithm, which is all that is needed to obtain the model parameters and to
        predict other samples. The cross-validation models don't use the statistics also calculated by fit.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_responses].
        """
        xscaled = self.x_scaler.fit_transform(x)
        yscaled = self.y_scaler.fit_transform(y)

        self._set_centers(xscaled, yscaled)
        self.pls_algorithm.fit(xscaled, yscaled, **fit_params)

        # Expose the model parameters
        self.loadings_p = self.pls_algorithm.x_loadings_
        self.loadings_q = self.pls_algorithm.y_loadings_
        self.weights_w = self.pls_algorithm.x_weights_
        self.weights_c = self.pls_algorithm.y_weights_
        self.rotations_ws = self.pls_algorithm.x_rotations_
        if hasattr(self.pls_algorithm, 'x_scores_'):
            self.scores_t = self.pls_algorithm.x_scores_
            self.scores_u = self.pls_algorithm.y_scores_
        else:
            # PLSCanonical does not keep the scores of the training samples: T = XW* and U = YC*
            self.scores_t = np.dot(xscaled - self._x_center, self.rotations_ws)
            self.scores_u = np.dot(yscaled - self._y_center, self.pls_algorithm.y_rotations_)
        self.rotations_cs, self.b_u, self.b_t = _inner_relations(yscaled - self._y_center, self.scores_t,
                                                                 self.weights_c, self.loadings_q)
        self.beta_coeffs = self.pls_algorithm.coef_.T
        self._isfitted = True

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
        :param y: Data matrix.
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
                    if y.ndim == 1:
                        y = y.reshape(-1, 1)
                    scores_t = np.dot(self._scale_x(x), self.rotations_ws)
                    return scores_t, self._u_scores(scores_t, self._scale_y(y))
                # If nothing is passed at all, complain and do nothing
                elif (x is None) and (y is None):
                    raise ValueError("Provide one of the data blocks, x or y")
                # If only Y is given, return its projection YC*
                elif x is None:
                    if y.ndim == 1:
                        y = y.reshape(-1, 1)

                    yscaled = self._scale_y(y)
                    # Taking advantage of rotations_y
                    # Otherwise this would be the full calculation Y*C*pinv(Q'C)
                    return np.dot(yscaled, self.rotations_cs)

                # If X is given, return T
                elif y is None:
                    # Not so important as don't expect a user applying a single x variable to a multivariate regression
                    # method, but for consistency/testing purposes
                    if x.ndim == 1:
                        x = x.reshape(-1, 1)

                    xscaled = self._scale_x(x)
                    # Taking advantage of already calculated rotation_x
                    # Otherwise this would be the full calculation T = X*W*pinv(P'W)
                    T = np.dot(xscaled, self.rotations_ws)
                    return T
            else:
                raise AttributeError('Model not fitted')

        except ValueError as verr:
            raise verr
        except AttributeError as atter:
            raise atter

    def _u_scores(self, scores_t, yscaled):
        """

        U scores of any samples, as in the NIPALS algorithm: u_a = Y_a c_a / (c_a'c_a), where Y_a is what is left of Y
        after the previous components, Y_a = Y - t_1 q_1' - ... - t_(a-1) q_(a-1)'.

        :param numpy.ndarray scores_t: T scores of the samples, shape [n_samples, n_comps]
        :param numpy.ndarray yscaled: Y in the scale of the model (see _scale_y), shape [n_samples, n_responses]
        :return: U scores
        :rtype: numpy.ndarray, shape [n_samples, n_comps]
        """
        scores_u = np.zeros_like(scores_t)
        residual = np.array(yscaled, dtype=float)
        for comp in range(self.ncomps):
            c = self.weights_c[:, comp]
            # The weights are 0 when there is nothing left of Y to explain, and so are the scores
            if np.dot(c, c) > 0:
                scores_u[:, comp] = np.dot(residual, c) / np.dot(c, c)
            residual -= np.outer(scores_t[:, comp], self.loadings_q[:, comp])
        return scores_u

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
                elif u is not None:
                    # Calculate Y from U - using Y = UQ'
                    ypred = np.dot(u, self.loadings_q.T)
                    if self.y_scaler is not None:
                        yscaled = self._unscale_y(ypred)
                    else:
                        yscaled = ypred

                    return yscaled

        except ValueError as verr:
            raise verr

    @accept_dataframes
    def score(self, x, y, block_to_score='y', sample_weight=None):
        """

        Predict and calculate the R2 for the model using one of the data blocks (X or Y) provided.
        Equivalent to the scikit-learn RegressorMixin score method.

        With multiple variables, these are weighted by their variance in the scale used by the model. The R2 is not
        defined (NaN) if there is no variation in the block to score, which is always the case for a single sample.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features] or None
        :param str block_to_score: Which of the data blocks (X or Y) to calculate the R2 goodness of fit.
        :param sample_weight: Optional sample weights to use in scoring, 0 to ignore a sample.
        :type sample_weight: numpy.ndarray, shape [n_samples] or None
        :return R2Y: The model's R2Y, calculated by predicting Y from X and scoring.
        :rtype: float
        :return R2X: The model's R2X, calculated by predicting X from Y and scoring.
        :rtype: float
        :raise ValueError: If block to score argument is not acceptable or date mismatch issues with the provided data.
        """
        try:
            if block_to_score not in ['x', 'y']:
                raise ValueError("x or y are the only accepted values for block_to_score")
            # Comply with the sklearn scaler behaviour
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            # Not so important as don't expect a user applying a single x variable to a multivariate regression
            # method, but for consistency/testing purposes
            if x.ndim == 1:
                x = x.reshape(-1, 1)

            observed, predicted = self._observed_and_predicted(x, y, block_to_score)
            if sample_weight is None:
                return _r2(observed, predicted)
            weights = np.asarray(sample_weight, dtype=float)
            if weights.shape != (len(observed),) or np.any(weights < 0) or not np.sum(weights) > 0:
                raise ValueError("sample_weight must have one value per sample, positive or 0, and not only zeros")
            used = weights > 0
            return _r2(observed[used], predicted[used], weights[used])
        except ValueError as verr:
            raise verr

    def _observed_and_predicted(self, x, y, block):
        """

        Observed and predicted values of one data block, in the scale of the model.

        The prediction here of both X and Y is done using the other block of data only, so the R2s obtained from these can
        be interpreted as as a "classic" R2, and not as a proportion of variance modelled.
        Here we use X = Ub_uP', as opposed to (X = TP'): the T scores are first predicted from Y (T = Ub_u), and then
        converted to X with the loadings P, which are the least squares coefficients of X on T. With the weights W
        instead of P, the residuals of X would increase when components are added.

        :param str block: Data block to predict, 'x' or 'y'.
        :return: Observed and predicted values.
        :rtype: tuple of 2 numpy.ndarray, shape [n_samples, n_variables]
        """
        # Never fit the scalers again here, as x and y can be new data
        if block == 'y':
            return self._scale_y(y), np.dot(self._scale_x(x), self.beta_coeffs)
        u_scores = np.dot(self._scale_y(y), self.rotations_cs)
        return self._scale_x(x), np.dot(np.dot(u_scores, self.b_u), self.loadings_p.T)

    @accept_dataframes
    def predict(self, x=None, y=None):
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
            if self._isfitted is True:
                if (x is not None) and (y is not None):
                    raise ValueError("Provide only one of x and y, not both")
                # If nothing is passed at all, complain and do nothing
                elif (x is None) and (y is None):
                    raise ValueError("Provide one of the data blocks, x or y")
                # Predict Y from X
                elif x is not None:
                    if x.ndim == 1:
                        x = x.reshape(-1, 1)
                    xscaled = self._scale_x(x)

                    # Using Betas to predict Y directly
                    # try:
                    #    predicted = np.dot(xscaled, self.beta_coeffs)
                    #except:
                    #    predicted = np.dot(xscaled, self.beta_coeffs.T)
                    predicted = np.dot(xscaled, self.beta_coeffs)
                    if predicted.ndim == 1:
                        predicted = predicted.reshape(-1, 1)
                    predicted = self._unscale_y(predicted)
                    return predicted
                # Predict X from Y
                elif y is not None:
                    # Going through calculation of U and then X = Ub_uP'
                    u_scores = ChemometricsPLS.transform(self, None, y)
                    predicted = np.dot(np.dot(u_scores, self.b_u), self.loadings_p.T)
                    if predicted.ndim == 1:
                        predicted = predicted.reshape(-1, 1)
                    predicted = self._unscale_x(predicted)
                    return predicted
            else:
                raise AttributeError("Model is not fitted")
        except ValueError as verr:
            raise verr
        except AttributeError as atter:
            raise atter

    @property
    def ncomps(self):
        try:
            return self._ncomps
        except AttributeError as atre:
            raise atre

    @ncomps.setter
    def ncomps(self, ncomps=1):
        """

        Setter for number of components. Re-sets the model.

        :param int ncomps: Number of PLS components to use in the model.
        :raise AttributeError: If there is a problem changing the number of components and resetting the model.
        """
        # To ensure changing number of components effectively resets the model
        try:
            self._ncomps = ncomps
            self.pls_algorithm.n_components = ncomps
            self._reset()

            return None
        except AttributeError as atre:
            raise atre

    @property
    def x_scaler(self):
        try:
            return self._x_scaler
        except AttributeError as atre:
            raise atre

    @x_scaler.setter
    def x_scaler(self, scaler):
        """

        Setter for the X data block scaler.

        :param scaler: The object which will handle data scaling.
        :type scaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None
        :raise AttributeError: If there is a problem changing the scaler and resetting the model.
        :raise TypeError: If the new scaler provided is not a valid object.
        """

        try:

            if not (isinstance(scaler, TransformerMixin) or scaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")
            if scaler is None:
                scaler = ChemometricsScaler(0, with_std=False)

            self._x_scaler = clone(scaler, safe=False)
            self._reset()

            return None
        except AttributeError as atre:
            raise atre
        except TypeError as typerr:
            raise typerr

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
            if not (isinstance(scaler, TransformerMixin) or scaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")
            if scaler is None:
                scaler = ChemometricsScaler(0, with_std=False)

            self._y_scaler = clone(scaler, safe=False)
            self._reset()

            return None

        except AttributeError as atre:
            raise atre
        except TypeError as typerr:
            raise typerr

    # Names used in the constructor, required by the scikit-learn get_params and set_params methods
    @property
    def xscaler(self):
        return self.x_scaler

    @xscaler.setter
    def xscaler(self, scaler):
        self.x_scaler = scaler

    @property
    def yscaler(self):
        return self.y_scaler

    @yscaler.setter
    def yscaler(self, scaler):
        self.y_scaler = scaler

    def VIP(self, mode='w', direction='y'):
        """

        Output the Variable importance for projection metric (VIP). With the default values it is calculated
        using the x variable weights and the variance explained of y.

        The vector of each component is normalised to a length of 1, so that the mean of the squared VIP is always 1,
        and variables with a VIP above 1 are more important than the average. The weights w already have that length,
        but the loadings p and the rotations ws don't.

        Note: Code not adequate to obtain a VIP for each individual variable in the multi-Y case, as SSY should be changed
        so that it is calculated for each y and not for the whole Y matrix

        :param mode: The type of model parameter to use in calculating the VIP. Default value is weights (w), and other acceptable arguments are p and ws.
        :type mode: str
        :param str direction: The data block to be used to calculated the model fit and regression sum of squares.
        :return numpy.ndarray VIP: The vector with the calculated VIP values.
        :rtype: numpy.ndarray, shape [n_features]
        :raise ValueError: If mode or direction is not a valid option.
        :raise AttributeError: Calling method without a fitted model.
        """
        try:
            # With several Y variables this is the VIP for the whole Y block: each component is weighted by the sum of
            # squares it explains of all of them together, and not of each one
            if self._isfitted is False:
                raise AttributeError("Model is not fitted")
            if mode not in ['w', 'p', 'ws']:
                raise ValueError("mode must be w, p or ws, the parameters with one value per X variable")
            if direction not in ['x', 'y']:
                raise ValueError("direction must be x or y")

            choices = {'w': self.weights_w, 'p': self.loadings_p, 'ws': self.rotations_ws}
            # Squared values as a proportion of the squared length of each component. A component with nothing left
            # to model has a vector of zeros, and explains nothing
            squared = np.square(choices[mode])
            lengths = np.sum(squared, axis=0)
            squared = np.divide(squared, lengths, out=np.zeros_like(squared), where=lengths > 0)

            ss_comp = self._explained_ss(direction)

            nvars = self.loadings_p.shape[0]
            vipnum = np.zeros(nvars)
            for comp in range(0, self.ncomps):
                vipnum += squared[:, comp] * ss_comp[comp]

            vip = np.sqrt(vipnum * nvars / ss_comp.sum())

            return vip

        except AttributeError as atter:
            raise atter
        except ValueError as verr:
            raise verr

    def _scores_to_y(self, ncomps=None, b_t=None):
        """

        Matrix M used to predict Y (in the scale of the model) from the T scores of the first components, Y = TM. The
        components are the same whatever their total number, so this is also valid for the models with less of them.
        In PLS regression Y is deflated with the T scores, Y = TQ', and M is Q'.

        :param ncomps: Number of components to use, by default all.
        :param b_t: Inner relation U = Tb_t of the model with that number of components, by default from this model.
        :return: Matrix with shape [ncomps, n_responses].
        """
        return self.loadings_q[:, :ncomps].T

    def _explained_ss(self, block='y'):
        """

        Sum of squares of a data block explained by each component. The T scores are orthogonal, so component a
        explains (t_a't_a)(q_a'q_a) of Y and (t_a't_a)(p_a'p_a) of X, as in the decompositions Y = TQ' and X = TP'.

        :param str block: Data block, 'x' or 'y'.
        :return: Explained sum of squares per component.
        :rtype: numpy.ndarray, shape [n_comps]
        """
        loadings = self._scores_to_y().T if block == 'y' else self.loadings_p
        return np.sum(np.square(self.scores_t), axis=0) * np.sum(np.square(loadings), axis=0)

    def hotelling_T2(self, comps=_FIRST_TWO, alpha=0.05):
        """

        Obtain the parameters for the Hotelling T2 ellipse at the desired significance level.

        :param list comps: List of components to calculate the Hotelling T2, None for all. The default are the first two,
            or the only one in a model with a single component.
        :param float alpha: Significant level for the F statistic.
        :return: List with the Hotelling T2 ellipse radii
        :rtype: list
        :raise ValueError: If the dimensions request
        """
        try:
            if self._isfitted is False:
                raise AttributeError("Model is not fitted")

            nsamples = self.scores_t.shape[0]

            if comps is _FIRST_TWO:
                comps = list(range(min(2, self.ncomps)))
            if comps is None:
                ncomps = self.ncomps
                ellips = self.scores_t ** 2
            else:
                ncomps = len(comps)
                ellips = self.scores_t[:, comps] ** 2

            ellips = np.sum(ellips, axis=0) / (nsamples - 1)

            # Limit of T2, the sum of t^2/variance(t), for a new observation. Multiplied by the (unbiased) variance of each
            # component gives the squared radius of the ellipse
            a = ncomps * (nsamples ** 2 - 1) / (nsamples * (nsamples - ncomps))
            a = a * st.f.ppf(1-alpha, ncomps, nsamples - ncomps)

            hoteling_t2 = list()
            for comp in range(ncomps):
                hoteling_t2.append(np.sqrt((a * ellips[comp])))

            return np.array(hoteling_t2)

        except AttributeError as atre:
            raise atre
        except ValueError as valerr:
            raise valerr
        except TypeError as typerr:
            raise typerr

    @accept_dataframes
    def x_residuals(self, x, scale=True):
        """

        Residuals of the X block, the part of x which is not explained by the components: E = X - TP'.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param bool scale: Return the residuals in the scale used by the model (True) or in the raw data scale (False).
        :return: Matrix with the residuals.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        x_reconstructed = self.inverse_transform(t=self.transform(x))
        if scale:
            return self._scale_x(x) - self._scale_x(x_reconstructed)
        return x - x_reconstructed

    @accept_dataframes
    def dmodx(self, x):
        """

        Normalised DmodX measure

        The samples used to fit the model are closer to it than new ones, so their DmodX is multiplied by the correction
        factor sqrt(N/(N - A - 1)), for N samples and A components. These samples are recognised by having the same values
        as in the training data, and can be mixed with new ones.

        The critical value used to flag outliers is an approximation which is too strict for new samples when the model
        was fitted with few samples: with normally distributed data and alpha = 0.05, about 5% of new samples are above
        it with 200 training samples, 10% with 40 and more than 20% with 15.

        :param x: data matrix [n samples, m variables]
        :return: The Normalised DmodX measure for each sample
        :raise ValueError: If the model has too many components to leave any residual variation.
        """
        if self._isfitted and np.isnan(self.modelParameters['S0X']):
            raise ValueError("DmodX is not defined for this model, as it has too many components for the number of "
                             "variables or samples")
        resids_ssx = self._residual_ssx(x)
        s = np.sqrt(resids_ssx/(self.loadings_p.shape[0] - self.ncomps))
        dmodx = np.sqrt((s/self.modelParameters['S0X'])**2)
        nsamples = self.scores_t.shape[0]
        correction = np.sqrt(nsamples / (nsamples - self.ncomps - 1))
        training = in_training(sample_position(self.transform(x), resids_ssx), self._training_position)
        return np.where(training, correction * dmodx, dmodx)

    def leverages(self, block='X'):
        """
        Calculate the leverages for each observation, h = 1/N + t(T'T)^-1t'. The 1/N term is for the mean. The sum of the
        leverages is the number of components plus 1.

        :param str block: Use the scores of the X block (T) or of the Y block (U).
        :return: The leverage (H) for each observation
        :rtype: numpy.ndarray
        """
        try:
            if self._isfitted is False:
                raise AttributeError("Model is not fitted")
            if block == 'X':
                return 1 / self.scores_t.shape[0] + np.sum(np.dot(self.scores_t, np.linalg.inv(np.dot(self.scores_t.T, self.scores_t))) * self.scores_t, axis=1)
            elif block == 'Y':
                return 1 / self.scores_u.shape[0] + np.sum(np.dot(self.scores_u, np.linalg.inv(np.dot(self.scores_u.T, self.scores_u))) * self.scores_u, axis=1)
            else:
                raise ValueError('block option must be either X or Y')
        except ValueError as verr:
            raise verr
        except AttributeError as atter:
            raise atter

    def _dmodx_fcrit(self, x, alpha=0.05):
        """

        Critical value for DmodX. The ratio of residual variances (s/s0)^2 is what approximately follows the F distribution,
        and DmodX is s/s0, so the limit is the square root of the F quantile.

        :param x: Data matrix [n samples, m variables]
        :param alpha: Significance level
        :return: The critical value
        """
        # Always from the samples used to fit the model, as x can be new data
        nsamples = self.scores_t.shape[0]
        return np.sqrt(st.f.ppf(1 - alpha, x.shape[1] - self.ncomps,
                                (nsamples - self.ncomps - 1) * (x.shape[1] - self.ncomps)))

    @accept_dataframes
    def outlier(self, x, comps=None, measure='T2', alpha=0.05):
        """

        Use the Hotelling T2 or DmodX measure and F statistic to screen for outlier candidates.

        :param x: Data matrix [n samples, m variables]
        :param comps: Which components to use (for Hotelling T2 only), all by default
        :param measure: Hotelling T2 or DmodX
        :param alpha: Significance level
        :return: List with row indices of X matrix
        """
        try:
            if measure not in ['T2', 'DmodX']:
                raise ValueError("measure must be T2 (Hotelling T2) or DmodX")
            if measure == 'T2':
                scores = self.transform(x)
                if comps is not None:
                    scores = scores[:, comps]
                t2 = self.hotelling_T2(comps=comps, alpha=alpha)
                outlier_idx = np.where(((scores ** 2) / t2 ** 2).sum(axis=1) > 1)[0]
            else:
                dmodx = self.dmodx(x)
                dcrit = self._dmodx_fcrit(x, alpha)
                outlier_idx = np.where(dmodx > dcrit)[0]
            return outlier_idx
        except Exception as exp:
            raise exp

    @accept_dataframes
    def cross_validation(self, x, y, cv_method=None, outputdist=False, groups=None, **crossval_kwargs):
        """

        Cross-validation method for the model. Calculates Q2 and cross-validated estimates for all model parameters.

        Q2Y and Q2X are 1 - PRESS/SS, with both sums over the values in the test sets, in the scale of the respective
        training set. SS is the variation around the mean of the whole dataset. The R2Y and R2X of the held-out samples of
        each round (MeanR2Y_Test, MeanR2X_Test, Rounds) are instead around the mean of the training samples of that
        round, which uses nothing from the held-out ones. Q2VY and Q2VX are the same for each
        variable, only with its own values. They are NaN for constant variables.

        Q2X is for the prediction of X from Y, as R2X. It is limited by how much of X is related to Y.

        The results from any previous cross-validation are replaced, and they are removed when the model is fitted again.

        The ``Stdev_`` values of the model parameters (loadings, weights, rotations, coefficients and VIP) are Martens jackknife standard errors, to be used
        as their uncertainty. For the performance metrics, these are standard deviations between cross-validation rounds.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features]
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            GroupKFold if there are groups (with one fold per group if there are less than 7).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param bool outputdist: Output the whole distribution for. Useful when ShuffleSplit or CrossValidators other than KFold.
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, otherwise Q2 is too optimistic. cv_method must do that too (GroupKFold, LeaveOneGroupOut,
            GroupShuffleSplit...).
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

            if x.ndim == 1:
                x = x.reshape(-1, 1)
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            # The classes used by StratifiedKFold have to be a vector
            splits = FixedSplits(cv_method, x, groups, y.ravel() if y.shape[1] == 1 else y)

            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False:
                self.fit(x, y)

            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            cv_pipeline = deepcopy(self)
            # The parameters of each round are compared with those from all the samples in x and y, which might not be the
            # data used to fit this model
            full_model = deepcopy(self)
            full_model._fit_algorithm(x, y, **crossval_kwargs)

            ncvrounds = splits.get_n_splits()
            x_nvars, y_nvars = x.shape[1], y.shape[1]

            # Initialize list structures to contain the fit
            cv_loadings_p = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_loadings_q = np.zeros((ncvrounds, y_nvars, self.ncomps))
            cv_weights_w = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_weights_c = np.zeros((ncvrounds, y_nvars, self.ncomps))
            cv_rotations_ws = np.zeros((ncvrounds, x_nvars, self.ncomps))
            cv_rotations_cs = np.zeros((ncvrounds, y_nvars, self.ncomps))
            # One column per Y variable, as in beta_coeffs. With a single Y only the vector is kept
            cv_betacoefs = np.zeros((ncvrounds, x_nvars, y_nvars) if y_nvars > 1 else (ncvrounds, x_nvars))
            cv_vipsw = np.zeros((ncvrounds, x_nvars))

            cv_train_scores_t = list()
            cv_train_scores_u = list()
            cv_test_scores_t = list()
            cv_test_scores_u = list()
            cv_train_idx = list()
            cv_test_idx = list()

            # Initialise predictive residual sum of squares of each variable (for whole CV routine)
            pressy = np.zeros(y_nvars)
            pressx = np.zeros(x_nvars)

            # Sum of Squares of the same test set values around the mean of the whole dataset. It is obtained in each round
            # because every training set has its own scaling, which is also the one of the PRESS, and some methods
            # (like ShuffleSplit) don't test every sample exactly once
            ssy = np.zeros(y_nvars)
            ssx = np.zeros(x_nvars)

            # As assessed in the test set..., opposed to PRESS
            R2X_training = np.zeros(ncvrounds)
            R2Y_training = np.zeros(ncvrounds)
            # R2X and R2Y assessed in the test set
            R2X_test = np.zeros(ncvrounds)
            R2Y_test = np.zeros(ncvrounds)

            for cvround, (train, test) in enumerate(splits.split()):
                cv_pipeline._fit_algorithm(x[train], y[train], **crossval_kwargs)

                xtrain, xtrain_pred = cv_pipeline._observed_and_predicted(x[train], y[train], 'x')
                ytrain, ytrain_pred = cv_pipeline._observed_and_predicted(x[train], y[train], 'y')
                R2X_training[cvround] = _r2(xtrain, xtrain_pred)
                R2Y_training[cvround] = _r2(ytrain, ytrain_pred)

                xtest, xpred = cv_pipeline._observed_and_predicted(x[test], y[test], 'x')
                ytest, ypred = cv_pipeline._observed_and_predicted(x[test], y[test], 'y')
                # Around the mean of the training samples, which uses nothing from the held-out ones
                R2X_test[cvround] = _r2_held_out(xtest, xpred, xtrain)
                R2Y_test[cvround] = _r2_held_out(ytest, ypred, ytrain)

                pressx += _rss(xtest, xpred)
                pressy += _rss(ytest, ypred)
                ssx += np.sum(np.square(xtest - np.mean(cv_pipeline._scale_x(x), axis=0)), axis=0)
                ssy += np.sum(np.square(ytest - np.mean(cv_pipeline._scale_y(y), axis=0)), axis=0)

                # Scores of this fold, for the samples used in training and for the held out samples
                cv_train_scores_t.append(cv_pipeline.scores_t)
                cv_train_scores_u.append(cv_pipeline.scores_u)
                cv_test_scores_t.append(np.dot(xtest, cv_pipeline.rotations_ws))
                cv_test_scores_u.append(cv_pipeline._u_scores(cv_test_scores_t[-1], ytest))
                cv_train_idx.append(train)
                cv_test_idx.append(test)

                cv_loadings_p[cvround, :, :] = cv_pipeline.loadings_p
                cv_loadings_q[cvround, :, :] = cv_pipeline.loadings_q
                cv_weights_w[cvround, :, :] = cv_pipeline.weights_w
                cv_weights_c[cvround, :, :] = cv_pipeline.weights_c
                cv_rotations_ws[cvround, :, :] = cv_pipeline.rotations_ws
                cv_rotations_cs[cvround, :, :] = cv_pipeline.rotations_cs
                cv_betacoefs[cvround] = cv_pipeline.beta_coeffs.reshape(cv_betacoefs.shape[1:])
                cv_vipsw[cvround, :] = cv_pipeline.VIP()

            # TODO CV scores done properly
            # Align model parameters to account for sign indeterminacy.
            # The criteria here used is to select the sign that gives a more similar profile (by L1 distance) to the loadings fitted
            # on the model fitted with the whole data. Any other parameter can be used, but since the loadings in X capture
            # the covariance structure in X data block, in theory they should have more pronounced features even in cases of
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

            # Calculate total sum of squares
            q_squaredy = 1 - (np.sum(pressy) / np.sum(ssy))
            q_squaredx = 1 - (np.sum(pressx) / np.sum(ssx))

            # The R2 is not defined if the held-out values are all equal to the training mean
            mean_r2x_test, stdev_r2x_test = _nan_mean_std(R2X_test)
            mean_r2y_test, stdev_r2y_test = _nan_mean_std(R2Y_test)

            def standard_error(cv_values, full_value):
                return jackknife_se(cv_values, full_value, x.shape[0], [len(idx) for idx in cv_train_idx])

            # Store everything...
            self.cvParameters = {'Q2X': q_squaredx, 'Q2Y': q_squaredy,
                                 'Q2VX': explained_per_variable(x, pressx, ssx),
                                 'Q2VY': explained_per_variable(y, pressy, ssy), 'MeanR2X_Training': np.mean(R2X_training),
                                 'MeanR2Y_Training': np.mean(R2Y_training), 'StdevR2X_Training': np.std(R2X_training),
                                 'StdevR2Y_Training': np.std(R2Y_training), 'MeanR2X_Test': mean_r2x_test,
                                 'MeanR2Y_Test': mean_r2y_test, 'StdevR2X_Test': stdev_r2x_test,
                                 'StdevR2Y_Test': stdev_r2y_test, 'Mean_Loadings_q': cv_loadings_q.mean(0),
                                 'Stdev_Loadings_q': standard_error(cv_loadings_q, full_model.loadings_q), 'Mean_Loadings_p': cv_loadings_p.mean(0),
                                 'Stdev_Loadings_p': standard_error(cv_loadings_p, full_model.loadings_p), 'Mean_Weights_c': cv_weights_c.mean(0),
                                 'Stdev_Weights_c': standard_error(cv_weights_c, full_model.weights_c), 'Mean_Weights_w': cv_weights_w.mean(0),
                                 'Stdev_Weights_w': standard_error(cv_weights_w, full_model.weights_w), 'Mean_Rotations_ws': cv_rotations_ws.mean(0),
                                 'Stdev_Rotations_ws': standard_error(cv_rotations_ws, full_model.rotations_ws),
                                 'Mean_Rotations_cs': cv_rotations_cs.mean(0),
                                 'Stdev_Rotations_cs': standard_error(cv_rotations_cs, full_model.rotations_cs), 'Mean_Beta': cv_betacoefs.mean(0),
                                 'Stdev_Beta': standard_error(cv_betacoefs, full_model.beta_coeffs.reshape(cv_betacoefs.shape[1:])), 'Mean_VIP': cv_vipsw.mean(0),
                                 'Stdev_VIP': standard_error(cv_vipsw, full_model.VIP()),
                                 'Rounds': {'R2Y': {'Training': R2Y_training, 'Held-out': R2Y_test},
                                            'R2X': {'Training': R2X_training, 'Held-out': R2X_test}},
                                 'Held_Out_Scores_t': _mean_per_sample(cv_test_scores_t, x.shape[0])}
            # TODO Investigate a better way to average this properly
            # Projection to a global "model"?
            # Means and standard deviations...
            # self.cvParameters['Mean_Scores_t'] = cv_scores_t.mean(0)
            # self.cvParameters['Stdev_Scores_t'] = cv_scores_t.std(0)
            # self.cvParameters['Mean_Scores_u'] = cv_scores_u.mean(0)
            # self.cvParameters['Stdev_Scores_u'] = cv_scores_u.std(0)
            # Save everything found during CV
            if outputdist is True:
                self.cvParameters['CVR2X_Training'] = R2X_training
                self.cvParameters['CVR2Y_Training'] = R2Y_training
                self.cvParameters['CVR2X_Test'] = R2X_test
                self.cvParameters['CVR2Y_Test'] = R2Y_test
                self.cvParameters['CV_Loadings_q'] = cv_loadings_q
                self.cvParameters['CV_Loadings_p'] = cv_loadings_p
                self.cvParameters['CV_Weights_c'] = cv_weights_c
                self.cvParameters['CV_Weights_w'] = cv_weights_w
                self.cvParameters['CV_Rotations_ws'] = cv_rotations_ws
                self.cvParameters['CV_Rotations_cs'] = cv_rotations_cs
                self.cvParameters['CV_Train_Scores_t'] = cv_train_scores_t
                self.cvParameters['CV_Train_Scores_u'] = cv_train_scores_u
                self.cvParameters['CV_Test_Scores_t'] = cv_test_scores_t
                self.cvParameters['CV_Test_Scores_u'] = cv_test_scores_u
                self.cvParameters['CV_Beta'] = cv_betacoefs
                self.cvParameters['CV_VIPw'] = cv_vipsw

            return None

        except TypeError as terp:
            raise terp

    def _press_by_ncomps(self, x, y, total_comps, splits):
        """

        Prediction errors of Y in the test sets, for the models with 1, 2, ... total_comps components.

        Only the largest model has to be fitted for each training set. The components are calculated one by one, so the
        first ones are the same whatever their total number, and Y is predicted with the first columns of T and Q.

        :param x: Data matrix, shape [n_samples, n_features]
        :param y: Data matrix, shape [n_samples, n_responses]
        :param int total_comps: Maximum number of components.
        :param splits: List of (training, test) sample indices.
        :return: PRESS, shape [total_comps, n_responses], and the sum of squares of each Y around the mean of the whole
            dataset, shape [n_responses]. Both are in the scale of the training sets, as in cross_validation.
        """
        press, ss = np.zeros((total_comps, y.shape[1])), np.zeros(y.shape[1])
        model = deepcopy(self)
        model.ncomps = total_comps
        for training, test in splits:
            model._fit_algorithm(x[training], y[training])
            yscaled = model._scale_y(y)
            ss += np.sum(np.square(yscaled[test] - np.mean(yscaled, axis=0)), axis=0)
            scores_t = np.dot(model._scale_x(x[test]), model.rotations_ws)
            for ncomps in range(1, total_comps + 1):
                predicted = np.dot(scores_t[:, :ncomps], model._scores_to_y(ncomps))
                press[ncomps - 1] += _rss(yscaled[test], predicted)
        return press, ss

    def _check_component_selection(self, x, y, total_comps):
        """
        Common checks for the methods used to choose the number of components.
        """
        if is_classifier(self):
            raise NotImplementedError("Only available for regression. Y has the classes here, and not a response")
        if total_comps < 2:
            raise ValueError("total_comps must be at least 2, to compare different numbers of components")
        return x.reshape(-1, 1) if x.ndim == 1 else x, y.reshape(-1, 1) if y.ndim == 1 else y

    @accept_dataframes
    def scree_plot(self, x, y, total_comps=5, cv_method=None, groups=None):
        """

        Plot of the R2Y and Q2Y per number of components, to aid in the selection of the component number. The suggestion
        is the number after which Q2Y stabilizes: the next component increases it by less than 5%, or decreases it.

        The Q2Y of the suggested model can be optimistic, because the same samples were used to choose it. See
        double_cross_validation for an estimate without this problem.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix, with one or more variables.
        :type y: numpy.ndarray, shape [n_samples, n_responses]
        :param int total_comps: Maximum number of components to fit.
        :param cv_method: scikit-learn CrossValidator object, by default a random 7-fold, or GroupKFold if there are groups.
        :param groups: Group of each sample, to be kept together, as in cross_validation.
        :return: Dictionary with R2Y and Q2Y per number of components, Q2VY (one row per number of components, one
            column per Y variable) and the suggested number, None if Q2Y is still increasing.
        :rtype: dict
        """
        x, y = self._check_component_selection(x, y, total_comps)
        # Same splits for all, so that the differences are only due to the number of components
        splits = FixedSplits(cv_method, x, groups, y.ravel() if y.shape[1] == 1 else y)
        press, ss = self._press_by_ncomps(x, y, total_comps, splits.split())
        q2 = 1 - np.sum(press, axis=1) / np.sum(ss)

        model = deepcopy(self)
        model.ncomps = total_comps
        model.fit(x, y)
        r2 = 1 - model.modelParameters['SSYcomp'] / model.modelParameters['SSY']
        suggested = suggested_ncomps(q2)

        _plot_static.component_bars({'R2Y': r2, 'Q2Y': q2}, False, 'Selection of the number of components', 'R2Y/Q2Y', suggested)
        if suggested is None:
            print("Consider exploring a higher level of components")
        else:
            print("Q2Y measure stabilizes (increase of less than 5% of previous value or decrease) "
                  "at component {0}".format(suggested))
        if np.max(q2) <= 0:
            print("Q2Y is never positive: these models don't predict Y")
        plt.show()

        return {'R2Y': r2, 'Q2Y': q2, 'Q2VY': np.array([explained_per_variable(y, row, ss) for row in press]),
                'Suggested_ncomps': suggested}

    @accept_dataframes
    def double_cross_validation(self, x, y, total_comps=5, repeats=10, outer_cv=None, inner_cv=None, groups=None,
                                plot=True):
        """

        Repeated double (nested) cross-validation, to choose the number of components and to estimate how well the chosen
        model predicts new samples.

        For each test set of the outer loop, the number of components is chosen with a cross-validation of the training
        set only (inner loop), with the same rule as in scree_plot. The test set is then predicted with that
        number. As these samples were never used to choose the model, Q2Y isn't optimistic. The suggestion is the
        number of components chosen most often, and the smallest one if there is a tie.

        Filzmoser, P., Liebmann, B. and Varmuza, K. "Repeated double cross validation." Journal of Chemometrics 23
        (2009): 160-171

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix, with one or more variables.
        :type y: numpy.ndarray, shape [n_samples, n_responses]
        :param int total_comps: Maximum number of components to fit.
        :param int repeats: Number of repeats, each with other random splits. Not useful if outer_cv and inner_cv always give
            the same ones.
        :param outer_cv: scikit-learn CrossValidator object for the test sets, by default a random 7-fold, or GroupKFold
            if there are groups.
        :param inner_cv: The same, to choose the number of components in each training set.
        :param groups: Group of each sample, to be kept together in both loops, as in cross_validation.
        :param bool plot: Plot how many times each number of components was chosen, and Q2Y in each repeat.
        :return: Dictionary with Q2Y per repeat, Q2VY (one row per repeat, one column per Y variable), the chosen number
            of components (one list per repeat, with one value per test set) and the suggested number.
        :rtype: dict
        """
        x, y = self._check_component_selection(x, y, total_comps)
        groups = check_groups(groups, len(x))
        # The classes used by StratifiedKFold have to be a vector
        response = y.ravel() if y.shape[1] == 1 else y

        q2, q2_variables, chosen = [], [], []
        for _ in range(repeats):
            total_press, total_ss, chosen_repeat = 0, 0, []
            for training, test in FixedSplits(outer_cv, x, groups, response).split():
                inner_groups = None if groups is None else groups[training]
                inner_splits = FixedSplits(inner_cv, x[training], inner_groups, response[training])
                press, ss = self._press_by_ncomps(x[training], y[training], total_comps, inner_splits.split())
                ncomps = suggested_ncomps(1 - np.sum(press, axis=1) / np.sum(ss)) or total_comps
                chosen_repeat.append(ncomps)

                press, ss = self._press_by_ncomps(x, y, ncomps, [(training, test)])
                total_press, total_ss = total_press + press[-1], total_ss + ss
            q2.append(1 - np.sum(total_press) / np.sum(total_ss))
            q2_variables.append(explained_per_variable(y, total_press, total_ss))
            chosen.append(chosen_repeat)

        q2 = np.array(q2)
        times_chosen = np.bincount(np.concatenate(chosen), minlength=total_comps + 1)[1:]
        suggested = int(np.argmax(times_chosen)) + 1
        print("Suggested number of components: {0} (chosen in {1:.0%} of the training sets). Q2Y for new samples: {2:.3f}, "
              "from {3:.3f} to {4:.3f} in {5} repeats".format(suggested, times_chosen[suggested - 1] / np.sum(times_chosen),
                                                             np.mean(q2), np.min(q2), np.max(q2), repeats))
        if suggested == total_comps:
            print("Consider exploring a higher level of components")
        if np.mean(q2) <= 0:
            print("Q2Y is not positive: these models don't predict Y")

        if plot:
            _, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
            left.bar(np.arange(1, total_comps + 1), times_chosen / np.sum(times_chosen))
            left.axvline(x=suggested, color='red', linestyle='dashed')
            left.set_xticks(np.arange(1, total_comps + 1))
            left.set_xlabel("Number of components")
            left.set_ylabel("Proportion of times chosen")
            right.plot(np.arange(1, repeats + 1), q2, 'o')
            right.axhline(y=np.mean(q2), color='black', linestyle='dashed')
            right.set_xlabel("Repeat")
            right.set_ylabel("Q2Y (double cross-validation)")
            plt.tight_layout()
            plt.show()

        return {'Q2Y': q2, 'Q2VY': np.array(q2_variables), 'Chosen_ncomps': chosen, 'Suggested_ncomps': suggested}

    @accept_dataframes
    def permutation_test(self, x, y, nperms=1000, cv_method=None, groups=None, **permtest_kwargs):
        """

        Permutation test for the classifier. Outputs permuted null distributions for model performance metrics (Q2X/Q2Y)
        and most model parameters.

        The observed values are calculated with the same cv_method and groups as the permuted ones, so these can be different
        from the ones in cvParameters, which don't change. They are returned under the 'Observed' key.

        With groups, whole groups exchange their Y values, instead of the samples. The replicates of a subject
        are not independent, and shuffling them separately gives p-values which are too small.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features]
        :param int nperms: Number of permutations to perform.
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            GroupKFold if there are groups.
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param groups: Group of each sample, as in cross_validation. All the samples of a group must have the same Y.
        :type groups: array-like, shape [n_samples], or None
        :param kwargs permtest_kwargs: Keyword arguments to be passed to the .fit() method during cross-validation and model fitting.
        :return: Permuted null distributions for model parameters and the permutation p-value for the Q2Y value.
        :rtype: dict
        """
        try:
            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False or self.loadings_p is None:
                self.fit(x, y, **permtest_kwargs)
            groups = check_groups(groups, len(x))
            check_same_y(y, groups)
            # The observed values, to compare with the null distributions
            observed = deepcopy(self)
            observed.cross_validation(x, y, cv_method=cv_method, groups=groups, **permtest_kwargs)
            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            permute_class = deepcopy(self)

            if x.ndim > 1:
                x_nvars = x.shape[1]
            else:
                x_nvars = 1

            if y.ndim > 1:
                y_nvars = y.shape[1]
            else:
                y_nvars = 1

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

            for permutation in range(0, nperms):
                perm_y = permute_y(y, groups)
                # ... Fit model and replace original data
                permute_class.fit(x, perm_y, **permtest_kwargs)
                permute_class.cross_validation(x, perm_y, cv_method=cv_method, groups=groups, **permtest_kwargs)
                permuted_R2Y[permutation] = permute_class.modelParameters['R2Y']
                permuted_R2X[permutation] = permute_class.modelParameters['R2X']
                permuted_Q2Y[permutation] = permute_class.cvParameters['Q2Y']
                permuted_Q2X[permutation] = permute_class.cvParameters['Q2X']
                permuted_R2Y_test[permutation] = permute_class.cvParameters['MeanR2Y_Test']
                permuted_R2X_test[permutation] = permute_class.cvParameters['MeanR2X_Test']

                # Store the loadings for each permutation component-wise
                perm_loadings_q[permutation, :, :] = permute_class.loadings_q
                perm_loadings_p[permutation, :, :] = permute_class.loadings_p
                perm_weights_c[permutation, :, :] = permute_class.weights_c
                perm_weights_w[permutation, :, :] = permute_class.weights_w
                perm_rotations_cs[permutation, :, :] = permute_class.rotations_cs
                perm_rotations_ws[permutation, :, :] = permute_class.rotations_ws
                perm_beta[permutation, :, :] = permute_class.beta_coeffs
                perm_vipsw[permutation, :] = permute_class.VIP()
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

            # Pack everything into a nice data structure and return
            # Calculate p-value for Q2Y as well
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

            obs_q2y = observed.cvParameters['Q2Y']
            pvals = dict()
            pvals['Q2Y'] = _permutation_pvalue(permuted_Q2Y, obs_q2y)
            obs_r2y = observed.cvParameters['MeanR2Y_Test']
            permutationTest['Observed'] = {'Q2Y': obs_q2y, 'R2Y_Test': obs_r2y}
            pvals['R2Y_Test'] = _permutation_pvalue(permuted_R2Y_test, obs_r2y)
            return permutationTest, pvals

        except ValueError as exp:
            raise exp

    def _set_centers(self, xscaled, yscaled):
        """

        Store the means of the scaled training data. The PLS algorithm always subtracts them during fitting, so they
        have to be taken into account every time the fitted parameters are used. They are 0 for a scaler which does
        mean centering, but not for others (centering on the median, scaling to a range, no centering, etc).
        """
        self._x_center = np.mean(xscaled, axis=0, dtype=np.float64)
        self._y_center = np.mean(yscaled, axis=0, dtype=np.float64)

    def _scale_x(self, x):
        """
        Convert X from the original units to the ones used by the PLS algorithm, scaled and mean centered.
        """
        return self.x_scaler.transform(x) - self._x_center

    def _scale_y(self, y):
        return self.y_scaler.transform(y) - self._y_center

    def _unscale_x(self, xscaled):
        """
        Convert X from the units used by the PLS algorithm to the original ones.
        """
        return self.x_scaler.inverse_transform(xscaled + self._x_center)

    def _unscale_y(self, yscaled):
        return self.y_scaler.inverse_transform(yscaled + self._y_center)

    def _residual_sd(self, resid_ssx):
        """
        Pooled residual standard deviation of the training set, the S0 of DmodX. NaN if there are no degrees of freedom left,
        with as many components as X variables or with too few samples.
        """
        freedom = (self.scores_t.shape[0] - self.ncomps - 1) * (self.loadings_p.shape[0] - self.ncomps)
        return np.sqrt(np.sum(resid_ssx) / freedom) if freedom > 0 else np.nan

    def _residual_ssx(self, x):
        """

        :param x: Data matrix [n samples, m variables]
        :return: The residual Sum of Squares per sample
        """
        pred_scores = self.transform(x)

        x_reconstructed = self._scale_x(self.inverse_transform(pred_scores))
        xscaled = self._scale_x(x)
        residuals = np.sum(np.square(xscaled - x_reconstructed), axis=1)
        return residuals

    def _cummulativefit(self, x, y):
        """
        Measure the residual sum of squares of the model as components are added. The values per component are
        cumulative: entry a is the residual left by the first a + 1 components together.

        :param x: Data matrix to fit the PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Data matrix to fit the PLS model.
        :type y: numpy.ndarray, shape [n_samples, n_features]
        :return: dictionary object containing the total Sum of Squares and the cumulative residual Sum of Squares
            per component, for both the X and Y data blocks.
        :rtype: dict
        """

        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if self._isfitted is False:
            raise AttributeError('fit model first')

        xscaled = self._scale_x(x)
        yscaled = self._scale_y(y)

        # Obtain residual sum of squares for whole data set and per component
        SSX = np.sum(np.square(xscaled))
        SSY = np.sum(np.square(yscaled))
        ssx_comp = list()
        ssy_comp = list()

        scores_t = np.dot(xscaled, self.rotations_ws)
        for ncomps in range(1, self.ncomps + 1):
            t, p, c, q = (block[:, :ncomps] for block in (scores_t, self.loadings_p, self.weights_c, self.loadings_q))
            # These are different for each number of components, not only the first columns of those in the full model
            cs, b_u, b_t = _inner_relations(yscaled, t, c, q)
            # Y = TQ' (Y = Tb_tQ' in PLS canonical) and X = Ub_uP'
            ssy_comp.append(np.sum(np.square(yscaled - np.dot(t, self._scores_to_y(ncomps, b_t)))))
            ssx_comp.append(np.sum(np.square(xscaled - np.dot(np.dot(np.dot(yscaled, cs), b_u), p.T))))

        cumulative_fit = {'SSX': SSX, 'SSY': SSY, 'SSXcomp': np.array(ssx_comp), 'SSYcomp': np.array(ssy_comp)}

        return cumulative_fit

    def __sklearn_is_fitted__(self):
        """

        Used by sklearn.utils.validation.check_is_fitted, for example in a Pipeline.
        """
        return self._isfitted

    def __sklearn_clone__(self):
        """

        Used by sklearn.base.clone. The default version requires a constructor which stores its arguments unchanged.

        :return: Unfitted model with the same settings.
        """
        new = copy(self)
        # The setters copy the settings of the scalers and PLS algorithm, and remove all the fitted parameters
        new.x_scaler = self.x_scaler
        new.y_scaler = self.y_scaler
        new._isfitted = False
        new.__dict__.pop('feature_names_in_', None)
        return new

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result


# scikit-learn stops when the squared change of the weights is below tol, so its default (1e-06) leaves errors of about
# 1e-4 in the weights of models with several Y variables. Models with a single y need no iterations.
NIPALS_DEFAULTS = {'tol': 1e-12, 'max_iter': 5000}


def _inner_relations(yscaled, scores_t, weights_c, loadings_q):
    """
    Y rotations and the regression coefficients between the T and U scores:

        C* = C pinv(Q'C), b_u = pinv(S'S)S'T and b_t = pinv(T'T)T'S, with S = YC*

    C* is the mirror image of the X rotations, W* = W pinv(P'W), and the same formula as the y_rotations_ of scikit-learn.
    It is valid for any PLS algorithm. In PLS regression the Y weights and loadings are equal (C = Q), and it is then
    the same as pinv(CQ')C, but not in PLS canonical, where Y is deflated with its own scores and C is not Q.

    S is the projection of Y which can be calculated from Y alone, so b_u has to be obtained with it to predict X from Y.
    In PLS regression it is not the same as the U scores (scores_u), which are from what is left of Y after the previous
    components. In PLS canonical it is.

    :return: C*, b_u and b_t.
    :rtype: tuple of numpy.ndarray, shapes [n_responses, n_comps], [n_comps, n_comps] and [n_comps, n_comps]
    """
    # The pseudo-inverse is needed with more components than Y variables, as Q'C is then singular
    rotations_cs = np.dot(weights_c, np.linalg.pinv(np.dot(loadings_q.T, weights_c), rcond=1e-12))
    scores_u = np.dot(yscaled, rotations_cs)
    # Least squares is the same as the formulas with pinv, but more accurate when there are more components than Y
    # variables, as the U scores are then collinear
    b_u = np.linalg.lstsq(scores_u, scores_t, rcond=None)[0]
    b_t = np.linalg.lstsq(scores_t, scores_u, rcond=None)[0]
    return rotations_cs, b_u, b_t


def _rss(observed, predicted):
    """
    Residual sum of squares of each variable.
    """
    return np.sum(np.square(observed - predicted), axis=0)


def _tss(observed):
    """
    Total sum of squares of each variable, around its mean.
    """
    return np.sum(np.square(observed - np.mean(observed, axis=0)), axis=0)


def _r2(observed, predicted, sample_weight=None):
    """
    R2 of a data block, with optional sample weights. Not defined (NaN) without any variation, which is always the case for a single sample.
    """
    if np.all(observed == observed[0]):
        return np.nan
    if sample_weight is None:
        return 1 - np.sum(_rss(observed, predicted)) / np.sum(_tss(observed))
    mean = np.average(observed, axis=0, weights=sample_weight)
    return 1 - np.sum(sample_weight @ (observed - predicted) ** 2) / np.sum(sample_weight @ (observed - mean) ** 2)


def _mean_per_sample(cv_scores, n_samples):
    """
    Mean of the scores each sample had when it was in the test set. NaN for the samples which never were.

    :param list cv_scores: For each cross-validation round, pairs with the position of the sample and its scores.
    :rtype: numpy.ndarray, shape [n_samples, n_comps]
    """
    samples, scores = map(np.array, zip(*[pair for cv_round in cv_scores for pair in cv_round]))
    mean = np.full((n_samples, scores.shape[1]), np.nan)
    for sample in np.unique(samples):
        mean[sample] = scores[samples == sample].mean(axis=0)
    return mean


def _r2_held_out(observed, predicted, training):
    """
    R2 of the held-out samples of a cross-validation round, in the scale of the training set: 1 - PRESS/SS, with the SS
    around the mean of the training samples. This is the prediction available without a model, and it uses nothing from
    the held-out samples: around their own mean the R2 is too low in small test sets, and not defined for a single
    sample. Not defined (NaN) only if the held-out values are all equal to the training mean.
    """
    total = np.sum(np.square(observed - np.mean(training, axis=0)))
    return 1 - np.sum(_rss(observed, predicted)) / total if total > 0 else np.nan


def _nan_mean_std(values):
    """
    Mean and standard deviation over CV rounds, ignoring NaNs. Still NaN (without warnings) if there is nothing else.
    """
    masked = np.ma.masked_invalid(values)
    return np.ma.filled(masked.mean(axis=0), np.nan), np.ma.filled(masked.std(axis=0), np.nan)


def _permutation_pvalue(null, observed):
    """
    Permutation p-value. NaN if the metric is not defined, as a comparison with NaN would look significant.
    """
    null = null[~np.isnan(null)]
    if np.isnan(observed) or null.size == 0:
        return np.nan
    return (np.sum(null >= observed) + 1) / (null.size + 1)
