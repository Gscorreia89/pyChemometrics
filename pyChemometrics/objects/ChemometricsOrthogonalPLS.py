from copy import copy, deepcopy

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin, clone

from .ChemometricsPLS import _mean_per_sample, _nan_mean_std, _permutation_pvalue, _r2, _r2_held_out, _rss, _tss
from .ChemometricsScaler import ChemometricsScaler
from .OPLSPlotMixin import OPLSPlotMixin
from ..utils._dataframes import accept_dataframes
from ..utils import _plot_static
from ..utils._diagnostics import explained_per_variable, in_training, sample_position, suggested_ncomps
from ..utils._ortho_filter_pls import OrthogonalPLSRegression
from ..utils._splits import FixedSplits, check_groups, check_same_y, jackknife_se, permute_y

__author__ = 'gscorreia89'


# The mixins have to come before BaseEstimator, for scikit-learn to identify the type of model
# auto_wrap_output_keys=None: the set_output wrapper from scikit-learn requires the first argument of transform to be
# given by position, and here it is optional, as either x or y can be transformed
class ChemometricsOrthogonalPLS(RegressorMixin, TransformerMixin, OPLSPlotMixin, BaseEstimator,
                                auto_wrap_output_keys=None):
    """

    ChemometricsOrthogonalPLS object - Orthogonal PLS regression (O-PLS) of a single Y variable, with the algorithm of
    Trygg and Wold:

    Johan Trygg, Svante Wold, Orthogonal projections to latent structures (O-PLS), J. Chemometrics 2002; 16: 119-128

    The model has one predictive component, with the variation of X which is related to Y, and ncomps - 1 orthogonal
    components, with systematic variation of X which is not. It predicts Y exactly as a PLS model with ncomps
    components, so its R2Y and Q2Y are the same, but everything related to Y is in a single component.

    In all the parameters with one column per component (scores_t, loadings_p, weights_w, rotations_ws) the first column
    is the predictive component and the others are the orthogonal ones. The same values are available separately as
    t_pred, p_pred, w_pred, and t_ortho, p_ortho, w_ortho.

    The sign of the predictive component is not arbitrary: its scores always increase with Y.

    :param int ncomps: Total number of components: 1 predictive and ncomps - 1 orthogonal.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param yscaler: Scaler object for the Y data vector.
    :type yscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :raise TypeError: If the scaler objects are not of the right class.
    """

    """
    X = t_pred p_pred' + T_ortho P_ortho' + E, with T = XW* and W* = W(P'W)^-1
    Y = t_pred c + F = XB + F, with B = W* [c, 0, ..., 0]'
    The orthogonal scores are uncorrelated to Y, so they can't be predicted from it. The prediction of X from Y, which
    is the one used for R2X and Q2X as in ChemometricsPLS, is therefore X = u b_u p_pred', with u = y / c and
    b_u = t_pred'u / u'u.
    """

    def __init__(self, ncomps=2, xscaler=ChemometricsScaler(), yscaler=None):

        if not (isinstance(xscaler, TransformerMixin) or xscaler is None):
            raise TypeError("Scikit-learn Transformer-like object or None")
        if not (isinstance(yscaler, TransformerMixin) or yscaler is None):
            raise TypeError("Scikit-learn Transformer-like object or None")
        # 2 blocks of data = two scaling options. Without scaling the data is still mean centered
        if xscaler is None:
            xscaler = ChemometricsScaler(0, with_std=False)
        if yscaler is None:
            yscaler = ChemometricsScaler(0, with_std=False)

        self.pls_algorithm = OrthogonalPLSRegression(ncomps)
        self._ncomps = ncomps
        # Keep an unfitted copy, so that fitting never changes the scaler of another model (or the default one)
        self._x_scaler = clone(xscaler, safe=False)
        self._y_scaler = clone(yscaler, safe=False)
        self._reset()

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

        :param x: Data matrix to fit the Orthogonal PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Response to fit the Orthogonal PLS model, a single variable.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1].
        :return: Fitted model.
        :raise ValueError: If any problem occurs during fitting.
        """
        x, y = self._check_x(x), self._numeric_y(y)
        # Any cross-validation results are from the previous fit
        self.cvParameters = None
        self._fit_algorithm(x, y, **fit_params)
        self.modelParameters = self._model_statistics(x, y)
        return self

    def _fit_algorithm(self, x, y, **fit_params):
        """

        Fit only the scalers and the orthogonal PLS algorithm, which is all that is needed to obtain the model parameters
        and to predict other samples. The cross-validation models don't use the statistics also calculated by fit.

        :param numpy.ndarray x: Data matrix, shape [n_samples, n_features].
        :param numpy.ndarray y: Numeric response, shape [n_samples, 1].
        """
        xscaled = self.x_scaler.fit_transform(x)
        yscaled = self.y_scaler.fit_transform(y)

        # The algorithm always subtracts the means of the scaled data, which are not 0 for scalers without mean centering
        self._x_center = np.mean(xscaled, axis=0, dtype=np.float64)
        self._y_center = np.mean(yscaled, axis=0, dtype=np.float64)
        self.pls_algorithm.fit(xscaled, yscaled, **fit_params)

        # Expose the model parameters. The first column is the predictive component
        self.loadings_p = self.pls_algorithm.x_loadings_
        self.weights_w = self.pls_algorithm.x_weights_
        self.rotations_ws = self.pls_algorithm.x_rotations_
        self.scores_t = self.pls_algorithm.x_scores_
        self.weights_c = self.pls_algorithm.y_weights_
        self.loadings_q = self.pls_algorithm.y_loadings_
        self.scores_u = self.pls_algorithm.y_scores_
        self.beta_coeffs = self.pls_algorithm.coef_.T
        # Inner relations between the predictive scores: t_pred = u b_u and u = t_pred b_t
        t, u = self.scores_t[:, [0]], self.scores_u
        self.b_u = np.dot(u.T, t) / np.dot(u.T, u)
        self.b_t = np.dot(t.T, u) / np.dot(t.T, t)
        self._isfitted = True

    def _model_statistics(self, x, y):
        """

        Goodness-of-fit of the model for the data used to fit it.

        :param numpy.ndarray x: Data matrix, shape [n_samples, n_features].
        :param numpy.ndarray y: Numeric response, shape [n_samples, 1].
        :rtype: dict
        """
        y_observed, y_predicted = self._observed_and_predicted(x, y, 'y')
        x_observed, x_predicted = self._observed_and_predicted(x, y, 'x')
        ssx, ssy = np.sum(np.square(x_observed)), np.sum(np.square(y_observed))
        resid_ssx = self._residual_ssx(x)
        self._training_position = sample_position(self.transform(x), resid_ssx)
        return {'R2Y': _r2(y_observed, y_predicted), 'R2X': _r2(x_observed, x_predicted),
                'R2VX': explained_per_variable(x, _rss(x_observed, x_predicted), _tss(x_observed)),
                # Proportion of X described by each component (X = TP'), which is not the part predicted from Y (R2X)
                'R2Xcomp': self._explained_ss('x') / ssx,
                'SSVX': _tss(x_observed), 'SSX': ssx, 'SSY': ssy, 'S0X': self._residual_sd(resid_ssx)}

    def _check_x(self, x):
        return x.reshape(-1, 1) if x.ndim == 1 else x

    def _numeric_y(self, y):
        """

        Convert the y given by the user to the numeric column used by the algorithm.
        """
        y = np.asarray(y)
        return y.reshape(-1, 1) if y.ndim == 1 else y

    @accept_dataframes
    def fit_transform(self, x, y, **fit_params):
        """

        Fit a model to supplied data and return the scores. Equivalent to scikit-learn's TransformerMixin method.

        :param x: Data matrix to fit the Orthogonal PLS model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Response to fit the Orthogonal PLS model.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1].
        :return: Scores for the X matrix (T, with the predictive component first) and for Y (U).
        :rtype: tuple of numpy.ndarray, shape [[n_samples, n_comps], [n_samples, 1]]
        :raise ValueError: If any problem occurs during fitting.
        """
        self.fit(x, y, **fit_params)
        return self.transform(x, y)

    @accept_dataframes
    def transform(self, x=None, y=None):
        """

        Calculate the scores of any samples from the original data. Equivalent to sklearn's TransformerMixin method.

        The T scores have the predictive component in the first column, followed by the orthogonal components. The
        orthogonal variation is removed from x before the predictive scores are calculated, as it was when fitting.
        There is a single U score, u = y / c, as the orthogonal components are not related to Y.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Response.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1], or None
        :return: T scores if only x is provided, U scores if only y is provided, or both.
        :rtype: numpy.ndarray, shape [n_samples, n_comps] or [n_samples, 1], or tuple with 2 of them
        :raise ValueError: If dimensions of input data are mismatched.
        :raise AttributeError: When calling the method before the model is fitted.
        """
        if not self._isfitted:
            raise AttributeError('Model not fitted')
        if x is None and y is None:
            raise ValueError("Provide one of the data blocks, x or y")
        scores_t = None if x is None else np.dot(self._scale_x(self._check_x(x)), self.rotations_ws)
        scores_u = None if y is None else self._scale_y(self._numeric_y(y)) / self.weights_c[0, 0]
        if x is None:
            return scores_u
        return scores_t if y is None else (scores_t, scores_u)

    @accept_dataframes
    def inverse_transform(self, t=None, u=None):
        """

        Transform scores to the original data space using their corresponding loadings: X = TP' and Y = uc.
        Same logic as in scikit-learn's TransformerMixin method.

        :param t: T scores corresponding to the X data matrix, with the predictive component first.
        :type t: numpy.ndarray, shape [n_samples, n_comps] or None
        :param u: U scores corresponding to Y.
        :type u: numpy.ndarray, shape [n_samples, 1] or None
        :return: X or Y in the original data space.
        :rtype: numpy.ndarray, shape [n_samples, n_features] or [n_samples, 1]
        :raise ValueError: If dimensions of input data are mismatched.
        :raise AttributeError: When calling the method before the model is fitted.
        """
        if not self._isfitted:
            raise AttributeError('Model is not fitted')
        if t is not None and u is not None:
            raise ValueError("Provide only one of t and u, not both")
        if t is None and u is None:
            raise ValueError("Provide the scores to transform, t or u")
        if t is not None:
            return self._unscale_x(np.dot(t, self.loadings_p.T))
        return self._unscale_y(np.reshape(u, (-1, 1)) * self.weights_c[0, 0])

    @accept_dataframes
    def score(self, x, y, block_to_score='y', sample_weight=None):
        """

        Predict and calculate the R2 for the model using one of the data blocks (X or Y) provided.
        Equivalent to the scikit-learn RegressorMixin score method.

        The R2 is not defined (NaN) if there is no variation in the block to score, which is always the case for a
        single sample.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Response.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1]
        :param str block_to_score: 'y' for R2Y, from the prediction of Y with X, or 'x' for R2X, from the prediction of X with Y.
        :param sample_weight: Optional sample weights to use in scoring, 0 to ignore a sample.
        :type sample_weight: numpy.ndarray, shape [n_samples] or None
        :return: R2Y or R2X.
        :rtype: float
        :raise ValueError: If block to score argument is not acceptable or date mismatch issues with the provided data.
        """
        if block_to_score not in ['x', 'y']:
            raise ValueError("x or y are the only accepted values for block_to_score")
        observed, predicted = self._observed_and_predicted(self._check_x(x), self._numeric_y(y), block_to_score)
        if sample_weight is None:
            return _r2(observed, predicted)
        weights = np.asarray(sample_weight, dtype=float)
        if weights.shape != (len(observed),) or np.any(weights < 0) or not np.sum(weights) > 0:
            raise ValueError("sample_weight must have one value per sample, positive or 0, and not only zeros")
        used = weights > 0
        return _r2(observed[used], predicted[used], weights[used])

    def _observed_and_predicted(self, x, y, block):
        """

        Observed and predicted values of one data block, in the scale of the model, using only the other block of data
        for the prediction: Y = XB and X = u b_u p_pred'.

        :param numpy.ndarray x: Data matrix, shape [n_samples, n_features].
        :param numpy.ndarray y: Numeric response, shape [n_samples, 1].
        :param str block: Data block to predict, 'x' or 'y'.
        :return: Observed and predicted values.
        :rtype: tuple of 2 numpy.ndarray, shape [n_samples, n_variables]
        """
        # Never fit the scalers again here, as x and y can be new data
        if block == 'y':
            return self._scale_y(y), np.dot(self._scale_x(x), self.beta_coeffs)
        return self._scale_x(x), self._x_from_y(self._scale_y(y))

    def _x_from_y(self, yscaled):
        """

        X predicted from Y, both in the scale of the model. Only the predictive component is related to Y.
        """
        scores_u = yscaled / self.weights_c[0, 0]
        return np.dot(np.dot(scores_u, self.b_u), self.loadings_p[:, [0]].T)

    def _predict_y(self, x):
        """

        Y predicted from X, in the original units.
        """
        return self._unscale_y(np.dot(self._scale_x(self._check_x(x)), self.beta_coeffs))

    @accept_dataframes
    def predict(self, x=None, y=None):
        """

        Predict the values in one data block using the other. Same as its scikit-learn's RegressorMixin namesake method.

        X is predicted from Y with the predictive component only (X = u b_u p_pred'), because the orthogonal components
        are, by definition, the part of X which is not related to Y.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features] or None
        :param y: Response.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1], or None
        :return: Predicted data block (X or Y) obtained from the other data block.
        :rtype: numpy.ndarray, shape [n_samples, 1] or [n_samples, n_features]
        :raise ValueError: If no data matrix is passed, or dimensions mismatch issues with the provided data.
        :raise AttributeError: Calling the method without fitting the model before.
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        if x is not None and y is not None:
            raise ValueError("Provide only one of x and y, not both")
        if x is None and y is None:
            raise ValueError("Provide one of the data blocks, x or y")
        if x is not None:
            return self._predict_y(x)
        return self._unscale_x(self._x_from_y(self._scale_y(self._numeric_y(y))))

    @accept_dataframes
    def remove_orthogonal(self, x):
        """

        Remove from x the variation described by the orthogonal components (the orthogonal signal correction filter):
        X - T_ortho P_ortho'.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :return: Filtered data matrix, in the original units.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        if not self._isfitted:
            raise AttributeError("Model is not fitted")
        xscaled = self._scale_x(self._check_x(x))
        scores_t = np.dot(xscaled, self.rotations_ws)
        return self._unscale_x(xscaled - np.dot(scores_t[:, 1:], self.loadings_p[:, 1:].T))

    # The parameters of the predictive and of the orthogonal components, separately
    @property
    def t_pred(self):
        return None if self.scores_t is None else self.scores_t[:, [0]]

    @property
    def t_ortho(self):
        return None if self.scores_t is None else self.scores_t[:, 1:]

    @property
    def p_pred(self):
        return None if self.loadings_p is None else self.loadings_p[:, [0]]

    @property
    def p_ortho(self):
        return None if self.loadings_p is None else self.loadings_p[:, 1:]

    @property
    def w_pred(self):
        return None if self.weights_w is None else self.weights_w[:, [0]]

    @property
    def w_ortho(self):
        return None if self.weights_w is None else self.weights_w[:, 1:]

    @property
    def c_pred(self):
        return None if self.weights_c is None else self.weights_c[:, [0]]

    @property
    def u_pred(self):
        return self.scores_u

    @property
    def ncomps(self):
        return self._ncomps

    @ncomps.setter
    def ncomps(self, ncomps=1):
        """

        Setter for number of components. Re-sets the model.

        :param int ncomps: Total number of components to use in the model (1 predictive, the others orthogonal).
        """
        # To ensure changing number of components effectively resets the model
        self._ncomps = ncomps
        self.pls_algorithm.n_components = ncomps
        self._reset()

    @property
    def x_scaler(self):
        return self._x_scaler

    @x_scaler.setter
    def x_scaler(self, scaler):
        """

        Setter for the X data block scaler.

        :param scaler: The object which will handle data scaling.
        :type scaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None
        :raise TypeError: If the new scaler provided is not a valid object.
        """
        if not (isinstance(scaler, TransformerMixin) or scaler is None):
            raise TypeError("Scikit-learn Transformer-like object or None")
        if scaler is None:
            scaler = ChemometricsScaler(0, with_std=False)
        self._x_scaler = clone(scaler, safe=False)
        self._reset()

    @property
    def y_scaler(self):
        return self._y_scaler

    @y_scaler.setter
    def y_scaler(self, scaler):
        """

        Setter for the Y data block scaler.

        :param scaler: The object which will handle data scaling.
        :type scaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None
        :raise TypeError: If the new scaler provided is not a valid object.
        """
        if not (isinstance(scaler, TransformerMixin) or scaler is None):
            raise TypeError("Scikit-learn Transformer-like object or None")
        if scaler is None:
            scaler = ChemometricsScaler(0, with_std=False)
        self._y_scaler = clone(scaler, safe=False)
        self._reset()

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

    def VIP(self, component='total'):
        """

        Variable influence on projection for orthogonal PLS models (the VIP4 of Galindo-Prieto, Eriksson and Trygg),
        calculated with the loadings p of each component, normalised to a length of 1, and with the variation of both
        X and Y explained by that component. For K variables, the total is

            VIP_tot^2 = (K / 2) * (sum_a(p_a^2 SSX_a) / SSX_explained + sum_a(p_a^2 SSY_a) / SSY_explained)

        with the sums over all the components. The predictive ('predictive') and orthogonal ('orthogonal') VIP have
        the same expression, with the sums over their own components only, and with K / 2 replaced by

            K_part = K / (SSX_part / SSX_explained + SSY_part / SSY_explained)

        where SSX_part and SSY_part are the variation explained by those components. The orthogonal components
        explain nothing of the single Y, so only the predictive one has the second term.

        Each of the three has a mean square of 1, so variables above 1 are more important than the average for that
        part of the model. The predictive VIP shows the variables related to Y, and the orthogonal VIP those with
        systematic variation which is not. The square of the total is the mean of the other two squared, weighted by
        the share of the explained variation, SSX_part / SSX_explained + SSY_part / SSY_explained, of each part.

        Galindo-Prieto, B., Eriksson, L. and Trygg, J. "Variable influence on projection (VIP) for orthogonal projections
        to latent structures (OPLS)." Journal of Chemometrics 28 (2014): 623-632

        :param str component: 'total', 'predictive' or 'orthogonal'.
        :return: The vector with the calculated VIP values.
        :rtype: numpy.ndarray, shape [n_features]
        :raise ValueError: If component is not a valid option.
        :raise AttributeError: Calling method without a fitted model.
        """
        if self._isfitted is False:
            raise AttributeError("Model is not fitted")
        columns = {'total': slice(None), 'predictive': slice(0, 1), 'orthogonal': slice(1, None)}
        if component not in columns:
            raise ValueError("component must be total, predictive or orthogonal")
        # Squared loadings as a proportion of the squared length of each component. An orthogonal component which
        # could not be calculated has a vector of zeros, and explains nothing
        squared = np.square(self.loadings_p)
        lengths = np.sum(squared, axis=0)
        squared = np.divide(squared, lengths, out=np.zeros_like(squared), where=lengths > 0)
        ssx, ssy = self._explained_ss('x'), self._explained_ss('y')
        share = (ssx / np.sum(ssx) + ssy / np.sum(ssy))[columns[component]]
        influence = np.dot(squared[:, columns[component]], share)
        # The shares of all the components add to 2. A model without orthogonal components has no orthogonal VIP
        if np.sum(share) <= 0:
            return np.zeros(self.loadings_p.shape[0])
        return np.sqrt(self.loadings_p.shape[0] * influence / np.sum(share))

    def _explained_ss(self, block='y'):
        """

        Sum of squares of a data block explained by each component. The scores of all the components are orthogonal to
        each other, so component a explains (t_a't_a)(p_a'p_a) of X. Only the predictive one explains Y, (t't)c^2.

        :param str block: Data block, 'x' or 'y'.
        :return: Explained sum of squares per component, the predictive one first.
        :rtype: numpy.ndarray, shape [n_comps]
        """
        loadings = self.loadings_q if block == 'y' else self.loadings_p
        return np.sum(np.square(self.scores_t), axis=0) * np.sum(np.square(loadings), axis=0)

    def _selected_comps(self, orth_comps):
        """

        Position of the predictive component and of the chosen orthogonal ones in the scores.
        """
        if orth_comps is None:
            return list(range(self.ncomps))
        orth_comps = [int(comp) for comp in np.atleast_1d(orth_comps)]
        if any(not 0 <= comp < self.ncomps - 1 for comp in orth_comps):
            raise ValueError("This model has {0} orthogonal component(s), numbered from 0".format(self.ncomps - 1))
        return [0] + [comp + 1 for comp in orth_comps]

    def hotelling_T2(self, orth_comps=(0,), alpha=0.05):
        """

        Obtain the parameters for the Hotelling T2 ellipse at the desired significance level, for the predictive
        component and the chosen orthogonal components.

        :param list orth_comps: Orthogonal components to use together with the predictive one, starting from 0. None
            for all. The default is the first one, or only the predictive component in a model without orthogonal ones.
        :param float alpha: Significance level for the F statistic.
        :return: The Hotelling T2 ellipse radii, the predictive component first.
        :rtype: numpy.ndarray
        :raise ValueError: If the model doesn't have the requested components.
        """
        if self._isfitted is False:
            raise AttributeError("Model is not fitted")
        if self.ncomps == 1 and orth_comps is not None and tuple(np.atleast_1d(orth_comps)) == (0,):
            orth_comps = []
        comps = self._selected_comps(orth_comps)
        nsamples, ncomps = self.scores_t.shape[0], len(comps)
        variance = np.sum(self.scores_t[:, comps] ** 2, axis=0) / (nsamples - 1)

        # Limit of T2, the sum of t^2/variance(t), for a new observation. Multiplied by the (unbiased) variance of each
        # component gives the squared radius of the ellipse
        limit = ncomps * (nsamples ** 2 - 1) / (nsamples * (nsamples - ncomps))
        limit = limit * st.f.ppf(1 - alpha, ncomps, nsamples - ncomps)
        return np.sqrt(limit * variance)

    @accept_dataframes
    def x_residuals(self, x, scale=True):
        """

        Residuals of the X block, the part of x which is not explained by any of the components: E = X - TP'.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param bool scale: Return the residuals in the scale used by the model (True) or in the raw data scale (False).
        :return: Matrix with the residuals.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        x = self._check_x(x)
        x_reconstructed = self.inverse_transform(t=self.transform(x))
        if scale:
            return self._scale_x(x) - self._scale_x(x_reconstructed)
        return x - x_reconstructed

    @accept_dataframes
    def dmodx(self, x):
        """

        Normalised DmodX measure, the distance of each sample to the model with all its components.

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
        s0 = self.modelParameters['S0X']
        if np.isnan(s0):
            raise ValueError("DmodX is not defined for this model, as it has too many components for the number of "
                             "variables or samples")
        x = self._check_x(x)
        resids_ssx = self._residual_ssx(x)
        dmodx = np.sqrt(resids_ssx / (self.loadings_p.shape[0] - self.ncomps)) / s0
        nsamples = self.scores_t.shape[0]
        correction = np.sqrt(nsamples / (nsamples - self.ncomps - 1))
        training = in_training(sample_position(self.transform(x), resids_ssx), self._training_position)
        return np.where(training, correction * dmodx, dmodx)

    def leverages(self):
        """
        Calculate the leverages for each observation, h = 1/N + t(T'T)^-1t', with the scores of all the components. The
        1/N term is for the mean. The sum of the leverages is the number of components plus 1.

        :return: The leverage (H) for each observation
        :rtype: numpy.ndarray
        """
        if self._isfitted is False:
            raise AttributeError("Model is not fitted")
        t = self.scores_t
        return 1 / t.shape[0] + np.sum(np.dot(t, np.linalg.inv(np.dot(t.T, t))) * t, axis=1)

    def _dmodx_fcrit(self, x, alpha=0.05):
        """

        Critical value for DmodX. The ratio of residual variances (s/s0)^2 is what approximately follows the F distribution,
        and DmodX is s/s0, so the limit is the square root of the F quantile.
        """
        # Always from the samples used to fit the model, as x can be new data
        nsamples = self.scores_t.shape[0]
        return np.sqrt(st.f.ppf(1 - alpha, x.shape[1] - self.ncomps,
                                (nsamples - self.ncomps - 1) * (x.shape[1] - self.ncomps)))

    @accept_dataframes
    def outlier(self, x, orth_comps=None, measure='T2', alpha=0.05):
        """

        Use the Hotelling T2 or DmodX measure and F statistic to screen for outlier candidates.

        :param x: Data matrix [n samples, m variables]
        :param orth_comps: Orthogonal components to use together with the predictive one (for Hotelling T2 only),
            starting from 0. All by default.
        :param measure: Hotelling T2 or DmodX
        :param alpha: Significance level
        :return: List with row indices of X matrix
        """
        if measure not in ['T2', 'DmodX']:
            raise ValueError("measure must be T2 (Hotelling T2) or DmodX")
        x = self._check_x(x)
        if measure == 'T2':
            scores = self.transform(x)[:, self._selected_comps(orth_comps)]
            t2 = self.hotelling_T2(orth_comps=orth_comps, alpha=alpha)
            return np.where(((scores ** 2) / t2 ** 2).sum(axis=1) > 1)[0]
        return np.where(self.dmodx(x) > self._dmodx_fcrit(x, alpha))[0]

    @accept_dataframes
    def cross_validation(self, x, y, cv_method=None, outputdist=False, groups=None):
        """

        Cross-validation method for the model. Calculates Q2 and cross-validated estimates for all model parameters.

        Q2Y and Q2X are 1 - PRESS/SS, with both sums over the values in the test sets, in the scale of the respective
        training set. SS is the variation around the mean of the whole dataset. The R2Y and R2X of the held-out samples of
        each round (MeanR2Y_Test, MeanR2X_Test, Rounds) are instead around the mean of the training samples of that
        round, which uses nothing from the held-out ones. Q2Y is the same as the one of a PLS model
        with the same number of components. Q2X is for the prediction of X from Y, as R2X.

        The ``Stdev_`` values of the model parameters (loadings, weights, rotations, coefficients, and the total, predictive and
        orthogonal VIP) are Martens jackknife
        standard errors, to be used as their uncertainty. For the performance metrics, these are standard deviations
        between cross-validation rounds. The parameters have one column per component, the predictive one first.

        The results from any previous cross-validation are replaced, and they are removed when the model is fitted again.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Response.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1]
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            GroupKFold if there are groups (with one fold per group if there are less than 7).
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param bool outputdist: Output the values of every cross-validation round.
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, otherwise Q2 is too optimistic. cv_method must do that too (GroupKFold, LeaveOneGroupOut,
            GroupShuffleSplit...).
        :type groups: array-like, shape [n_samples], or None
        :return: Adds a dictionary cvParameters to the object, containing the cross validation results
        :raise TypeError: If the cv_method passed is not a scikit-learn CrossValidator object.
        :raise ValueError: If the x and y data matrices are invalid.
        """
        if cv_method is not None and not (hasattr(cv_method, 'split') and hasattr(cv_method, 'get_n_splits')):
            raise TypeError("Scikit-learn cross-validation object please")
        x, y = self._check_x(x), self._numeric_y(y)
        splits = FixedSplits(cv_method, x, groups, y.ravel())
        # Check if global model is fitted... and if not, fit it using all of X
        if self._isfitted is False:
            self.fit(x, y)
        self.cvParameters = self._cross_validate(x, y, splits, outputdist)
        return None

    def _cross_validate(self, x, y, splits, outputdist=False, each_round=None):
        """

        Cross-validation of the orthogonal PLS model.

        :param numpy.ndarray x: Data matrix, shape [n_samples, n_features].
        :param numpy.ndarray y: Numeric response, shape [n_samples, 1].
        :param FixedSplits splits: The training and test sets.
        :param each_round: Function called with the model of each round and its training and test sample indices.
        :return: The results, as stored in cvParameters.
        :rtype: dict
        """
        # Make a copy of the object, to ensure the internal state doesn't come out differently from the
        # cross validation method call...
        cv_model = deepcopy(self)
        # The parameters of each round are compared with those from all the samples in x and y, which might not be the
        # data used to fit this model
        full_model = deepcopy(self)
        full_model._fit_algorithm(x, y)

        names = {'Loadings_p': 'loadings_p', 'Weights_w': 'weights_w', 'Rotations_ws': 'rotations_ws', 'Beta': 'beta_coeffs',
                 'VIP': 'VIP total', 'VIP_Predictive': 'VIP predictive', 'VIP_Orthogonal': 'VIP orthogonal'}

        def parameter(model, attribute):
            return model.VIP(attribute[4:]) if attribute.startswith('VIP ') else getattr(model, attribute)

        cv_parameters = {name: [] for name in names}
        cv_train_scores, cv_test_scores, n_training = [], [], []
        r2 = {name: {'Training': [], 'Held-out': []} for name in ('R2Y', 'R2X')}

        # Predictive residual sum of squares of each variable, and Sum of Squares of the same test set values around the
        # mean of the whole dataset. Both in each round, because every training set has its own scaling, and some
        # methods (like ShuffleSplit) don't test every sample exactly once
        pressy, pressx, ssy, ssx = np.zeros(1), np.zeros(x.shape[1]), np.zeros(1), np.zeros(x.shape[1])

        for train, test in splits.split():
            cv_model._fit_algorithm(x[train], y[train])
            n_training.append(len(train))
            xtrain, xtrain_pred = cv_model._observed_and_predicted(x[train], y[train], 'x')
            ytrain, ytrain_pred = cv_model._observed_and_predicted(x[train], y[train], 'y')
            r2['R2X']['Training'].append(_r2(xtrain, xtrain_pred))
            r2['R2Y']['Training'].append(_r2(ytrain, ytrain_pred))
            xtest, xpred = cv_model._observed_and_predicted(x[test], y[test], 'x')
            ytest, ypred = cv_model._observed_and_predicted(x[test], y[test], 'y')
            # Around the mean of the training samples, which uses nothing from the held-out ones
            r2['R2X']['Held-out'].append(_r2_held_out(xtest, xpred, xtrain))
            r2['R2Y']['Held-out'].append(_r2_held_out(ytest, ypred, ytrain))

            pressx += _rss(xtest, xpred)
            pressy += _rss(ytest, ypred)
            ssx += np.sum(np.square(xtest - np.mean(cv_model._scale_x(x), axis=0)), axis=0)
            ssy += np.sum(np.square(ytest - np.mean(cv_model._scale_y(y), axis=0)), axis=0)

            # The signs are defined by the algorithm (the predictive scores increase with Y), so the parameters of
            # different rounds can be compared without aligning them
            for name, attribute in names.items():
                cv_parameters[name].append(parameter(cv_model, attribute))
            cv_train_scores.append([*zip(train, cv_model.scores_t)])
            cv_test_scores.append([*zip(test, np.dot(xtest, cv_model.rotations_ws))])
            if each_round is not None:
                each_round(cv_model, train, test)

        r2 = {name: {part: np.array(values) for part, values in parts.items()} for name, parts in r2.items()}
        results = {'Q2X': 1 - np.sum(pressx) / np.sum(ssx), 'Q2Y': 1 - np.sum(pressy) / np.sum(ssy),
                   'Q2VX': explained_per_variable(x, pressx, ssx)}
        for name, parts in r2.items():
            results['Mean' + name + '_Training'] = np.mean(parts['Training'])
            results['Stdev' + name + '_Training'] = np.std(parts['Training'])
            # The R2 is not defined if the held-out values are all equal to the training mean
            results['Mean' + name + '_Test'], results['Stdev' + name + '_Test'] = _nan_mean_std(parts['Held-out'])
        for name, attribute in names.items():
            values = np.array(cv_parameters[name])
            results['Mean_' + name] = values.mean(axis=0)
            results['Stdev_' + name] = jackknife_se(values, parameter(full_model, attribute), x.shape[0], n_training)
            if outputdist:
                results['CV_' + name] = values
        results['Rounds'] = r2
        results['Held_Out_Scores_t'] = _mean_per_sample(cv_test_scores, x.shape[0])
        if outputdist:
            results['CV_Train_Scores_t'] = cv_train_scores
            results['CV_Test_Scores_t'] = cv_test_scores
        return results

    def _selection_splits(self, x, y, cv_method, groups):
        """

        Numeric response and cross-validation splits used to choose the number of components. Called on a fitted model.

        :return: The response, shape [n_samples, 1], and the FixedSplits.
        """
        y = self._numeric_y(y)
        return y, FixedSplits(cv_method, x, groups, y.ravel())

    @accept_dataframes
    def scree_plot(self, x, y, total_comps=5, cv_method=None, groups=None):
        """

        Plot of the R2Y and Q2Y of the models with 0, 1, ... orthogonal components, to aid in the selection of their
        number. There is always 1 predictive component, so total_comps - 1 is the largest number of orthogonal ones.

        The suggestion is the number after which Q2Y stabilizes: the next component increases it by less than 5%, or
        decreases it. The orthogonal components don't change the predictions of a PLS model with the same total
        number of components, so R2Y, Q2Y and the suggestion are the same as from ChemometricsPLS.scree_plot.

        R2X_Predictive and R2X_Orthogonal show how the variation of X is divided between the predictive component and
        the orthogonal ones in each model.

        The Q2Y of the suggested model can be optimistic, because the same samples were used to choose it.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Response (or the class of each sample, for the discriminant analysis).
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1]
        :param int total_comps: Maximum number of components to fit: 1 predictive and total_comps - 1 orthogonal.
        :param cv_method: scikit-learn CrossValidator object, by default a random 7-fold, or GroupKFold if there are groups.
        :param groups: Group of each sample, to be kept together, as in cross_validation.
        :return: Dictionary with R2Y, Q2Y, R2X_Predictive and R2X_Orthogonal per number of components, the suggested
            number of components (Suggested_ncomps, to use as ncomps) and of orthogonal components (Suggested_orthogonal),
            both None if Q2Y is still increasing.
        :rtype: dict
        :raise ValueError: If total_comps is less than 2, or the data are invalid.
        """
        if cv_method is not None and not (hasattr(cv_method, 'split') and hasattr(cv_method, 'get_n_splits')):
            raise TypeError("Scikit-learn cross-validation object please")
        if total_comps < 2:
            raise ValueError("total_comps must be at least 2, to compare different numbers of components")
        x = self._check_x(x)
        model = deepcopy(self)
        r2y, r2x_pred, r2x_ortho, press, total_ss, splits = [], [], [], np.zeros(total_comps), 0, None
        for ncomps in range(1, total_comps + 1):
            model.ncomps = ncomps
            model.fit(x, y)
            parameters = model.modelParameters.get('PLS', model.modelParameters)
            explained = model._explained_ss('x') / parameters['SSX']
            r2y.append(parameters['R2Y'])
            r2x_pred.append(explained[0])
            r2x_ortho.append(np.sum(explained[1:]))
            if splits is None:
                # Same splits for all, so that the differences are only due to the number of components
                y_numeric, splits = model._selection_splits(x, y, cv_method, groups)
            for training, test in splits.split():
                model._fit_algorithm(x[training], y_numeric[training])
                observed, predicted = model._observed_and_predicted(x[test], y_numeric[test], 'y')
                press[ncomps - 1] += np.sum(_rss(observed, predicted))
                if ncomps == 1:
                    # Around the mean of the whole dataset, in the scale of the training set, as in cross_validation
                    total_ss += np.sum(np.square(observed - np.mean(model._scale_y(y_numeric), axis=0)))
        r2y, q2 = np.array(r2y), 1 - press / total_ss
        suggested = suggested_ncomps(q2)

        ax = _plot_static.component_bars({'R2Y': r2y, 'Q2Y': q2}, False, 'Selection of the number of components', 'R2Y/Q2Y',
                                         suggested)
        ax.set_xticklabels(['1 + {0}'.format(ncomps - 1) for ncomps in range(1, total_comps + 1)])
        ax.set_xlabel('Number of components (predictive + orthogonal)')
        if suggested is None:
            print("Consider exploring a higher number of orthogonal components")
        else:
            print("Q2Y measure stabilizes (increase of less than 5% of previous value or decrease) at {0} orthogonal "
                  "component(s): ncomps = {1}".format(suggested - 1, suggested))
        if np.max(q2) <= 0:
            print("Q2Y is never positive: these models don't predict Y")
        plt.show()

        return {'R2Y': r2y, 'Q2Y': q2, 'R2X_Predictive': np.array(r2x_pred), 'R2X_Orthogonal': np.array(r2x_ortho),
                'Suggested_ncomps': suggested, 'Suggested_orthogonal': None if suggested is None else suggested - 1}

    # Metrics with a p-value in the permutation test
    _permutation_metrics = ('Q2Y', 'R2Y_Test')

    @accept_dataframes
    def permutation_test(self, x, y, nperms=1000, cv_method=None, groups=None):
        """

        Permutation test for the model. Outputs permuted null distributions for model performance metrics (Q2X/Q2Y)
        and most model parameters.

        The model is fitted and cross-validated with Y in a random order, many times. If the real model is better than
        chance, its Q2Y is higher than (almost) all of those. An orthogonal PLS model predicts Y as the PLS model with
        the same number of components, so the result for Q2Y is that of the PLS permutation test.

        The observed values are calculated with the same cv_method and groups as the permuted ones, so these can be different
        from the ones in cvParameters, which don't change. They are returned under the 'Observed' key.

        With groups, whole groups exchange their Y values, instead of the samples. The replicates of a subject
        are not independent, and shuffling them separately gives p-values which are too small.

        The sign of the components is defined by the permuted Y of each model (the predictive scores increase with it),
        so the permuted parameters are not aligned with those of the real model.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Response.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1]
        :param int nperms: Number of permutations to perform.
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            GroupKFold if there are groups.
        :type cv_method: BaseCrossValidator, BaseShuffleSplit or None
        :param groups: Group of each sample, as in cross_validation. All the samples of a group must have the same Y.
        :type groups: array-like, shape [n_samples], or None
        :return: Permuted null distributions for the metrics and model parameters (with the observed metrics under
            'Observed'), and the permutation p-values, (number of permuted values >= observed + 1) / (nperms + 1).
        :rtype: tuple of 2 dict
        """
        x, y = self._check_x(x), self._permutation_y(y)
        # Check if global model is fitted... and if not, fit it using all of X
        if self._isfitted is False:
            self.fit(x, y)
        groups = check_groups(groups, len(x))
        check_same_y(y, groups)
        # The observed values, to compare with the null distributions
        observed = deepcopy(self)
        observed.cross_validation(x, y, cv_method=cv_method, groups=groups)
        observed = observed._permutation_values()

        # Make a copy of the object, to ensure the internal state doesn't come out differently
        permuted, null = deepcopy(self), {}
        for _ in range(nperms):
            perm_y = permute_y(y, groups)
            permuted.fit(x, perm_y)
            permuted.cross_validation(x, perm_y, cv_method=cv_method, groups=groups)
            for name, value in permuted._permutation_values().items():
                null.setdefault(name, []).append(value)
        null = {name: np.array(values) for name, values in null.items()}
        null['Observed'] = {metric: observed[metric] for metric in self._permutation_metrics}
        pvalues = {metric: _permutation_pvalue(null[metric], observed[metric]) for metric in self._permutation_metrics}
        return null, pvalues

    def _permutation_y(self, y):
        """

        The Y given by the user, in the form which is shuffled in the permutation test and given to fit.
        """
        return self._numeric_y(y)

    def _permutation_values(self):
        """

        Metrics and parameters of a fitted and cross-validated model which are kept for each permutation.
        """
        # The classifier keeps the results of the orthogonal PLS model separately
        fitted = self.modelParameters.get('PLS', self.modelParameters)
        validated = self.cvParameters.get('PLS', self.cvParameters)
        return {'R2Y': fitted['R2Y'], 'R2X': fitted['R2X'], 'Q2Y': validated['Q2Y'], 'Q2X': validated['Q2X'],
                'R2Y_Test': float(validated['MeanR2Y_Test']), 'R2X_Test': float(validated['MeanR2X_Test']),
                'Loadings_p': self.loadings_p, 'Weights_w': self.weights_w, 'Rotations_ws': self.rotations_ws,
                'Beta': self.beta_coeffs, 'VIP': self.VIP()}

    def _scale_x(self, x):
        """
        Convert X from the original units to the ones used by the algorithm, scaled and mean centered.
        """
        return self.x_scaler.transform(x) - self._x_center

    def _scale_y(self, y):
        return self.y_scaler.transform(y) - self._y_center

    def _unscale_x(self, xscaled):
        """
        Convert X from the units used by the algorithm to the original ones.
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
        :return: The residual Sum of Squares per sample, after all the components
        """
        xscaled = self._scale_x(x)
        scores_t = np.dot(xscaled, self.rotations_ws)
        return np.sum(np.square(xscaled - np.dot(scores_t, self.loadings_p.T)), axis=1)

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
        # The setters copy the settings of the scalers and algorithm, and remove all the fitted parameters
        new.x_scaler = self.x_scaler
        new.y_scaler = self.y_scaler
        new._isfitted = False
        new.__dict__.pop('feature_names_in_', None)
        return new
