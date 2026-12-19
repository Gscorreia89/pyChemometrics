from copy import copy, deepcopy

import numpy as np
import scipy.stats as st
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA as skPCA
from sklearn.model_selection import KFold

from .ChemometricsScaler import ChemometricsScaler
from .PCAPlotMixin import PCAPlotMixin
from ..utils._dataframes import accept_dataframes
from ..utils._diagnostics import explained_per_variable, in_training, sample_position
from ..utils._splits import FixedSplits, check_groups, default_cv, jackknife_se

__author__ = 'gd2212'


class ChemometricsPCA(BaseEstimator, PCAPlotMixin):
    """

    ChemometricsPCA object - Wrapper for sklearn.decomposition PCA algorithms, with tailored methods
    for Chemometric Data analysis.

    :param ncomps: Number of PCA components desired.
    :type ncomps: int
    :param sklearn.decomposition._BasePCA pca_algorithm: scikit-learn PCA models (inheriting from _BasePCA).
    :param scaler: The object which will handle data scaling.
    :type scaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None
    :param kwargs pca_type_kwargs: Keyword arguments to be passed during initialization of pca_algorithm. The default for
     the scikit-learn PCA is svd_solver='full', an exact solution. With very large datasets, 'arpack' is faster and also exact.
    :raise TypeError: If the pca_algorithm or scaler objects are not of the right class.
    """

    # Constant usage of kwargs might look excessive but ensures that most things from scikit-learn can be used directly
    # no matter what PCA algorithm is used
    def __init__(self, ncomps=2, pca_algorithm=skPCA, scaler=ChemometricsScaler(), **pca_type_kwargs):

        try:
            # The 'auto' option of scikit-learn uses a random approximation with large datasets, which is not accurate for
            # the minor components and gives different results each time
            if pca_algorithm is skPCA:
                pca_type_kwargs = {'svd_solver': 'full', **pca_type_kwargs}
            # Perform the check with is instance but avoid abstract base class runs. PCA needs number of comps anyway!
            init_pca_algorithm = pca_algorithm(n_components=ncomps, **pca_type_kwargs)
            if not isinstance(init_pca_algorithm, (BaseEstimator, TransformerMixin)):
                raise TypeError("Scikit-learn model please")
            if not (isinstance(scaler, TransformerMixin) or scaler is None):
                raise TypeError("Scikit-learn Transformer-like object or None")
            if scaler is None:
                scaler = ChemometricsScaler(0, with_std=False)

            # TODO try adding partial fit methods
            # Add a check for partial fit methods? As in deploy partial fit child class if PCA is incremental??
            # By default it will work, but having the partial_fit function acessible might be usefull
            # Method hook in case the underlying pca algo allows partial fit?

            # The kwargs provided for the model are exactly the same as those
            # go and check for these examples the correct exception to throw when kwarg is not valid
            # TODO: Set the sklearn params for PCA to be a junction of the custom ones and the "core" params of model
            # overall aim is to make the object a "scikit-learn" object mimick
            self.pca_algorithm = init_pca_algorithm

            # Most initialized as None, before object is fitted.
            self.scores = None
            self.loadings = None
            self._ncomps = ncomps
            # Keep an unfitted copy, so that fitting never changes the scaler of another model (or the default one)
            self._scaler = clone(scaler, safe=False)
            self.cvParameters = None
            self.modelParameters = None
            self._isfitted = False

        except TypeError as terp:
            print(terp.args[0])
            raise terp

    @accept_dataframes
    def fit(self, x, y=None, **fit_params):
        """

        Perform model fitting on the provided x data matrix and calculate basic goodness-of-fit metrics.
        Equivalent to scikit-learn's default BaseEstimator method.

        :param x: Data matrix to fit the PCA model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :param y: Ignored, only present for scikit-learn ``Pipeline`` compatibility.
        :param kwargs fit_params: Keyword arguments to be passed to the .fit() method of the core sklearn model.
        :return: Fitted model.
        :raise ValueError: If any problem occurs during fitting.
        """

        try:
            # Any cross-validation results are from the previous fit
            self.cvParameters = None
            xscaled = self._fit_algorithm(x, **fit_params)
            self.scores = self.pca_algorithm.transform(xscaled)
            ss = np.sum((xscaled - np.mean(xscaled, 0)) ** 2, axis=0)
            rss = np.sum((xscaled - self.pca_algorithm.inverse_transform(self.scores)) ** 2, axis=0)
            # variance explained from scikit-learn stored as well
            self.modelParameters = {'R2X': 1 - (np.sum(rss) / np.sum(ss)), 'R2VX': explained_per_variable(x, rss, ss),
                                    'SSVX': ss,
                                    'VarExp': self.pca_algorithm.explained_variance_,
                                    'VarExpRatio': self.pca_algorithm.explained_variance_ratio_}

            # For "Normalised" DmodX calculation
            resid_ssx = self._residual_ssx(x)
            self._training_position = sample_position(self.scores, resid_ssx)
            s0 = np.sqrt(resid_ssx.sum()/((self.scores.shape[0] - self.ncomps - 1)*(x.shape[1] - self.ncomps)))
            self.modelParameters['S0'] = s0
            return self

        except ValueError as verr:
            raise verr

    def _fit_algorithm(self, x, **fit_params):
        """

        Fit only the scaler and the PCA algorithm, which is all that is needed to obtain the loadings and to predict other
        samples. The cross-validation models don't use the scores and statistics also calculated by fit.

        :param x: Data matrix to fit the PCA model.
        :type x: numpy.ndarray, shape [n_samples, n_features].
        :return: The scaled data.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        # The scaler is never None, because the constructor and setter replace it with one which does mean centering.
        # This gives consistent results with and without scaling (same type of data scale expected for fitting,
        # returned by inverse_transform, etc)
        xscaled = self.scaler.fit_transform(x)
        self.pca_algorithm.fit(xscaled, **fit_params)
        # Kernel PCA and other non-linear methods might not have explicit loadings - safeguard against this
        if hasattr(self.pca_algorithm, 'components_'):
            self.loadings = self.pca_algorithm.components_
        self._isfitted = True
        return xscaled

    def _partial_fit(self, x):
        """
        under construction...
        :param x:
        :return:
        """
        # TODO partial fit support
        return NotImplementedError

    @accept_dataframes
    def fit_transform(self, x, y=None, **fit_params):
        """

        Fit a model and return the scores, as per the scikit-learn's TransformerMixin method.

        :param x: Data matrix to fit and project.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Ignored, only present for scikit-learn ``Pipeline`` compatibility.
        :param kwargs fit_params: Optional keyword arguments to be passed to the fit method.
        :return: PCA projections (scores) corresponding to the samples in X.
        :rtype: numpy.ndarray, shape [n_samples, n_comps]
        :raise ValueError: If there are problems with the input or during model fitting.
        """

        try:
            self.fit(x, **fit_params)
            return self.transform(x)
        except ValueError as exp:
            raise exp

    @accept_dataframes
    def transform(self, x):
        """

        Calculate the projections (scores) of the x data matrix. Similar to scikit-learn's TransformerMixin method.

        :param x: Data matrix to fit and project.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param kwargs transform_params: Optional keyword arguments to be passed to the transform method.
        :return: PCA projections (scores) corresponding to the samples in X.
        :rtype: numpy.ndarray, shape [n_samples, n_comps]
        :raise ValueError: If there are problems with the input or during model fitting.
        """
        try:
            if self.scaler is not None:
                xscaled = self.scaler.transform(x)
                return self.pca_algorithm.transform(xscaled)
            else:
                return self.pca_algorithm.transform(x)
        except ValueError as verr:
            raise verr

    @accept_dataframes
    def score(self, x, y=None, sample_weight=None):
        """

        Return the average log-likelihood of all samples. Same as the underlying score method from the scikit-learn
        PCA objects.

        :param x: Data matrix to score model on.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param y: Ignored, only present for scikit-learn ``Pipeline`` compatibility.
        :param numpy.ndarray sample_weight: Optional sample weights during scoring.
        :return: Average log-likelihood over all samples.
        :rtype: float
        :raises ValueError: if the data matrix x provided is invalid.
        """
        try:
            # Not all sklearn pca objects have a "score" method...
            score_method = getattr(self.pca_algorithm, "score", None)
            if not callable(score_method):
                raise NotImplementedError
            # Scaling check for consistency
            if self.scaler is not None:
                xscaled = self.scaler.transform(x)
                return self.pca_algorithm.score(xscaled, sample_weight)
            else:
                return self.pca_algorithm.score(x, sample_weight)
        except ValueError as verr:
            raise verr

    @accept_dataframes
    def inverse_transform(self, scores):
        """

        Transform scores to the original data space using the principal component loadings.
        Similar to scikit-learn's default TransformerMixin method.

        :param scores: The projections (scores) to be converted back to the original data space.
        :type scores: numpy.ndarray, shape [n_samples, n_comps]
        :return: Data matrix in the original data space.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        :raises ValueError: If the dimensions of score mismatch the number of components in the model.
        """
        # Scaling check for consistency
        if self.scaler is not None:
            xinv_prescaled = self.pca_algorithm.inverse_transform(scores)
            xinv = self.scaler.inverse_transform(xinv_prescaled)
            return xinv
        else:
            return self.pca_algorithm.inverse_transform(scores)

    @accept_dataframes
    def _press_impute_pinv(self, x, var_to_pred):
        """

        Single value imputation method, essential to use in the cross-validation.
        In theory can also be used to do missing data imputation.
        Based on the Eigenvector_PRESS calculation as described in:
        1) Bro et al, Cross-validation of component models: A critical look at current methods,
        Analytical and Bioanalytical Chemistry 2008 - doi: 10.1007/s00216-007-1790-1
        2) amoeba's answer on CrossValidated: http://stats.stackexchange.com/a/115477

        :param x: Data matrix in the original data space.
        :type x: numpy.ndarray, shape [n_samples, n_comps]
        :param int var_to_pred: which variable is to be imputed from the others.
        :return: Imputed X matrix.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        :raise ValueError: If there is any error during the imputation process.
        """

        # NOTE: cross_validation uses _press_impute_erfk for efficient column-wise PRESS.
        # This method is retained for missing data imputation use cases.
        try:
            # Scaling check for consistency
            if self.scaler is not None:
                xscaled = self._scale_x(x)
            else:
                xscaled = x
            # Following from reference 1
            to_pred = np.delete(xscaled, var_to_pred, axis=1)
            topred_loads = np.delete(self.loadings.T, var_to_pred, axis=0)
            imputed_x = np.dot(np.dot(to_pred, np.linalg.pinv(topred_loads).T), self.loadings)
            if self.scaler is not None:
                imputed_x = self.scaler.inverse_transform(imputed_x + self._x_center)
            return imputed_x
        except ValueError as verr:
            raise verr

    def _press_impute_erfk(self, xtest_scaled):
        """

        Efficient column-wise PRESS computation using the Sherman-Morrison rank-1 update.
        Replaces the per-column loop and pinv calls in cross_validation (press_impute=True path)
        with a closed-form leverage-correction formula:

            eⱼ = (xⱼ - x̂ⱼ) / (1 - hⱼ)

        where x̂ⱼ is the PCA reconstruction of column j and hⱼ = ||pⱼ||² is the variable leverage
        (j-th diagonal of the hat matrix H = P (P^T P)^{-1} P^T).

        For sklearn PCA the loadings are orthonormal (P^T P = I_r), so H = P P^T and the formula
        reduces to a single matrix multiply for the reconstruction plus an element-wise
        leverage correction — no column loop, no pseudoinverse computation.

        For non-orthonormal loadings (e.g. PLSRegression-derived) the general form is used:
        S = solve(P^T P, P^T) and h = diag(P S).

        Reference: Camacho, J., Ferrer, A. (2012). Cross-validation in PCA models with the
        element-wise k-fold (ekf) algorithm: theoretical aspects. Journal of Chemometrics,
        26(7), 361-373.

        :param xtest_scaled: Scaled test data (already transformed by the fold scaler).
        :type xtest_scaled: numpy.ndarray, shape [n_test, n_features]
        :return: PRESS of each variable for the test fold.
        :rtype: numpy.ndarray, shape [n_features]
        :raise ValueError: If any problem occurs during computation.
        """
        try:
            P = self.loadings.T                             # (p, r)
            A = P.T @ P                                     # (r, r)

            # For sklearn PCA, A == I_r (orthonormal components), so solve() reduces to P^T.
            # Use solve rather than inv to avoid forming the explicit inverse.
            S = np.linalg.solve(A, P.T)                    # (r, p): A^{-1} P^T

            # Variable leverages: diagonal of H = P S = P A^{-1} P^T
            h = np.einsum('jr,rj->j', P, S)               # (p,)

            # PCA reconstruction via the hat matrix — one matrix multiply
            T = xtest_scaled @ P                            # (n_test, r)
            X_hat = T @ S                                   # (n_test, p)

            # Leverage-corrected residuals (column-wise PRESS without explicit deletion)
            resid = xtest_scaled - X_hat                    # (n_test, p)
            # With a leverage of 1 the components model the variable on its own, with no relation to the others (always
            # the case with as many components as variables). These can only predict its mean, which is 0
            unrelated = 1 - h < 1e-10
            resid = np.where(unrelated, xtest_scaled, resid / np.where(unrelated, 1, 1 - h))
            return np.sum(resid ** 2, axis=0)
        except ValueError as verr:
            raise verr

    @property
    def ncomps(self):
        try:
            return self._ncomps
        except AttributeError as atre:
            raise atre

    @ncomps.setter
    def ncomps(self, ncomps):
        """

        Setter for number of components.

        :param int ncomps: Number of components to use in the model.
        :raise AttributeError: If there is a problem changing the number of components and resetting the model.
        """
        # To ensure changing number of components effectively resets the model
        try:
            self._ncomps = ncomps
            self._isfitted = False
            self.pca_algorithm = clone(self.pca_algorithm, safe=True)
            self.pca_algorithm.n_components = ncomps
            self.modelParameters = None
            self.loadings = None
            self.scores = None
            self.cvParameters = None
            return None
        except AttributeError as atre:
            raise atre

    @property
    def scaler(self):
        try:
            return self._scaler
        except AttributeError as atre:
            raise atre

    @scaler.setter
    def scaler(self, scaler):
        """

        Setter for the model scaler.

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

            # Keep an unfitted copy, so that fitting never changes the scaler of another model (or the default one)
            self._scaler = clone(scaler, safe=False)
            self._isfitted = False
            self.pca_algorithm = clone(self.pca_algorithm, safe=True)
            self.modelParameters = None
            self.loadings = None
            self.scores = None
            self.cvParameters = None
            return None

        except AttributeError as atre:
            raise atre
        except TypeError as typerr:
            raise typerr

    def hotelling_T2(self, comps=None, alpha=0.05):
        """

        Obtain the parameters for the Hotelling T2 ellipse at the desired significance level.

        :param list comps:
        :param float alpha: Significance level
        :return: The Hotelling T2 ellipsoid radii at vertex
        :rtype: numpy.ndarray
        :raise AtributeError: If the model is not fitted
        :raise ValueError: If the components requested are higher than the number of components in the model
        :raise TypeError: If comps is not None or list/numpy 1d array and alpha a float
        """

        try:
            if self._isfitted is False:
                raise AttributeError("Model is not fitted")
            nsamples = self.scores.shape[0]
            if comps is None:
                ncomps = self.ncomps
                ellips = np.sum(self.scores ** 2, axis=0) / (nsamples - 1)
            else:
                ncomps = len(comps)
                ellips = np.sum(self.scores[:, comps] ** 2, axis=0) / (nsamples - 1)

            # Limit of T2, the sum of t^2/variance(t), for a new observation. Multiplied by the (unbiased) variance of each
            # component gives the squared radius of the ellipse
            fs = ncomps * (nsamples ** 2 - 1) / (nsamples * (nsamples - ncomps))
            fs = fs * st.f.ppf(1-alpha, ncomps, nsamples - ncomps)

            hoteling_t2 = list()
            for comp in range(ncomps):
                hoteling_t2.append(np.sqrt((fs * ellips[comp])))

            return np.array(hoteling_t2)

        except AttributeError as atre:
            raise atre
        except ValueError as valerr:
            raise valerr
        except TypeError as typerr:
            raise typerr

    @property
    def _x_center(self):
        """
        The means of the scaled training data, which are always subtracted by the PCA algorithm. They are 0 for a scaler
        which does mean centering, but not for others (centering on the median, scaling to a range, no centering, etc).
        Some of the alternative algorithms, like TruncatedSVD, don't subtract anything.
        """
        return getattr(self.pca_algorithm, 'mean_', 0)

    def _scale_x(self, x):
        """
        Convert x from the original units to the ones used by the PCA loadings, scaled and mean centered.
        """
        return self.scaler.transform(x) - self._x_center

    def _residual_ssx(self, x):
        """

        :param x: Data matrix [n samples, m variables]
        :return: The residual Sum of Squares per sample
        """
        pred_scores = self.transform(x)

        x_reconstructed = self.scaler.transform(self.inverse_transform(pred_scores))
        xscaled = self.scaler.transform(x)
        residuals = np.sum((xscaled - x_reconstructed)**2, axis=1)
        return residuals

    @accept_dataframes
    def x_residuals(self, x, scale=True):
        """

        Residuals of the PCA model, the part of x which is not explained by the components: E = X - TP'.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param bool scale: Return the residuals in the scale used by the model (True) or in the raw data scale (False).
        :return: Matrix with the residuals.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        x_reconstructed = self.inverse_transform(self.transform(x))
        if scale:
            return self.scaler.transform(x) - self.scaler.transform(x_reconstructed)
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
        """
        resids_ssx = self._residual_ssx(x)
        s = np.sqrt(resids_ssx/(self.loadings.shape[1] - self.ncomps))
        dmodx = np.sqrt((s/self.modelParameters['S0'])**2)
        nsamples = self.scores.shape[0]
        correction = np.sqrt(nsamples / (nsamples - self.ncomps - 1))
        training = in_training(sample_position(self.transform(x), resids_ssx), self._training_position)
        return np.where(training, correction * dmodx, dmodx)

    def leverages(self):
        """

        Calculate the leverages for each observation, h = 1/N + t(T'T)^-1t'. The 1/N term is for the mean, and is not
        present in algorithms which don't subtract it, like TruncatedSVD. The sum of the leverages is the number of
        components plus 1.

        :return: The leverage (H) for each observation
        :rtype: numpy.ndarray
        """
        mean_leverage = 1 / self.scores.shape[0] if hasattr(self.pca_algorithm, 'mean_') else 0
        return mean_leverage + np.sum(np.dot(self.scores, np.linalg.inv(np.dot(self.scores.T, self.scores))) * self.scores, axis=1)

    @accept_dataframes
    def cross_validation(self, x, cv_method=None, outputdist=False, press_impute=True, bicv=False,
                         bicv_row_folds=5, bicv_col_folds=5, groups=None):
        """

        Cross-validation method for the model. Calculates cross-validated estimates for Q2X and other
        model parameters.

        Q2X is 1 - PRESS/SS, with both sums over the values in the test sets, in the scale of the respective training
        set. SS is the variation around the mean of the whole dataset. Q2VX is the same for each variable, only with its own
        values. It is NaN for constant variables.

        Stdev_Loadings is the Martens jackknife standard error of the loadings, to be used as their uncertainty. The other
        ``Stdev_`` values are standard deviations between cross-validation rounds.

        The results from any previous cross-validation are replaced, and they are removed when the model is fitted again.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param cv_method: An instance of a scikit-learn CrossValidator object, by default a random 7-fold, or
            GroupKFold if there are groups (with one fold per group if there are less than 7).
        :type cv_method: BaseCrossValidator or None
        :param bool outputdist: Output the whole distribution for the cross validated parameters.
            Useful when using ShuffleSplit or CrossValidators other than KFold.
        :param bool press_impute: Predict each value of the test set from the other variables of the same sample. If False,
            use row wise cross-validation, where the value being predicted is also used to obtain the scores. The
            Q2X is then too optimistic and increases with every component, so it can't be used to select their number.
        :param bool bicv: Additionally compute bi-cross-validated Q2X (Q2X_BCV) via _bicross_validation.
            See Owen & Perry (2009), Bi-cross-validation of the SVD and the nonnegative matrix factorization.
        :param int bicv_row_folds: Number of row folds for bi-cross-validation.
        :param int bicv_col_folds: Number of column folds for bi-cross-validation.
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            always kept together, also in the bi-cross-validation. Otherwise Q2X is too optimistic, as each sample is
            predicted by a model which already has its replicates. cv_method must keep them together too (GroupKFold,
            LeaveOneGroupOut, GroupShuffleSplit...).
        :type groups: array-like, shape [n_samples], or None
        :return: Adds a dictionary cvParameters to the object, containing the cross validation results
        :rtype: dict
        :raise TypeError: If the cv_method passed is not a scikit-learn CrossValidator object.
        :raise ValueError: If the x data matrix or the groups are invalid, or cv_method divides a group.
        """

        try:

            if cv_method is not None and not (hasattr(cv_method, 'split') and hasattr(cv_method, 'get_n_splits')):
                raise TypeError("Scikit-learn cross-validation object please")
            splits = FixedSplits(cv_method, x, groups)

            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False or self.loadings is None:
                self.fit(x)
            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            cv_pipeline = deepcopy(self)

            # Initialise predictive residual sum of squares of each variable (for whole CV routine)
            total_press = np.zeros(x.shape[1])
            # Sum of Squares of the same test set values around the mean of the whole dataset. It is obtained in each round
            # because every training set has its own scaling, which is also the one of the PRESS, and some methods
            # (like ShuffleSplit) don't test every sample exactly once
            total_ss = np.zeros(x.shape[1])
            # Initialise list for loadings and for the VarianceExplained in the test set values
            # Check if model has loadings, as in case of kernelPCA these are not available
            if hasattr(self.pca_algorithm, 'components_'):
                loadings = []
                # The loadings of each round are compared with those from all the samples in x, which might not be the
                # data used to fit this model
                full_model = deepcopy(self)
                full_model._fit_algorithm(x)
                full_loadings = full_model.loadings

            # cv_varexplained_training is a list containing lists with the SingularValue/Variance Explained metric
            # as obtained in the training set during fitting.
            # cv_varexplained_test is a single R2X measure obtained from using the
            # model fitted with the training set in the test set.
            cv_varexplained_training = []
            cv_varexplained_test = []
            n_training = []

            # press_impute = False performs Row/Observation-Wise CV, where each value is used to predict itself
            # See Bro R. et al, Cross-validation of component models: A critical look at current methods,
            # Analytical and Bioanalytical Chemistry 2008
            for xtrain, xtest in splits.split():
                cv_pipeline._fit_algorithm(x[xtrain, :])
                n_training.append(len(xtrain))
                # Calculate R2/Variance Explained in test set
                # To calculate an R2X in the test set

                xscaled = cv_pipeline._scale_x(x)
                xtest_scaled = xscaled[xtest, :]

                tss = np.sum((xtest_scaled) ** 2)
                total_ss += np.sum((xtest_scaled - np.mean(xscaled, axis=0)) ** 2, axis=0)
                # Append the var explained in training set for this round and loadings for this round
                cv_varexplained_training.append(cv_pipeline.pca_algorithm.explained_variance_ratio_)
                if hasattr(self.pca_algorithm, 'components_'):
                    loadings.append(cv_pipeline.loadings)

                if press_impute is True:
                    press_testset = cv_pipeline._press_impute_erfk(xtest_scaled)
                    cv_varexplained_test.append(1 - (np.sum(press_testset) / tss))
                    total_press += press_testset
                else:
                    # RSS for row wise cross-validation
                    pred_scores = cv_pipeline.transform(x[xtest, :])
                    pred_x = cv_pipeline._scale_x(cv_pipeline.inverse_transform(pred_scores))
                    rss = np.sum(np.square(xtest_scaled - pred_x), axis=0)
                    total_press += rss
                    cv_varexplained_test.append(1 - (np.sum(rss) / tss))

            # Create matrices for each component loading containing the cv values in each round
            # nrows = nrounds, ncolumns = n_variables
            # Check that the PCA model has loadings
            if hasattr(self.pca_algorithm, 'components_'):
                cv_loads = []
                for comp in range(0, self.ncomps):
                    cv_loads.append(np.array([load[comp] for load in loadings]))

                # Align loadings due to sign indeterminacy.
                # The solution followed here is to select the sign that gives a more similar profile to the
                # Loadings calculated with the whole data.
                # TODO add scores for CV scores, but still need to check the best way to do it properly
                # Don't want to enforce the common "just average everything" and interpret score plot behaviour...
                for cvround in range(0, len(loadings)):
                    for currload in range(0, self.ncomps):
                        choice = np.argmin(np.array([np.sum(np.abs(full_loadings[currload] - cv_loads[currload][cvround, :])),
                                                     np.sum(
                                                         np.abs(full_loadings[currload] - cv_loads[currload][cvround, :] * -1))]))
                        if choice == 1:
                            cv_loads[currload][cvround, :] = -1 * cv_loads[currload][cvround, :]

            # Q^2X
            q_squared = 1 - (np.sum(total_press) / np.sum(total_ss))
            # Always a new dictionary, to never mix the results with those from a previous cross-validation
            cv_parameters = {'Mean_VarExpRatio_Training': np.array(cv_varexplained_training).mean(axis=0),
                             'Stdev_VarExpRatio_Training': np.array(cv_varexplained_training).std(axis=0),
                             'Mean_VarExp_Test': np.mean(cv_varexplained_test),
                             'Stdev_VarExp_Test': np.std(cv_varexplained_test),
                             'Q2X': q_squared,
                             'Q2VX': explained_per_variable(x, total_press, total_ss),
                             'Rounds': {'R2X': {'Training': np.sum(cv_varexplained_training, axis=1),
                                                'Held-out': np.array(cv_varexplained_test)}}}
            if outputdist is True:
                cv_parameters['CV_VarExpRatio_Training'] = cv_varexplained_training
                cv_parameters['CV_VarExp_Test'] = cv_varexplained_test
            # Check that the PCA model has loadings
            if hasattr(self.pca_algorithm, 'components_'):
                cv_parameters['Mean_Loadings'] = [np.mean(load, 0) for load in cv_loads]
                cv_parameters['Stdev_Loadings'] = [jackknife_se(cv_load, load, x.shape[0], n_training)
                                                   for cv_load, load in zip(cv_loads, full_loadings)]
                if outputdist is True:
                    cv_parameters['CV_Loadings'] = cv_loads

            if bicv is True:
                cv_parameters['Q2X_BCV'] = self._bicross_validation(x, row_folds=bicv_row_folds,
                                                                    col_folds=bicv_col_folds, groups=groups)
            self.cvParameters = cv_parameters
            return None

        except TypeError as terp:
            raise terp
        except ValueError as verr:
            raise verr

    def _bicross_validation(self, x, row_folds=5, col_folds=5, groups=None):
        """

        Bi-cross-validation for PCA. Partitions both rows and columns into folds and predicts each
        held-out submatrix block from the remaining three blocks via the rank-r truncated SVD:

            X̂_BD = X_BC @ V_r @ diag(1/S_r) @ U_r.T @ X_AD

        which is equivalent to X_BC @ pinv_r(X_AC) @ X_AD using the rank-r pseudoinverse of the
        training block X_AC, without materialising the full pseudoinverse.

        Reference: Owen & Perry (2009), Bi-cross-validation of the SVD and the nonnegative matrix
        factorization, Annals of Applied Statistics, 3(2), 564-594.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param int row_folds: Number of row (sample) folds.
        :param int col_folds: Number of column (variable) folds.
        :param groups: Group of each sample, to be kept in the same row fold, or None.
        :return: Q2X_BCV, the bi-cross-validated predictive variance explained.
        :rtype: float
        :raise ValueError: If any problem occurs during fitting.
        """
        try:
            n, p = x.shape
            r = self.ncomps

            groups = check_groups(groups, n)
            row_splits = list(default_cv(row_folds, groups).split(np.arange(n), groups=groups))
            col_splits = list(KFold(n_splits=col_folds, shuffle=True).split(np.arange(p)))

            total_press = 0.0
            total_ss = 0.0

            for row_train_idx, row_test_idx in row_splits:
                # The held out samples can't be used in the centering and scaling
                scaler = clone(self.scaler, safe=False).fit(x[row_train_idx])
                xscaled = scaler.transform(x)
                if hasattr(self.pca_algorithm, 'mean_'):
                    xscaled = xscaled - np.mean(xscaled[row_train_idx], axis=0)

                for col_train_idx, col_test_idx in col_splits:

                    X_AC = xscaled[np.ix_(row_train_idx, col_train_idx)]  # train rows, train cols
                    X_BC = xscaled[np.ix_(row_test_idx,  col_train_idx)]  # test rows,  train cols
                    X_AD = xscaled[np.ix_(row_train_idx, col_test_idx)]   # train rows, test cols
                    X_BD = xscaled[np.ix_(row_test_idx,  col_test_idx)]   # held-out block

                    # Guard: rank cannot exceed the smaller dimension of the training block
                    rank = min(r, X_AC.shape[0] - 1, X_AC.shape[1] - 1)

                    U_r, S_r, Vt_r = np.linalg.svd(X_AC, full_matrices=False)
                    # Nor the number of components with any variance, as these are divided by it
                    rank = min(rank, np.sum(S_r > S_r[0] * max(X_AC.shape) * np.finfo(float).eps))
                    U_r  = U_r[:, :rank]    # (n_A, rank)
                    S_r  = S_r[:rank]       # (rank,)
                    Vt_r = Vt_r[:rank, :]   # (rank, p_C)

                    # X̂_BD = X_BC @ V_r @ diag(1/S_r) @ U_r.T @ X_AD
                    T_B      = X_BC @ Vt_r.T / S_r   # (n_B, rank): test-row scores, S-scaled
                    C_D      = U_r.T @ X_AD           # (rank, p_D)
                    X_hat_BD = T_B @ C_D              # (n_B, p_D)

                    total_press += np.sum((X_BD - X_hat_BD) ** 2)
                    total_ss    += np.sum(X_BD ** 2)

            return 1.0 - total_press / total_ss

        except ValueError as verr:
            raise verr

    #@staticmethod
    #def stop_cond(model, x):
    #    stop_check = getattr(model, modelParameters)
    #    if stop_check > 0:
    #        return True
    #    else:
    #        return False

    def _goodness_by_ncomps(self, x, total_comps, splits):
        """

        R2X and Q2X of the models with 1, 2, ... total_comps components, the same as from fit and cross_validation.

        :param numpy.ndarray x: Data
        :param int total_comps: Maximum number of components
        :param FixedSplits splits: Cross-validation splits, the same for every number of components.
        :return: Generator with a (R2X, Q2X) tuple per number of components.
        """
        if not self._has_nested_components(x, total_comps, splits):
            for ncomps in range(1, total_comps + 1):
                model = deepcopy(self)
                model.ncomps = ncomps
                model.fit(x)
                model.cross_validation(x, cv_method=splits)
                yield model.modelParameters['R2X'], model.cvParameters['Q2X']
            return

        # Only the largest model has to be fitted for each training set, as it contains all the others
        model = deepcopy(self)
        model.ncomps = total_comps
        xscaled = model._fit_algorithm(x)
        scores = model.pca_algorithm.transform(xscaled)
        r2 = np.cumsum(np.sum(scores ** 2, axis=0)) / np.sum((xscaled - np.mean(xscaled, axis=0)) ** 2)

        press, total_ss = np.zeros(total_comps), 0
        for training, test in splits.split():
            model._fit_algorithm(x[training])
            loadings = model.loadings
            xscaled = model._scale_x(x)
            total_ss += np.sum((xscaled[test] - np.mean(xscaled, axis=0)) ** 2)
            for ncomps in range(1, total_comps + 1):
                model.loadings = loadings[:ncomps]
                press[ncomps - 1] += np.sum(model._press_impute_erfk(xscaled[test]))
        yield from zip(r2, 1 - press / total_ss)

    def _has_nested_components(self, x, total_comps, splits):
        """

        Check if the first components are the same whatever their total number. This is only certain for the exact
        solutions of PCA: not for random approximations (which can also be selected by 'auto'), or for other algorithms.
        """
        algorithm = self.pca_algorithm
        if type(algorithm) is not skPCA or algorithm.whiten or algorithm.svd_solver in ('auto', 'randomized'):
            return False
        # If there are too many components the models are fitted one by one, and only fail if these are really reached
        smallest = min([x.shape[1], x.shape[0]] + [len(training) for training, _ in splits.split()])
        return total_comps < smallest or (total_comps == smallest and algorithm.svd_solver != 'arpack')

    @accept_dataframes
    def _screecv_optimize_ncomps(self, x, total_comps=5, cv_method=None, stopping_condition=None, groups=None):
        """

        Routine to optimize number of components quickly using Cross validation and stabilization of Q2X.

        :param numpy.ndarray x: Data
        :param int total_comps:
        :param sklearn.BaseCrossValidator cv_method: By default a random 7-fold, or groupkfold if there are groups
        :param None or float stopping_condition:
        :param groups: Group of each sample, such as the subject in a study with replicates. The samples of a group are
            kept together, so cv_method must do that too (GroupKFold, LeaveOneGroupOut...).
        :return:
        """
        r2, q2 = [], []
        # Same splits for all, so that the differences are only due to the number of components
        splits = FixedSplits(cv_method, x, groups)

        for current_r2, current_q2 in self._goodness_by_ncomps(x, total_comps, splits):
            # Stopping condition on Q2, assuming stopping_condition is a float encoding percentage of increase from
            # previous Q2X
            # Exclude first component since there is nothing to compare with...
            if isinstance(stopping_condition, float) and len(q2) > 0:
                if (current_q2 - q2[-1]) / abs(q2[-1]) < stopping_condition:
                    # Stop the loop
                    break
            # Flexible case to be implemented, to allow many other stopping conditions
            elif callable(stopping_condition):
                pass
            r2.append(current_r2)
            q2.append(current_q2)

        r2, q2 = np.array(r2), np.array(q2)

        results_dict = {'R2X_Scree': r2, 'Q2X_Scree': q2, 'Scree_n_components': len(r2)}
        # If cross-validation has been called
        if self.cvParameters is not None:
            self.cvParameters['R2X_Scree'] = r2
            self.cvParameters['Q2X_Scree'] = q2
            self.cvParameters['Scree_n_components'] = len(r2)
        # In case cross_validation wasn't called before.
        else:
            self.cvParameters = {'R2X_Scree': r2, 'Q2X_Scree': q2, 'Scree_n_components': len(r2)}

        return results_dict

    def _dmodx_fcrit(self, x, alpha=0.05):
        """

        Critical value for DmodX. The ratio of residual variances (s/s0)^2 is what approximately follows the F distribution,
        and DmodX is s/s0, so the limit is the square root of the F quantile.

        :param x: Data matrix [n samples, m variables]
        :param alpha: Significance level
        :return: The critical value
        """

        # Degrees of freedom for the PCA model (denominator in F-stat) calculated as suggested in
        # Faber, Nicolaas (Klaas) M., Degrees of freedom for the residuals of a
        # principal component analysis - A clarification, Chemometrics and Intelligent Laboratory Systems 2008
        # Always from the samples used to fit the model, as x can be new data
        nsamples = self.scores.shape[0]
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
    def permutationtest_loadings(self, x, nperms=1000):
        """

        Permutation test to assess significance of magnitude of value for variable in component loading vector.
        Can be used to test importance of variable to the loading vector.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param int nperms: Number of permutations.
        :return: Permuted null distribution for loading vector values.
        :rtype: numpy.ndarray, shape [ncomps, n_perms, n_features]
        :raise ValueError: If there is a problem with the input x data or during the procedure.
        """
        # TODO: Work in progress, more as a curiosity
        try:
            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False or self.loadings is None:
                self.fit(x)
            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            permute_class = deepcopy(self)
            # The columns are shuffled in place, so don't do it in the data of the user
            x = np.array(x)
            # Initalise list for loading distribution
            permuted_loads = [np.zeros((nperms, x.shape[1])) for _ in range(permute_class.ncomps)]
            for permutation in range(0, nperms):
                for var in range(0, x.shape[1]):
                    # Copy original column order, shuffle array in place...
                    orig = np.copy(x[:, var])
                    np.random.shuffle(x[:, var])
                    # ... Fit model and replace original data
                    permute_class.fit(x)
                    x[:, var] = orig
                    # Store the loadings for each permutation component-wise
                    # Align them first due to sign indeterminacy. Each is from a different model, with its own signs
                    signs = np.where(np.sum(permute_class.loadings * self.loadings, axis=1) < 0, -1, 1)
                    for loading in range(0, permute_class.ncomps):
                        permuted_loads[loading][permutation, var] = signs[loading] * permute_class.loadings[loading][var]
            return permuted_loads
        except ValueError as verr:
            raise verr

    @accept_dataframes
    def permutationtest_components(self, x, nperms=1000):
        """
        Permutation test for the variance explained by each component. Every variable is shuffled independently, so the
        null distribution is for variables without any correlation.

        :param x: Data matrix.
        :type x: numpy.ndarray, shape [n_samples, n_features]
        :param int nperms: Number of permutations.
        :return: Permuted null distribution for the proportion of variance explained (VarExpRatio).
        :rtype: list with n_perms numpy.ndarray, shape [ncomps]
        :raise ValueError: If there is a problem with the input data.
        """
        # TODO: Work in progress, more out of curiosity
        try:
            # Check if global model is fitted... and if not, fit it using all of X
            if self._isfitted is False:
                self.fit(x)
            # Make a copy of the object, to ensure the internal state doesn't come out differently from the
            # cross validation method call...
            permute_class = deepcopy(self)
            # Initalise list for loading distribution
            permuted_varExp = []
            for permutation in range(0, nperms):
                # Shuffle each variable independently, to remove the correlation between them
                permute_class.fit(np.column_stack([np.random.permutation(column) for column in x.T]))
                permuted_varExp.append(permute_class.modelParameters['VarExpRatio'])
            return permuted_varExp

        except ValueError as verr:
            raise verr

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
        # The setter copies the settings of the scaler and PCA algorithm, and removes all the fitted parameters
        new.scaler = self.scaler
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
