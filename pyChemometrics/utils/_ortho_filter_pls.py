"""

Algorithm for PLS with built in filtering of the Y orthogonal variation present in the X block, as described in:

Johan Trygg, Svante Wold, Orthogonal projections to latent structures (O-PLS), J. Chemometrics 2002; 16: 119-128

"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils.validation import check_is_fitted

__author__ = 'gscorreia89'


class OrthogonalPLSRegression(RegressorMixin, BaseEstimator):
    """

    Orthogonal PLS regression (O-PLS) of a single Y variable, with the NIPALS algorithm of Trygg and Wold (2002).

    The model has one predictive component, with all the variation of X which is related to Y, and n_components - 1
    orthogonal components, with variation of X which is not. In each round:

        w = X'y / ||X'y||                 (weights of the predictive component, the same in every round)
        t = Xw, p = X't / t't             (predictive scores and loadings of the current X)
        w_o = p - (w'p)w, w_o / ||w_o||   (the part of the loadings which is not in the direction related to Y)
        t_o = Xw_o, p_o = X't_o / t_o't_o (orthogonal scores and loadings)
        X = X - t_o p_o'                  (the orthogonal variation is removed from X)

    and the predictive component is calculated at the end, with what is left of X: t = Xw, p = X't / t't, c = y't / t't.

    The predictions of Y are the same as those of a PLS regression with n_components, but all of them come from a
    single component, which is easier to interpret.

    The first column of every fitted attribute is the predictive component, and the others the orthogonal ones, in the
    order they were removed.

    :param int n_components: Total number of components: 1 predictive and n_components - 1 orthogonal.
    :param bool copy: Copy the data matrices. Otherwise X is replaced by its residuals.

    After fitting: x_weights_ (W), x_loadings_ (P), x_scores_ (T) and x_rotations_ (W* = W(P'W)^-1, with T = XW*), with
    one column per component; y_weights_ and y_loadings_ (c, which is 0 for the orthogonal components) with a single row;
    y_scores_ (u = y / c); coef_, with shape [1, n_features] as in scikit-learn; x_mean_ and y_mean_.
    """

    def __init__(self, n_components=2, copy=True):
        self.n_components = n_components
        self.copy = copy

    def fit(self, X, y):
        """
        :param X: Data matrix to fit the orthogonal PLS model.
        :type X: numpy.ndarray, shape [n_samples, n_features].
        :param y: Response to fit the orthogonal PLS model. A single variable.
        :type y: numpy.ndarray, shape [n_samples] or [n_samples, 1].
        :return: Fitted object.
        :raise ValueError: If there is more than one Y variable, Y is constant, or the number of components is not valid.
        """
        check_consistent_length(X, y)
        X = check_array(X, dtype=np.float64, copy=self.copy, ensure_min_samples=2)
        y = check_array(y, dtype=np.float64, copy=True, ensure_2d=False)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError("This orthogonal PLS algorithm is for a single Y variable (or 2 classes). With several Y "
                             "variables the weights of the predictive components change when the orthogonal variation is "
                             "removed, and a different algorithm is required")
        n_samples, n_features = X.shape
        if not 1 <= self.n_components <= n_features:
            raise ValueError("Invalid number of components: {0}".format(self.n_components))

        self.x_mean_, self.y_mean_ = X.mean(axis=0), y.mean(axis=0)
        X -= self.x_mean_
        y -= self.y_mean_

        weights = np.zeros((n_features, self.n_components))
        loadings = np.zeros((n_features, self.n_components))
        scores = np.zeros((n_samples, self.n_components))

        # The weights of the predictive component. The orthogonal scores are uncorrelated to y (t_o'y = w_o'X'y = 0,
        # as w_o is orthogonal to w), so removing them from X doesn't change X'y, and w is calculated only once
        w = np.dot(X.T, y)
        norm = np.linalg.norm(w)
        if not norm > np.finfo(np.float64).eps * max(np.linalg.norm(X) * np.linalg.norm(y), 1):
            raise ValueError("Y is constant or has no relation with X, so there is no predictive component")
        w /= norm

        for k in range(1, self.n_components):
            t = np.dot(X, w)
            p = np.dot(X.T, t) / np.dot(t.T, t)
            # What is in the loadings but not in the weights is the systematic variation of X unrelated to y
            w_ortho = p - np.dot(w.T, p) * w
            norm = np.linalg.norm(w_ortho)
            if norm < 1e-10 * np.linalg.norm(p):
                warnings.warn("There is no orthogonal variation left in X after {0} orthogonal component(s). The remaining "
                              "ones are 0".format(k - 1))
                break
            w_ortho /= norm
            t_ortho = np.dot(X, w_ortho)
            p_ortho = np.dot(X.T, t_ortho) / np.dot(t_ortho.T, t_ortho)
            X -= np.dot(t_ortho, p_ortho.T)
            weights[:, [k]], loadings[:, [k]], scores[:, [k]] = w_ortho, p_ortho, t_ortho

        # The predictive component, from X without the orthogonal variation
        t = np.dot(X, w)
        weights[:, [0]], loadings[:, [0]], scores[:, [0]] = w, np.dot(X.T, t) / np.dot(t.T, t), t
        c = (np.dot(y.T, t) / np.dot(t.T, t)).item()

        self.x_weights_ = weights
        self.x_loadings_ = loadings
        self.x_scores_ = scores
        # The orthogonal components don't model Y: their scores are uncorrelated to it
        self.y_weights_ = np.zeros((1, self.n_components))
        self.y_weights_[0, 0] = c
        self.y_loadings_ = self.y_weights_.copy()
        self.y_scores_ = y / c
        # Rotations from the input space to the scores: T = XW(P'W)^-1 = XW*. This is valid for any sequence of
        # deflations with t_k = X_k w_k and X_k+1 = X_k - t_k p_k', and so also for the orthogonal components
        self.x_rotations_ = np.dot(weights, np.linalg.pinv(np.dot(loadings.T, weights)))
        self.coef_ = np.dot(self.x_rotations_, self.y_loadings_.T).T
        self.intercept_ = self.y_mean_
        self.n_features_in_ = n_features
        return self

    def transform(self, X, copy=True):
        """

        Calculate the scores of X.

        :param X: Data matrix.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :return: Scores, with the predictive component in the first column.
        :rtype: numpy.ndarray, shape [n_samples, n_components]
        """
        check_is_fitted(self, 'x_mean_')
        X = check_array(X, copy=copy, dtype=np.float64)
        return np.dot(X - self.x_mean_, self.x_rotations_)

    def predict(self, X, copy=True):
        """

        Predict Y from X.

        :param X: Data matrix.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :return: Predicted Y.
        :rtype: numpy.ndarray, shape [n_samples, 1]
        """
        check_is_fitted(self, 'x_mean_')
        X = check_array(X, copy=copy, dtype=np.float64)
        return np.dot(X - self.x_mean_, self.coef_.T) + self.y_mean_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
