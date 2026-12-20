from copy import deepcopy

import numpy
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array
from sklearn.utils.sparsefuncs import inplace_column_scale, mean_variance_axis
from sklearn.utils.validation import check_is_fitted

"""

Source code adapted from scikit-learn preprocessing object StandardScaler.

"""

FLOAT_DTYPES = (numpy.float64, numpy.float32, numpy.float16)


class ChemometricsScaler(BaseEstimator, TransformerMixin):
    """
    Extension of Scikit-learn's StandardScaler which allows scaling by different powers of the standard deviation.

    The standard deviation is the population one (dividing by n, as in StandardScaler and numpy). Software which divides
    by n - 1 gives scaled values smaller by a factor of ((n - 1) / n) ** (scale_power / 2), the same for all variables.
    The mean and scale are always calculated in double precision, and the scaled data has the same type as the input.
    Constant variables are centered but not scaled.

    :param scale_power: To which power should the standard deviation of each variable be raised for scaling. 0: Mean centering; 0.5: Pareto; 1:Unit Variance.
    :type scale_power: Float
    :param bool copy: Copy the array containing the data.
    :param bool with_mean: Perform mean centering.
    :param bool with_std: Scale the data.
    """

    def __init__(self, scale_power=1, copy=True, with_mean=True, with_std=True):
        self.scale_power = scale_power
        self.with_mean = with_mean
        self.with_std = with_std
        self.copy = copy

    def _reset(self):
        """
        Reset internal data-dependent state of the scaler, if necessary.
        __init__ parameters are not touched.

        """

        for attribute in ('scale_', 'n_samples_seen_', 'mean_', 'var_', 'n_features_in_'):
            if hasattr(self, attribute):
                delattr(self, attribute)

    def fit(self, X, y=None):
        """
        Compute the mean and standard deviation from a dataset to use in future scaling operations.

        :param X: Data matrix to scale.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for Scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :return: Fitted object.
        :rtype: pyChemometrics.ChemometricsScaler
        """

        # Reset internal state before fitting
        self._reset()
        return self.partial_fit(X, y)

    def partial_fit(self, X, y=None):
        """
        Performs online computation of mean and standard deviation on X for later scaling.
        All of X is processed as a single batch.
        This is intended for cases when `fit` is
        not feasible due to very large number of `n_samples`
        or because X is read from a continuous stream.

        The algorithm for incremental mean
        and std is given in Equation 1.5a,b in Chan, Tony F., Gene H. Golub, and Randall J. LeVeque. "Algorithms
        for computing the sample variance: Analysis and recommendations."
        The American Statistician 37.3 (1983): 242-247

        :param X: Data matrix to scale.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for Scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :return: Fitted object.
        :rtype: pyChemometrics.ChemometricsScaler

        """

        # No need to copy, as X is not modified here
        X = check_array(X, accept_sparse=('csr', 'csc'), dtype=FLOAT_DTYPES)

        if sparse.issparse(X) and self.with_mean:
            raise ValueError(
                "Cannot center sparse matrices: pass `with_mean=False` "
                "instead. See docstring for motivation and alternatives.")

        if hasattr(self, 'n_samples_seen_'):
            self._check_n_features(X)
        else:
            self.n_features_in_ = X.shape[1]
            self.n_samples_seen_ = 0
            self.mean_ = numpy.zeros(X.shape[1])
            self.var_ = numpy.zeros(X.shape[1])

        # Even in the case of `with_mean=False`, we update the mean anyway
        # This is needed for the incremental computation of the var
        n_new = X.shape[0]
        if sparse.issparse(X):
            new_mean, new_var = mean_variance_axis(X.astype(numpy.float64), axis=0)
        else:
            new_mean, new_var = _mean_and_var(X)

        n_total = self.n_samples_seen_ + n_new
        delta = new_mean - self.mean_
        if self.with_std:
            self.var_ = (self.n_samples_seen_ * self.var_ + n_new * new_var +
                         delta ** 2 * self.n_samples_seen_ * n_new / n_total) / n_total
        else:
            self.var_ = None
        self.mean_ = self.mean_ + delta * (n_new / n_total)
        self.n_samples_seen_ = n_total

        if self.with_std:
            scale = numpy.sqrt(self.var_)
            scale[_is_constant(self.var_, self.mean_, n_total)] = 1.
            self.scale_ = scale ** self.scale_power
        else:
            self.scale_ = None

        return self

    def transform(self, X, y=None, copy=None):
        """
        Perform standardization by centering and scaling using the parameters.

        :param X: Data matrix to scale.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :param bool copy: Copy the X matrix.
        :return: Scaled version of the X data matrix.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        check_is_fitted(self)

        copy = copy if copy is not None else self.copy

        X = check_array(X, accept_sparse='csr', copy=copy, dtype=FLOAT_DTYPES, force_writeable=True)
        self._check_n_features(X)

        if sparse.issparse(X):
            if self.with_mean:
                raise ValueError(
                    "Cannot center sparse matrices: pass `with_mean=False` "
                    "instead. See docstring for motivation and alternatives.")
            if self.scale_ is not None:
                inplace_column_scale(X, 1 / self.scale_)
        else:
            # These operations are done in double precision even if X is not, and only the result is rounded
            if self.with_mean:
                X -= self.mean_
            if self.with_std:
                X /= self.scale_
        return X

    def inverse_transform(self, X, copy=None):
        """
        Scale back the data to the original representation.

        :param X: Scaled data matrix.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param bool copy: Copy the X data matrix.
        :return: X data matrix with the scaling operation reverted.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        check_is_fitted(self)

        copy = copy if copy is not None else self.copy

        X = check_array(X, accept_sparse='csr', copy=copy, dtype=FLOAT_DTYPES, force_writeable=True,
                        ensure_2d=False, ensure_all_finite=False)
        self._check_n_features(X)

        if sparse.issparse(X):
            if self.with_mean:
                raise ValueError(
                    "Cannot uncenter sparse matrices: pass `with_mean=False` "
                    "instead See docstring for motivation and alternatives.")
            if self.scale_ is not None:
                inplace_column_scale(X, self.scale_)
        else:
            if self.with_std:
                X *= self.scale_
            if self.with_mean:
                X += self.mean_

        return X

    def _check_n_features(self, X):
        """
        Make sure that X has the variables used to fit the scaler, as numpy would silently broadcast a single one.
        A vector can be a single sample, or multiple samples of a single variable.
        """
        if X.shape[-1] != self.n_features_in_ and not (X.ndim == 1 and self.n_features_in_ == 1):
            raise ValueError("X has {0} features, but this scaler was fitted with {1} features".format(
                X.shape[-1], self.n_features_in_))

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result


def _mean_and_var(X):
    """
    Mean and (population) variance of each column in double precision, whatever the type of X.
    Uses the corrected two-pass algorithm, see the Chan, Golub and LeVeque reference in partial_fit.
    The sum of the deviations from the mean would be 0 without rounding errors, so it is used to correct for these.
    """
    n_samples = X.shape[0]
    mean = numpy.mean(X, axis=0, dtype=numpy.float64)
    deviations = X - mean
    correction = numpy.sum(deviations, axis=0) / n_samples
    var = numpy.sum(deviations ** 2, axis=0) / n_samples - correction ** 2
    # The subtraction can leave a small negative number instead of 0
    return mean + correction, numpy.maximum(var, 0)


def _is_constant(var, mean, n_samples):
    """
    Detect the variables with a variance not distinguishable from the rounding errors obtained for a constant.
    This is the error bound for the two-pass algorithm, also used in the scikit-learn StandardScaler.
    """
    eps = numpy.finfo(numpy.float64).eps
    return var <= n_samples * eps * var + (n_samples * mean * eps) ** 2
