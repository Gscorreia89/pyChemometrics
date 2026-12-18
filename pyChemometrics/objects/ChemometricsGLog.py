import warnings

import numpy
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils.validation import check_is_fitted

from pyChemometrics.objects.ChemometricsScaler import ChemometricsScaler, FLOAT_DTYPES


class ChemometricsGLog(BaseEstimator, TransformerMixin):
    """
    Variance stabilising generalised logarithm (glog) transform, followed by centering and scaling.

    The transform is z = ln(x - offset + sqrt((x - offset)^2 + lambda)). It is meant for data with both additive and
    multiplicative noise, where the variance of a measurement with mean m is var_add + var_mult * (m - offset)^2.
    It behaves as a logarithm for intensities well above sqrt(lambda), and is linear for those well below it, so it is
    also defined for zeros and negative numbers. The variance is stabilised when lambda = var_add / var_mult.

    Lambda (and optionally the offset) is estimated from the data in fit. The same values are used for all variables,
    which should therefore be in the same units. The estimates maximise the likelihood of a model where, after the
    transform, the measurements of each variable vary around the mean of their group of replicates with normal errors
    of the same variance for all variables, as in:

    Durbin, B.P. and Rocke, D.M. "Estimation of transformation parameters for microarray data."
    Bioinformatics 19.11 (2003): 1360-1367

    Parsons, H.M. et al. "Improved classification accuracy in 1- and 2-dimensional NMR metabolomics data using the
    variance stabilising generalised logarithm transformation." BMC Bioinformatics 8 (2007): 234

    The parameters should describe the technical noise, so the best data to estimate them are replicates, such as
    quality control (QC) samples. Without ``groups``, all samples are taken as replicates of each other, and the
    differences between them, biological or not, are included in the noise. This normally makes lambda too small.

    The object can be used as the scaler of any of the models in this package. These keep an unfitted copy of the
    scaler, and train it again with the data given to the model (only the training set during cross-validation).
    To use parameters estimated from QC samples, pass their values instead::

        qc = ChemometricsGLog().fit(x_qc)
        model = ChemometricsPCA(scaler=ChemometricsGLog(lam=qc.lambda_, offset=qc.offset_))

    :param lam: Value of lambda, in squared units of the data. If None, it is estimated from the data.
    :type lam: float or None
    :param offset: Value of the offset, the signal measured when there is nothing to detect. If None, it is estimated from the data, which requires variables with an intensity close to the background.
    :type offset: float or None
    :param float scale_power: Scaling applied after the transform, see ChemometricsScaler. The default is to not scale, as the variance was already stabilised.
    :param bool with_mean: Perform mean centering after the transform.

    After fitting, ``lambda_`` and ``offset_`` contain the parameters used, ``scaler_`` the ChemometricsScaler applied
    to the transformed data, and ``stdev_`` the standard deviation between replicates of the transformed data (None if
    no parameter was estimated). ``stdev_`` approximates the relative standard deviation of intense signals,
    and ``stdev_ * sqrt(lambda_)`` the standard deviation of the additive noise.
    """

    def __init__(self, lam=None, offset=0, scale_power=0, with_mean=True):
        self.lam = lam
        self.offset = offset
        self.scale_power = scale_power
        self.with_mean = with_mean

    def fit(self, X, y=None, groups=None):
        """
        Estimate the parameters of the transform, and then the mean and scale of the transformed data.

        Values of exactly 0 are normally missing or censored signals instead of measurements. They are transformed as
        any other value, but are not used to estimate lambda and the offset.

        :param X: Data matrix to transform.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for Scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :param groups: Label of each sample, equal for replicates of the same sample. If None, all are replicates.
        :type groups: array-like, shape [n_samples], or None
        :return: Fitted object.
        :rtype: pyChemometrics.ChemometricsGLog
        :raise ValueError: If the parameters are not valid or there are no replicates to estimate them.
        """
        X = check_array(X, dtype=FLOAT_DTYPES)
        if self.lam is not None and not (numpy.isfinite(self.lam) and self.lam > 0):
            raise ValueError("lam must be a positive number, or None to estimate it from the data")
        if self.offset is not None and not numpy.isfinite(self.offset):
            raise ValueError("offset must be a finite number, or None to estimate it from the data")

        if self.lam is None or self.offset is None:
            if groups is None:
                groups = numpy.zeros(X.shape[0], dtype=int)
            check_consistent_length(X, groups)
            values, cells = _replicates(X, numpy.unique(numpy.asarray(groups), return_inverse=True)[1])
            lam, offset, stdev = _estimate_parameters(values, cells, self.lam, self.offset)
        else:
            lam, offset, stdev = self.lam, self.offset, None

        self.n_features_in_ = X.shape[1]
        self.lambda_ = float(lam)
        self.offset_ = float(offset)
        self.stdev_ = stdev
        self.scaler_ = ChemometricsScaler(self.scale_power, with_mean=self.with_mean).fit(self._glog(X))
        return self

    def transform(self, X, y=None):
        """
        Apply the glog transform, and then center and scale, using the parameters obtained in fit.

        :param X: Data matrix to transform.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :return: Transformed version of the X data matrix.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        check_is_fitted(self)
        X = check_array(X, dtype=FLOAT_DTYPES)
        # Calculate everything in double precision, and only round the result to the type of X
        return self.scaler_.transform(self._glog(X), copy=False).astype(X.dtype, copy=False)

    def inverse_transform(self, X):
        """
        Convert transformed data back to the original units.

        :param X: Transformed data matrix.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :return: X data matrix with the scaling, centering and glog transform reverted.
        :rtype: numpy.ndarray, shape [n_samples, n_features]
        """
        check_is_fitted(self)
        X = check_array(X, dtype=FLOAT_DTYPES, ensure_2d=False, ensure_all_finite=False)
        z = self.scaler_.inverse_transform(X.astype(numpy.float64), copy=False)
        root = numpy.sqrt(self.lambda_)
        return (root * numpy.sinh(z - numpy.log(root)) + self.offset_).astype(X.dtype, copy=False)

    def _glog(self, X):
        """
        The glog transform in double precision. This expression is equal to ln(x + sqrt(x^2 + lambda)), without its
        loss of precision for negative numbers.
        """
        root = numpy.sqrt(self.lambda_)
        return numpy.arcsinh((X.astype(numpy.float64) - self.offset_) / root) + numpy.log(root)


def _replicates(X, groups):
    """
    Select the values which have information about the noise.

    :return: The values, and for each one the index of its cell (combination of variable and group of replicates).
    """
    values, cells, n_cells = [], [], 0
    for group in range(groups.max() + 1):
        x = X[groups == group].astype(numpy.float64)
        # Exact zeros are a point mass, and would make the likelihood increase without limit when lambda approaches 0.
        # The same for cells without variation (including those with a single value)
        used = x != 0
        varies = (numpy.max(x, axis=0, where=used, initial=-numpy.inf) >
                  numpy.min(x, axis=0, where=used, initial=numpy.inf))
        used &= varies
        values.append(x[used])
        cells.append(n_cells + (numpy.cumsum(varies) - 1)[numpy.nonzero(used)[1]])
        n_cells += numpy.count_nonzero(varies)
    if n_cells == 0:
        raise ValueError("The glog parameters can't be estimated, because there are no replicates with different "
                         "non-zero values. Provide more samples, or both the lam and offset parameters")
    return numpy.concatenate(values), numpy.concatenate(cells)


def _estimate_parameters(values, cells, lam=None, offset=None):
    """
    Maximum likelihood estimates of the lambda and offset parameters which are None.

    :return: Lambda, offset and standard deviation of the transformed replicates.
    """
    # Work with values close to 1, so that the units of the data don't matter
    unit = numpy.median(numpy.abs(values))
    values = values / unit
    counts = numpy.bincount(cells)

    def sum_of_squares(shift, log_lambda):
        z = numpy.arcsinh((values - shift) * numpy.exp(-log_lambda / 2))
        return numpy.sum((z - (numpy.bincount(cells, z) / counts)[cells]) ** 2)

    def loss(shift, log_lambda):
        # Minus the log-likelihood per value, with the means and variance replaced by their own estimates.
        # The second term is the Jacobian, which makes the likelihoods for different parameters comparable
        return (0.5 * numpy.log(sum_of_squares(shift, log_lambda)) +
                0.5 * numpy.mean(numpy.logaddexp(2 * numpy.log(numpy.maximum(numpy.abs(values - shift), 1e-150)),
                                                 log_lambda)))

    # From a logarithm to a linear function, for practical purposes, for all of the values
    largest = numpy.max(numpy.abs(values))
    bounds = (2 * numpy.log(1e-6), 2 * numpy.log(1e3 * largest))

    def best_log_lambda(shift):
        # Find the region of the minimum first, because there can be more than one
        grid = numpy.linspace(*bounds, 25)
        best = numpy.argmin([loss(shift, log_lambda) for log_lambda in grid])
        limits = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
        return minimize_scalar(lambda log_lambda: loss(shift, log_lambda), bounds=limits, method='bounded',
                               options={'xatol': 1e-6}).x

    if offset is not None:
        shift = offset / unit
        log_lambda = best_log_lambda(shift)
    else:
        # The offset is the intensity of the background, so it should not be far from the range of the data
        low, high = numpy.min(values), numpy.max(values)
        shift_bounds = (low - (high - low), high)
        results = []
        for start in numpy.unique(numpy.append(numpy.quantile(values, (0, 0.05, 0.25, 0.5)), 0.)):
            start = numpy.clip(start, *shift_bounds)
            if lam is None:
                start_lambda = best_log_lambda(start)
                step = min(numpy.exp(start_lambda / 2), (high - low) / 4)
                simplex = [[start, start_lambda], [start - step, start_lambda], [start, start_lambda - 1]]
                results.append(minimize(lambda p: loss(*p), simplex[0], method='Nelder-Mead',
                                        bounds=(shift_bounds, bounds),
                                        options={'initial_simplex': simplex, 'xatol': 1e-6, 'fatol': 1e-10}))
            else:
                fixed = numpy.log(lam) - 2 * numpy.log(unit)
                step = min(numpy.exp(fixed / 2), (high - low) / 4)
                results.append(minimize(lambda p: loss(p[0], fixed), [start], method='Nelder-Mead',
                                        bounds=(shift_bounds,),
                                        options={'initial_simplex': [[start], [start - step]],
                                                 'xatol': 1e-6, 'fatol': 1e-10}))
        best = min(results, key=lambda result: result.fun).x
        shift = best[0]
        log_lambda = best[1] if lam is None else fixed
        if min(shift - shift_bounds[0], shift_bounds[1] - shift) < 1e-3 * (high - low):
            warnings.warn("The glog offset can't be determined from this data. Provide its value instead")

    if lam is None:
        if log_lambda - bounds[0] < 0.1:
            warnings.warn("No additive noise was detected, so the glog transform is equivalent to a logarithm")
        elif bounds[1] - log_lambda < 0.1:
            warnings.warn("No multiplicative noise was detected, so the glog transform is equivalent to not "
                          "transforming the data")
        lam = numpy.exp(log_lambda) * unit ** 2

    stdev = numpy.sqrt(sum_of_squares(shift, log_lambda) / (len(values) - len(counts)))
    return lam, (shift * unit if offset is None else offset), float(stdev)
