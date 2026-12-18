import numpy
from scipy.stats import norm
from sklearn.utils import check_array

from pyChemometrics.objects.ChemometricsScaler import ChemometricsScaler, FLOAT_DTYPES


class ChemometricsRobustScaler(ChemometricsScaler):
    """
    Mean centering, followed by scaling with the interquartile range (IQR) instead of the standard deviation.

    A few extreme samples can inflate the standard deviation of a variable, and make it less important for all the
    other samples, but have almost no effect on its IQR. The outliers themselves are not removed or reduced.
    In fact, they are further from the other samples than with unit variance scaling.

    The scikit-learn RobustScaler centers on the median. Here the mean is used, because PCA and PLS
    are least squares models of the variation around the mean, and always subtract it.

    The IQR is divided by 1.349, its value for a normal distribution with a standard deviation of 1. Without outliers,
    the scaled data are therefore similar to those obtained with ChemometricsScaler and the same scale_power.

    The IQR is 0 if more than about 75% of the values are equal, such as the zeros of a signal rarely detected.
    The standard deviation is used for these variables. Be careful with those slightly below that limit, as a very
    small IQR gives them a very large variance. Constant variables are centered but not scaled.

    :param float scale_power: To which power should the IQR be raised for scaling. 0: Mean centering; 0.5: Robust version of Pareto; 1: Robust version of Unit Variance.
    :param quantile_range: Percentiles used to calculate the range.
    :type quantile_range: tuple of 2 floats, between 0 and 100 (exclusive)
    :param bool copy: Copy the array containing the data.
    """

    # Used by the methods of the parent class
    with_mean = True
    with_std = True

    def __init__(self, scale_power=1, quantile_range=(25, 75), copy=True):
        self.scale_power = scale_power
        self.quantile_range = quantile_range
        self.copy = copy

    def fit(self, X, y=None):
        """
        Compute the mean and interquartile range from a dataset to use in future scaling operations.

        :param X: Data matrix to scale.
        :type X: numpy.ndarray, shape [n_samples, n_features]
        :param y: Passthrough for Scikit-learn ``Pipeline`` compatibility.
        :type y: None
        :return: Fitted object.
        :rtype: pyChemometrics.ChemometricsRobustScaler
        :raise ValueError: If the percentiles are not valid.
        """
        low, high = self.quantile_range
        if not 0 < low < high < 100:
            raise ValueError("quantile_range must have 2 increasing percentiles, between 0 and 100 (exclusive)")

        self._reset()
        X = check_array(X, dtype=FLOAT_DTYPES)
        standard = ChemometricsScaler(scale_power=1).fit(X)
        quantiles = numpy.percentile(X.astype(numpy.float64), (low, high), axis=0)
        spread = quantiles[1] - quantiles[0]
        # Differences which are only rounding errors count as 0
        no_spread = spread <= 10 * numpy.finfo(X.dtype).eps * numpy.max(numpy.abs(quantiles), axis=0)
        spread = spread / (norm.ppf(high / 100) - norm.ppf(low / 100))

        self.n_features_in_ = standard.n_features_in_
        self.n_samples_seen_ = standard.n_samples_seen_
        self.mean_ = standard.mean_
        self.var_ = standard.var_
        # The scale of the standard scaler is already 1 for constants
        self.scale_ = numpy.where(no_spread, standard.scale_, spread) ** self.scale_power
        return self

    @property
    def partial_fit(self):
        raise AttributeError("The percentiles can't be updated with new data, so partial_fit is not available")
