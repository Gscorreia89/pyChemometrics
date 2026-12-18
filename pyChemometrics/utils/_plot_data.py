import numpy as np
import scipy.stats as st

"""

What the static (matplotlib) and interactive (plotly) plots have in common: the colors, and the calculations which don't
depend on how the figure is drawn.

"""

INK, SECONDARY_INK, GRID, NEUTRAL = '#191919', '#666666', '#e7e7e7', '#9a9a9a'
# The first 3 can be told apart by people with color blindness in a scatter plot. Each class also has its own marker,
# because no larger set of colors is safe
CLASS_COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
# One hue, from light to dark, for magnitudes. Two hues with gray in the middle for values with a sign
SEQUENTIAL = ('#b6d5f8', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e')
DIVERGING = ('#1757ac', '#6aabf1', '#d9d9d9', '#f08a8a', '#c22f30')


def color_variable(color, n_points):
    """
    Find if the variable used to color the points has classes or continuous values. Text, booleans and up to 10 different
    integers are classes.

    :return: The classes and the position of the class of each point, or None and the continuous values.
    :rtype: tuple
    """
    color = np.asarray(color).ravel()
    if color.size != n_points:
        raise ValueError("color has {0} values, but there are {1} points".format(color.size, n_points))
    if color.dtype.kind in 'iuf':
        finite = color[np.isfinite(color)]
        if np.any(finite != np.round(finite)) or np.unique(finite).size > 10:
            return None, color.astype(float)
    elif color.dtype.kind != 'b':
        color = color.astype(str)
    return np.unique(color, return_inverse=True)


def hotelling_limit(scores, alpha=0.05):
    """
    Hotelling T2 limit of one or two sets of scores, for a new observation. Unlike the T scores, the U scores of different
    components can be correlated, so the ellipse might be tilted.

    :param numpy.ndarray scores: Scores of the samples used to fit the model, shape [n_samples, 1 or 2]
    :param float alpha: Significance level
    :return: Function which finds the points outside of the limit, and the outline of the ellipse, shape [n_points, 2], or
        the lower and upper limits for a single component.
    :rtype: tuple
    """
    n, k = scores.shape
    center, covariance = np.mean(scores, axis=0), np.atleast_2d(np.cov(scores, rowvar=False))
    if np.linalg.matrix_rank(covariance) < k:
        raise ValueError("There is no Hotelling T2 limit for these components, because their scores are constant or "
                         "proportional to each other")
    limit = k * (n ** 2 - 1) / (n * (n - k)) * st.f.ppf(1 - alpha, k, n - k)

    def is_outside(points):
        difference = points - center
        return np.sum(difference @ np.linalg.inv(covariance) * difference, axis=1) > limit

    if k == 1:
        outline = center + np.sqrt(limit * covariance[0]) * np.array([-1, 1])
    else:
        angle = np.linspace(0, 2 * np.pi, 200)
        circle = np.column_stack([np.cos(angle), np.sin(angle)])
        outline = center + np.sqrt(limit) * circle @ np.linalg.cholesky(covariance).T
    return is_outside, outline


def split_at_gaps(xaxis, *values):
    """
    Sort a spectrum and add a NaN where a region was removed (such as the water peak), so that no line is drawn across it.

    :param xaxis: Position of each variable, such as the ppm.
    :param values: One or more vectors to sort and split in the same way.
    :rtype: list of numpy.ndarray
    """
    order = np.argsort(xaxis, kind='stable')
    xaxis = np.asarray(xaxis, dtype=float)[order]
    steps = np.diff(xaxis)
    gaps = np.where(steps > 10 * np.median(steps))[0] + 1 if steps.size > 0 else []
    # The position is kept, as it is only the values which are missing
    return [np.insert(xaxis, gaps, xaxis[gaps])] + [np.insert(np.asarray(v, dtype=float)[order], gaps, np.nan) for v in values]


def histogram(values):
    """
    :return: Number of values in each bin, and the limits of the bins. Not more than 50, for many ties or extreme values.
    """
    limits = np.histogram_bin_edges(values, bins='auto')
    return np.histogram(values, bins=limits if limits.size <= 51 else 50)


def spread_points(n_points, width):
    """
    Horizontal positions to show overlapping points side by side. Always the same for the same number of points.
    """
    return np.random.default_rng(0).uniform(-width / 2, width / 2, n_points)
