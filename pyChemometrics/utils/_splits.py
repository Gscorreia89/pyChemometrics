import warnings

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold


def default_cv(n_splits, groups=None, classes=None):
    """
    Random K-Fold, which keeps the samples of each group together if there are any. If the classes are also provided, these
    are distributed among the folds, as every training set has to contain all of them.
    """
    if groups is None:
        return KFold(n_splits, shuffle=True)
    if classes is not None:
        # One group of each class per test set at most, or a training set could be left without that class
        smallest = min(len(np.unique(groups[classes == label])) for label in np.unique(classes))
        return StratifiedGroupKFold(max(2, min(n_splits, smallest)), shuffle=True)
    # Can't have more folds than groups
    return GroupKFold(max(2, min(n_splits, len(np.unique(groups)))), shuffle=True)


def check_groups(groups, n_samples):
    """
    Convert the group of each sample to integer codes.

    :param groups: Group of each sample (numbers or text), such as the subject in a study with replicates, or None.
    :param int n_samples: Number of samples in the data.
    :return: Integer codes, or None if there aren't any groups.
    :rtype: numpy.ndarray, shape [n_samples]
    :raise ValueError: If there isn't a valid group for each sample, or there is only one group.
    """
    if groups is None:
        return None
    # As objects, because a list with text and missing values would otherwise be all converted to text
    labels = groups.to_numpy(dtype=object) if hasattr(groups, 'to_numpy') else np.asarray(groups, dtype=object)
    if labels.shape != (n_samples,):
        raise ValueError("groups must have one value per sample: expected {0}, got shape {1}".format(
            n_samples, labels.shape))
    # Only NaN is different from itself. The comparison has no truth value for pandas.NA
    if any(label is None or type(label).__name__ in ('NAType', 'NaTType') or label != label for label in labels):
        raise ValueError("groups has missing values")
    unique = list(dict.fromkeys(labels))
    if len(unique) < 2:
        raise ValueError("At least 2 groups are required for cross-validation")
    try:
        # Same order as in scikit-learn, because the splits can depend on it
        unique.sort()
    except TypeError:
        # Mixture of numbers and text
        pass
    codes = {label: code for code, label in enumerate(unique)}
    return np.array([codes[label] for label in labels])


def check_same_y(y, groups):
    """
    Check that all the samples of each group have the same Y, as required by permute_y.

    :raise ValueError: If there are groups with different values.
    """
    if groups is not None and np.any(y != y[np.unique(groups, return_index=True)[1]][groups]):
        raise ValueError("With groups, all the samples of a group must have the same Y. Otherwise it is not "
                         "possible to exchange the Y values between groups")


def permute_y(y, groups=None):
    """
    Random permutation of Y for a permutation test. With groups, whole groups exchange their values instead of the
    samples, because the samples of a group are not independent.

    :param y: Y values or class labels, one row per sample.
    :param groups: Output from check_groups, or None.
    """
    if groups is None:
        return np.random.permutation(y)
    first = np.unique(groups, return_index=True)[1]
    return np.random.permutation(y[first])[groups]


class FixedSplits:
    """
    Cross-validation method which repeats the same splits every time it is used, even if the original one is random.

    :param cv_method: scikit-learn CrossValidator object, or None for a random 7-fold.
    :param x: Data matrix.
    :param y: Response or class of each sample, for the methods which need it (StratifiedKFold), or None.
    :param groups: Group of each sample, or None. A group is never divided between the training and test sets.
    :raise ValueError: If the groups are not valid, or cv_method doesn't keep them together.
    """

    def __init__(self, cv_method, x, groups=None, y=None):
        groups = check_groups(groups, len(x))
        if cv_method is None:
            cv_method = default_cv(7, groups)
        data = (x,) if y is None else (x, y)
        if groups is None:
            self.splits = list(cv_method.split(*data))
            return
        with warnings.catch_warnings():
            # Methods such as KFold only warn that the groups are ignored. This is checked below for all of them
            warnings.filterwarnings('ignore', message='The groups parameter is ignored')
            self.splits = list(cv_method.split(*data, groups=groups))
        for training, test in self.splits:
            if np.intersect1d(groups[training], groups[test]).size > 0:
                raise ValueError("{0} has samples of the same group in the training and test sets. Use a method which "
                                 "keeps them together, such as GroupKFold, LeaveOneGroupOut or GroupShuffleSplit".format(
                                     type(cv_method).__name__))

    def split(self, X=None, y=None, groups=None):
        return iter(self.splits)

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.splits)


def jackknife_se(cv_values, full_value, n_samples, n_training):
    """
    Jackknife standard error of a model parameter, from its values in each cross-validation round.

    The models from different rounds share most of their samples, so the standard deviation between them is much smaller
    than the uncertainty of the parameter. The estimate from Martens and Martens is used, with the deviations from the
    model fitted with all the samples:

        SE^2 = (M - 1)/M * sum((cv_value - full_value)^2), with M cross-validation rounds

    Martens, H. and Martens, M. "Modified Jack-knife estimation of parameter uncertainty in bilinear modelling by
    partial least squares regression (PLSR)." Food Quality and Preference 11 (2000): 5-16

    That is for methods which leave each sample out once, like KFold and LeaveOneOut. When samples are left out R times
    on average (ShuffleSplit, RepeatedKFold) the factor is (M/R - 1)/M, as in the delete-d jackknife, which is the same
    for R = 1.

    :param cv_values: Values for each round, with the same signs as in the full model.
    :type cv_values: numpy.ndarray, shape [n_rounds, ...]
    :param full_value: Value in the model fitted with all the samples.
    :param int n_samples: Number of samples in the full model.
    :param n_training: Number of samples in the training set of each round.
    :return: The standard error, with the shape of full_value.
    :rtype: numpy.ndarray
    """
    cv_values = np.asarray(cv_values)
    rounds = len(cv_values)
    times_left_out = np.sum(n_samples - np.asarray(n_training)) / n_samples
    factor = (rounds / times_left_out - 1) / rounds
    return np.sqrt(factor * np.sum((cv_values - full_value) ** 2, axis=0))
