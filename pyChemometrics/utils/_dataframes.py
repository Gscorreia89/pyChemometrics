import functools
import inspect
import warnings

import numpy as np
from sklearn.base import is_classifier, is_regressor

"""

Support for pandas objects as the input of the models, without requiring pandas to be installed.

"""

_DATA_ARGUMENTS = ('x', 'y', 't', 'u', 'scores', 'sample_weight')


def accept_dataframes(method):
    """
    Decorator for the model methods which take data. The method always gets numpy arrays, also from pandas or lists.

    The names of the variables in x are stored in the ``feature_names_in_`` attribute when the model is fitted, and
    data with different variables, or in a different order, are not accepted afterwards.
    """
    signature = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        if not (is_classifier(self) or is_regressor(self)):
            # Never used by PCA, only accepted because a Pipeline always provides it
            bound.arguments.pop('y', None)
        x, y = bound.arguments.get('x'), bound.arguments.get('y')
        bound.apply_defaults()
        names = _variable_names(x)
        # Any of the methods can fit the model if it was not already
        fits = method.__name__ in ('fit', 'fit_transform') or not self._isfitted
        if not fits:
            _check_variable_names(names, getattr(self, 'feature_names_in_', None))
        _check_sample_order(x, y, 'y')
        _check_sample_order(x, bound.arguments.get('groups'), 'groups')

        for name in _DATA_ARGUMENTS:
            if isinstance(bound.arguments.get(name), (list, tuple)):
                bound.arguments[name] = np.asarray(bound.arguments[name])
            if _is_pandas(bound.arguments.get(name)):
                data = bound.arguments[name]
                bound.arguments[name] = _labels(data) if name == 'y' and is_classifier(self) else _numeric(data, name)
        result = method(*bound.args, **bound.kwargs)

        if fits and self._isfitted:
            if names is not None:
                self.feature_names_in_ = names
            else:
                self.__dict__.pop('feature_names_in_', None)
        return result

    return wrapper


def _is_pandas(data):
    return hasattr(data, 'to_numpy') and hasattr(data, 'index')


def _numeric(data, argument):
    """
    Convert to a numeric numpy array. Missing values are kept as NaN.
    """
    values = data.to_numpy()
    if values.dtype.kind in 'biufc':
        return values
    # Mixed types, such as integers with booleans, or types which only exist in pandas
    matrix = values.reshape(len(values), -1)
    missing = np.asarray(data.isna()).reshape(matrix.shape)
    converted, invalid = np.full(matrix.shape, np.nan), []
    for column in range(matrix.shape[1]):
        present = matrix[~missing[:, column], column]
        try:
            # Numbers stored as text are more likely to be identifiers than measurements
            if values.dtype.kind != 'O' or any(isinstance(value, (str, bytes)) for value in present):
                raise TypeError
            converted[~missing[:, column], column] = present.astype(float)
        except (TypeError, ValueError):
            invalid.append(column)
    if invalid:
        names = [data.columns[column] for column in invalid] if hasattr(data, 'columns') else [data.name]
        raise ValueError("{0} has {1} non-numeric column(s), which have to be removed or converted: {2}{3}".format(
            argument, len(names), ', '.join(str(name) for name in names[:5]), ', ...' if len(names) > 5 else ''))
    return converted.reshape(values.shape)


def _labels(data):
    """
    Convert class labels, or a dummy matrix, to a numpy array.
    """
    if np.any(data.isna()):
        raise ValueError("y has missing class labels")
    return data.to_numpy()


def _variable_names(x):
    """
    Names of the variables, or None if there aren't any (not a DataFrame, or only the default 0, 1, 2...).
    """
    if not (_is_pandas(x) and hasattr(x, 'columns')):
        return None
    names = np.empty(len(x.columns), dtype=object)
    names[:] = list(x.columns)
    return None if list(names) == list(range(len(names))) else names


def _check_variable_names(names, expected):
    if names is None or expected is None or list(names) == list(expected):
        return
    missing, unknown = set(expected) - set(names), set(names) - set(expected)
    if missing or unknown:
        examples = ["{0} variable(s) {1}, such as {2}".format(len(found), text, next(
            str(name) for name in order if name in found))
                    for found, text, order in ((missing, 'missing', expected), (unknown, 'unknown', names)) if found]
        raise ValueError("The variables are not the ones used to fit the model: " + ' and '.join(examples))
    raise ValueError("The variables are not in the same order used to fit the model. "
                     "Use x[model.feature_names_in_] to sort them")


def _check_sample_order(x, y, argument):
    if not (_is_pandas(x) and _is_pandas(y)) or len(x) != len(y) or x.index.equals(y.index):
        return
    if x.index.is_unique and y.index.is_unique and x.index.isin(y.index).all():
        warnings.warn("x and {0} have the same samples in their index, but in a different order. The index is ignored, "
                      "and the rows are matched by their position. Use {0}.loc[x.index] to sort {0}".format(argument),
                      stacklevel=3)
