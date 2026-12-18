import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline

from pyChemometrics import (ChemometricsGLog, ChemometricsPCA, ChemometricsPLS, ChemometricsPLSDA,
                            ChemometricsPLS_LDA, ChemometricsPLS_Logistic, ChemometricsRobustScaler,
                            ChemometricsScaler)

CLASSIFIERS = (ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA)


def assert_same(actual, expected):
    """ Compare nested results """
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for pair in zip(actual, expected):
            assert_same(*pair)
    else:
        assert not hasattr(actual, 'iloc')
        assert_array_equal(actual, expected)


class TestDataFrames(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        t = rng.standard_normal((40, 3))
        x = t @ rng.standard_normal((3, 8)) + 0.3 * rng.standard_normal((40, 8)) + 5
        # An index which is neither sorted nor valid as a position
        samples = ['s%d' % i for i in rng.permutation(40)]
        self.x = pds.DataFrame(x, index=samples, columns=['v%d' % i for i in range(8)])
        self.y = pds.Series(t[:, 0], index=samples, name='y')
        self.two = pds.Series(np.where(t[:, 0] > 0, 'case', 'control'), index=samples)
        self.three = pds.Series(np.array(['a', 'b', 'c'])[np.argmax(t, axis=1)], index=samples)
        self.cv = KFold(4)

    def models(self):
        """ All models, with different types of y """
        yield ChemometricsPCA, ()
        for y in (self.y, self.y.to_frame(), pds.concat([self.y, self.x['v0'] * 2], axis=1)):
            yield ChemometricsPLS, (y,)
        for model in CLASSIFIERS:
            for y in (self.two, self.two.to_frame(), self.two.astype('category'), self.three,
                      pds.get_dummies(self.three)):
                yield model, (y,)

    def compare(self, function, *data):
        """ Same results with pandas and numpy, without changing the data """
        copies = [pds.DataFrame(d).copy() for d in data]
        results = []
        for arguments in (data, [d.to_numpy(copy=True) for d in data]):
            np.random.seed(0)
            results.append(function(*arguments))
        assert_same(*results)
        for original, copy in zip(data, copies):
            assert_frame_equal(pds.DataFrame(original), copy)

    def test_all_methods(self):
        for model, y in self.models():
            data = (self.x,) + y
            fitted = model(ncomps=2)
            fitted.fit(*data)

            def fit(*args):
                new = model(ncomps=2)
                new.fit(*args)
                return new.modelParameters

            def cross_validate(*args):
                # The model is also fitted here
                new = model(ncomps=2)
                new.cross_validation(*args, cv_method=self.cv, outputdist=True)
                return new.cvParameters

            def permute(*args):
                new = model(ncomps=2)
                new.cross_validation(*args, cv_method=self.cv)
                return new.permutation_test(*args, nperms=2, cv_method=self.cv)

            with self.subTest(model=model.__name__, y=[d.shape for d in y]):
                self.compare(fit, *data)
                self.compare(cross_validate, *data)
                self.compare(fitted.score, *data)
                self.compare(lambda *args: clone(fitted).fit_transform(*args), *data)
                for name in ('transform', 'predict', 'dmodx', 'outlier', 'x_residuals'):
                    if hasattr(fitted, name):
                        self.compare(getattr(fitted, name), self.x)
                self.compare(lambda x: fitted.outlier(x, measure='DmodX'), self.x)
                self.compare(fitted.inverse_transform, pds.DataFrame(fitted.transform(self.x), index=self.x.index))
                if y:
                    self.compare(permute, *data)
                    self.compare(lambda y: fitted.transform(x=None, y=y), *y)
                if model is ChemometricsPLS:
                    self.compare(lambda y: fitted.predict(x=None, y=y), *y)
                    self.compare(lambda *args: fitted.score(*args, block_to_score='x'), *data)

    def test_pca_methods(self):
        model = ChemometricsPCA(ncomps=2)
        model.fit(self.x)
        self.compare(lambda x: model.permutationtest_loadings(x, nperms=2), self.x)
        self.compare(lambda x: model.permutationtest_components(x, nperms=2), self.x)
        self.compare(lambda x: model._press_impute_pinv(x, 1), self.x)
        self.compare(lambda x: model.repeated_cv(x, total_comps=2, repeats=2, cv_method=self.cv), self.x)
        model.scree_plot(self.x, total_comps=3, cv_method=self.cv)
        model.plot_dmodx(self.x)
        plt.close('all')

    def test_numpy_not_modified(self):
        x = self.x.to_numpy(copy=True)
        x.flags.writeable = False
        ChemometricsPCA(ncomps=2).permutationtest_loadings(x, nperms=1)

    def test_scalers(self):
        for scaler in (ChemometricsScaler(), ChemometricsRobustScaler(), ChemometricsGLog()):
            self.compare(lambda x: clone(scaler).fit_transform(x), self.x)
            self.compare(scaler.fit(self.x).inverse_transform, self.x)
        self.compare(lambda x, groups: ChemometricsGLog().fit(x, groups=groups).lambda_, self.x, self.three)

    def test_types(self):
        expected = ChemometricsPCA(ncomps=2)
        x = self.x.round()
        x['v1'] = x['v1'] > 5
        expected.fit(x.to_numpy(dtype=float))
        for other in (x, x.astype({'v0': int}), x.astype({'v0': 'Int64', 'v2': 'Float64'}), x.astype(object)):
            model = ChemometricsPCA(ncomps=2)
            model.fit(other)
            assert_allclose(model.scores, expected.scores)

    def test_invalid_data(self):
        x = self.x.assign(sample_id='1', run_date=pds.Timestamp('2020-01-01'))
        with self.assertRaisesRegex(ValueError, 'x has 2 non-numeric.*sample_id, run_date'):
            ChemometricsPCA().fit(x)
        with self.assertRaisesRegex(ValueError, 'y has 1 non-numeric'):
            ChemometricsPLS().fit(self.x, self.two)
        for dtype in (float, 'Float64', object):
            x = self.x.astype(dtype)
            x.iloc[3, 2] = None
            with self.assertRaisesRegex(ValueError, 'NaN'):
                ChemometricsPCA().fit(x)
        y = self.two.copy()
        y.iloc[0] = None
        with self.assertRaisesRegex(ValueError, 'missing class labels'):
            ChemometricsPLSDA().fit(self.x, y)

    def test_variable_names(self):
        for model, y in self.models():
            with self.subTest(model=model.__name__):
                fitted = model(ncomps=2)
                fitted.fit(self.x, *y)
                assert_array_equal(fitted.feature_names_in_, self.x.columns)
                expected = fitted.transform(self.x)
                with self.assertRaisesRegex(ValueError, 'same order'):
                    fitted.transform(self.x.iloc[:, ::-1])
                assert_array_equal(fitted.transform(self.x.iloc[:, ::-1][fitted.feature_names_in_]), expected)
                with self.assertRaisesRegex(ValueError, '1 variable.*missing, such as v3 and 1 .*unknown, such as new'):
                    fitted.transform(self.x.rename(columns={'v3': 'new'}))
                # There is nothing to compare without names
                assert_array_equal(fitted.transform(self.x.to_numpy()), expected)
                assert_array_equal(fitted.transform(pds.DataFrame(self.x.to_numpy())), expected)
                self.assertFalse(hasattr(clone(fitted), 'feature_names_in_'))
                # Cross-validation doesn't lose the names, and fitting again replaces them
                fitted.cross_validation(self.x, *y, cv_method=self.cv)
                assert_array_equal(fitted.feature_names_in_, self.x.columns)
                fitted.fit(self.x.iloc[:, ::-1], *y)
                assert_array_equal(fitted.feature_names_in_, self.x.columns[::-1])
                fitted.fit(self.x.to_numpy(), *y)
                self.assertFalse(hasattr(fitted, 'feature_names_in_'))

    def test_numeric_names(self):
        # Chemical shifts
        x = self.x.set_axis(np.linspace(10, 0, 8), axis=1)
        model = ChemometricsPCA(ncomps=2)
        model.cross_validation(x, cv_method=self.cv)
        assert_array_equal(model.feature_names_in_.astype(float), x.columns)
        with self.assertRaises(ValueError):
            model.transform(x.iloc[:, ::-1])

    def test_sample_order(self):
        with self.assertWarnsRegex(UserWarning, 'different order'):
            ChemometricsPLS().fit(self.x, self.y.sort_index())
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ChemometricsPLS().fit(self.x, self.y)
            ChemometricsPLS().fit(self.x, self.y.reset_index(drop=True))
            ChemometricsPLS().fit(self.x, self.y.sort_index().loc[self.x.index])

    def test_sklearn_tools(self):
        for model in CLASSIFIERS:
            search = GridSearchCV(model(), {'ncomps': [1, 2]}, cv=self.cv, error_score='raise')
            self.compare(lambda x, y: clone(search).fit(x, y).predict(x), self.x, self.two)
            self.compare(lambda x, y: make_pipeline(ChemometricsGLog(), model()).fit(x, y).predict(x),
                         self.x, self.two)


if __name__ == '__main__':
    unittest.main()
