import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline

from pyChemometrics import (ChemometricsGLog, ChemometricsPCA, ChemometricsPLS, ChemometricsPLSDA,
                            ChemometricsPLS_LDA, ChemometricsPLS_Logistic, ChemometricsScaler)


class TestGLog(unittest.TestCase):
    """

    Use simulated data with additive and multiplicative noise of known size.

    """

    additive, multiplicative = 2., 0.1
    true_lambda = (additive / multiplicative) ** 2

    def simulate(self, n_replicates=10, n_groups=1, n_vars=400, biological=0., offset=0., seed=0):
        rng = np.random.default_rng(seed)
        mean = np.exp(rng.uniform(np.log(0.5), np.log(5000), n_vars))
        mean = mean * np.exp(biological * rng.standard_normal((n_groups, n_vars)))
        groups = np.repeat(np.arange(n_groups), n_replicates)
        noise = rng.standard_normal((2, len(groups), n_vars))
        return offset + mean[groups] * np.exp(self.multiplicative * noise[0]) + self.additive * noise[1], groups

    def test_formula(self):
        x = np.array([[-3., 0., 1.], [2., 5., 1e6]])
        glog = ChemometricsGLog(lam=4, offset=1, with_mean=False).fit(x)
        assert_allclose(glog.transform(x), np.log(x - 1 + np.sqrt((x - 1) ** 2 + 4)))
        self.assertEqual((glog.lambda_, glog.offset_, glog.stdev_), (4, 1, None))

    def test_estimate_lambda(self):
        for settings in ({}, {'n_replicates': 3}, {'n_replicates': 2, 'n_groups': 20, 'biological': 0.5}):
            with self.subTest(**settings):
                x, groups = self.simulate(**settings)
                glog = ChemometricsGLog().fit(x, groups=groups)
                assert_allclose(glog.lambda_, self.true_lambda, rtol=0.3)
                assert_allclose(glog.stdev_, self.multiplicative, rtol=0.1)

    def test_estimate_offset(self):
        x, _ = self.simulate(offset=50)
        glog = ChemometricsGLog(offset=None).fit(x)
        assert_allclose(glog.offset_, 50, atol=4)
        assert_allclose(glog.lambda_, self.true_lambda, rtol=0.3)
        glog = ChemometricsGLog(lam=self.true_lambda, offset=None).fit(x)
        assert_allclose(glog.offset_, 50, atol=4)
        self.assertEqual(glog.lambda_, self.true_lambda)

    def test_variance_is_stable(self):
        train, _ = self.simulate(n_replicates=50)
        order = np.argsort(train.mean(axis=0))
        # Standard deviation of the least and most intense variables
        sds = np.std(ChemometricsGLog().fit_transform(train), axis=0)[order]
        self.assertTrue(0.8 < np.mean(sds[:50]) / np.mean(sds[-50:]) < 1.25)
        for other in (train, np.log(np.abs(train))):
            sds = np.std(other, axis=0)[order]
            self.assertFalse(0.2 < np.mean(sds[:50]) / np.mean(sds[-50:]) < 5)

    def test_groups(self):
        x, groups = self.simulate(n_replicates=2, n_groups=10, biological=0.5)
        expected = ChemometricsGLog().fit(x, groups=groups)
        order = np.random.default_rng(0).permutation(len(x))
        names = np.array(list('abcdefghij'))[groups]
        # Neither the order, the type of the labels nor samples without replicates make any difference
        new = ChemometricsGLog().fit(np.vstack([x[order], x[:1] * 2]), groups=np.append(names[order], 'single'))
        assert_allclose(new.lambda_, expected.lambda_, rtol=1e-4)
        # The second argument is the response in scikit-learn, and never the groups
        self.assertEqual(ChemometricsGLog().fit(x, groups).lambda_, ChemometricsGLog().fit(x).lambda_)

    def test_units(self):
        x, _ = self.simulate()
        expected = ChemometricsGLog().fit(x)
        for unit in (1e-9, 1e9):
            glog = ChemometricsGLog().fit(x * unit)
            assert_allclose(glog.lambda_, expected.lambda_ * unit ** 2, rtol=1e-4)
            assert_allclose(glog.transform(x * unit), expected.transform(x), atol=1e-5)

    def test_zeros_and_constants(self):
        x, _ = self.simulate()
        x[np.random.default_rng(1).random(x.shape) < 0.2] = 0
        x[:, 0], x[:, 1] = 0, 7
        glog = ChemometricsGLog().fit(x)
        assert_allclose(glog.lambda_, self.true_lambda, rtol=0.3)
        self.assertTrue(np.all(np.isfinite(glog.transform(x))))

    def test_single_noise_type(self):
        rng = np.random.default_rng(0)
        mean = np.geomspace(1, 5000, 200)
        with self.assertWarnsRegex(UserWarning, 'equivalent to a logarithm'):
            ChemometricsGLog().fit(mean * np.exp(0.1 * rng.standard_normal((10, 200))))
        with self.assertWarnsRegex(UserWarning, 'equivalent to not'):
            ChemometricsGLog().fit(mean + rng.standard_normal((10, 200)))

    def test_centering_and_scaling(self):
        x, _ = self.simulate()
        raw = ChemometricsGLog(with_mean=False).fit_transform(x)
        for power in (0, 0.5, 1):
            glog = ChemometricsGLog(scale_power=power)
            assert_allclose(glog.fit_transform(x), ChemometricsScaler(power).fit_transform(raw))

    def test_inverse(self):
        x, _ = self.simulate(offset=-20)
        x = np.vstack([x, -x])
        glog = ChemometricsGLog(lam=100, offset=3, scale_power=1).fit(x)
        assert_allclose(glog.inverse_transform(glog.transform(x)), x, rtol=1e-9, atol=1e-9)

    def test_dtype_and_input(self):
        x, _ = self.simulate()
        original = x.copy()
        glog = ChemometricsGLog().fit(x)
        expected = glog.transform(x)
        assert_array_equal(x, original)
        self.assertEqual(glog.transform(x.astype(np.float32)).dtype, np.float32)
        assert_allclose(glog.transform(x.astype(np.float32)), expected, atol=1e-4)
        assert_allclose(glog.transform(x[:1]), expected[:1])
        # Integers
        counts = np.round(x * 10).astype(int)
        assert_allclose(ChemometricsGLog().fit_transform(counts), ChemometricsGLog().fit_transform(counts * 1.))

    def test_errors(self):
        x, _ = self.simulate()
        for settings in ({'lam': 0}, {'lam': -1}, {'lam': np.nan}, {'offset': np.inf}):
            with self.assertRaises(ValueError):
                ChemometricsGLog(**settings).fit(x)
        with self.assertRaisesRegex(ValueError, 'no replicates'):
            ChemometricsGLog().fit(x, groups=np.arange(len(x)))
        with self.assertRaises(ValueError):
            ChemometricsGLog().fit(x, groups=[1, 2])
        with self.assertRaises(ValueError):
            ChemometricsGLog().fit(x).transform(x[:, :1])
        with self.assertRaises(Exception):
            ChemometricsGLog().transform(x)

    def test_models(self):
        x, groups = self.simulate(n_replicates=20, n_groups=2, n_vars=60, biological=0.3)
        cv = KFold(4, shuffle=True, random_state=0)
        qc = ChemometricsGLog().fit(x, groups=groups)
        for glog in (ChemometricsGLog(), ChemometricsGLog(lam=qc.lambda_, offset=qc.offset_)):
            transformed = clone(glog).fit_transform(x)
            pca = ChemometricsPCA(ncomps=2, scaler=glog)
            pca.fit(x)
            # Same as a model of the transformed data
            reference = ChemometricsPCA(ncomps=2, scaler=ChemometricsScaler(0))
            reference.fit(transformed)
            assert_allclose(np.abs(pca.scores), np.abs(reference.scores), atol=1e-8)
            pca.cross_validation(x, cv_method=cv)
            self.assertTrue(0 < pca.cvParameters['Q2X'] < 1)
            for model in (ChemometricsPLS, ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA):
                with self.subTest(model=model.__name__, lam=glog.lam):
                    pls = model(ncomps=2, xscaler=glog)
                    pls.fit(x, groups)
                    self.assertEqual(pls.x_scaler.lambda_, clone(glog).fit(x).lambda_)
                    pls.cross_validation(x, groups, cv_method=cv)
                    parameters = pls.cvParameters.get('PLS', pls.cvParameters)
                    self.assertTrue(0.5 < parameters['Q2Y'] < 1)

    def test_sklearn_tools(self):
        x, groups = self.simulate(n_replicates=20, n_groups=2, n_vars=60, biological=0.3)
        glog = clone(ChemometricsGLog(lam=3, offset=None, scale_power=0.5, with_mean=False))
        self.assertEqual(glog.get_params(), {'lam': 3, 'offset': None, 'scale_power': 0.5, 'with_mean': False})
        make_pipeline(ChemometricsGLog(), ChemometricsPLSDA()).fit(x, groups).predict(x)
        search = GridSearchCV(ChemometricsPLSDA(xscaler=ChemometricsGLog()),
                              {'xscaler__lam': [None, 400], 'xscaler__scale_power': [0, 1]}, cv=4,
                              error_score='raise')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            search.fit(x, groups)


if __name__ == '__main__':
    unittest.main()
