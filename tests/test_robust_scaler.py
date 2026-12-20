import unittest

import numpy as np
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

from pyChemometrics import (ChemometricsGLog, ChemometricsPCA, ChemometricsPLS, ChemometricsPLSDA,
                            ChemometricsPLS_LDA, ChemometricsPLS_Logistic, ChemometricsRobustScaler,
                            ChemometricsScaler)


def skewed_data():
    rng = np.random.default_rng(0)
    t = rng.standard_normal((60, 3))
    x = 10 * np.exp(0.5 * t @ rng.standard_normal((3, 30)) + 0.2 * rng.standard_normal((60, 30)))
    y = np.exp((t[:, 0] + 0.2 * rng.standard_normal(60)) / 3 + 2)
    return x, y, (t[:, 0] > 0).astype(int)


class TestRobustScaler(unittest.TestCase):

    def setUp(self):
        self.x = skewed_data()[0]

    def test_formula(self):
        iqr = np.subtract(*np.percentile(self.x, (75, 25), axis=0))
        for power in (0, 0.5, 1):
            scaled = ChemometricsRobustScaler(power).fit_transform(self.x)
            assert_allclose(scaled, (self.x - self.x.mean(axis=0)) / (iqr / 1.3489795) ** power, rtol=1e-6, atol=1e-9)
            assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)

    def test_similar_to_sd(self):
        x = np.random.default_rng(0).normal(5, 3, (20000, 3))
        for quantiles in ((25, 75), (10, 90), (5, 60)):
            assert_allclose(ChemometricsRobustScaler(quantile_range=quantiles).fit(x).scale_, 3, rtol=0.05)

    def test_outlier(self):
        x = np.random.default_rng(0).normal(5, 3, (101, 1))
        contaminated = x.copy()
        contaminated[0] = 1000
        change = [scaler.fit(contaminated).scale_[0] / scaler.fit(x).scale_[0]
                  for scaler in (ChemometricsRobustScaler(), ChemometricsScaler())]
        self.assertTrue(0.9 < change[0] < 1.1)
        self.assertGreater(change[1], 10)

    def test_no_spread(self):
        x = np.zeros((20, 3))
        x[:3, 0] = 1, 2, 3
        x[:, 1] = 0.1
        x[:, 2] = np.arange(20)
        scaler = ChemometricsRobustScaler().fit(x)
        assert_allclose(scaler.scale_[:2], [np.std(x[:, 0]), 1])
        self.assertTrue(np.all(np.isfinite(scaler.transform(x))))

    def test_inverse_and_dtype(self):
        scaler = ChemometricsRobustScaler(0.5).fit(self.x)
        assert_allclose(scaler.inverse_transform(scaler.transform(self.x)), self.x)
        self.assertEqual(scaler.transform(self.x.astype(np.float32)).dtype, np.float32)

    def test_interface(self):
        self.assertFalse(hasattr(ChemometricsRobustScaler(), 'partial_fit'))
        new = clone(ChemometricsRobustScaler(0.5, (10, 90)).fit(self.x))
        self.assertEqual(new.get_params(), {'scale_power': 0.5, 'quantile_range': (10, 90), 'copy': True})
        for quantiles in ((0, 75), (75, 25), (25, 100)):
            with self.assertRaises(ValueError):
                ChemometricsRobustScaler(quantile_range=quantiles).fit(self.x)
        with self.assertRaises(ValueError):
            ChemometricsRobustScaler().fit(self.x).transform(self.x[:, :1])
        GridSearchCV(ChemometricsPLSDA(xscaler=ChemometricsRobustScaler()), {'xscaler__scale_power': [0, 0.5, 1]},
                     cv=3, error_score='raise').fit(self.x, skewed_data()[2])


class TestScalersWithoutMeanCentering(unittest.TestCase):
    """

    PCA and PLS always subtract the mean, so all the results should be consistent with that for any scaler.
    Compare with the scikit-learn algorithms.

    """

    scalers = (ChemometricsRobustScaler(), RobustScaler(), RobustScaler(with_centering=False), MinMaxScaler(),
               MaxAbsScaler(), StandardScaler(), ChemometricsScaler(with_mean=False),
               ChemometricsGLog(lam=1, with_mean=False))

    def setUp(self):
        self.x, self.y, self.classes = skewed_data()
        self.cv = KFold(5, shuffle=True, random_state=0)

    def q2(self, scaler, y, y_scaler):
        """ Q2Y from scikit-learn """
        press = total = 0
        for train, test in self.cv.split(self.x):
            xs, ys = clone(scaler).fit(self.x[train]), clone(y_scaler).fit(y[train])
            pls = PLSRegression(3, scale=False).fit(xs.transform(self.x[train]), ys.transform(y[train]))
            press += np.sum((ys.transform(y[test]) - pls.predict(xs.transform(self.x[test])).reshape(-1, 1)) ** 2)
            total += np.sum((ys.transform(y[test]) - ys.transform(y).mean()) ** 2)
        return 1 - press / total

    def test_pls(self):
        y = self.y.reshape(-1, 1)
        for scaler in self.scalers:
            for y_scaler in (ChemometricsScaler(0), scaler):
                with self.subTest(scaler=scaler, y_scaler=y_scaler):
                    model = ChemometricsPLS(ncomps=3, xscaler=scaler, yscaler=y_scaler)
                    model.fit(self.x, self.y)
                    xs, ys = clone(scaler).fit_transform(self.x), clone(y_scaler).fit(y)
                    expected = PLSRegression(3, scale=False).fit(xs, ys.transform(y))
                    predicted = expected.predict(xs).reshape(-1, 1)
                    assert_allclose(model.transform(self.x), model.scores_t, atol=1e-8)
                    assert_allclose(model.transform(x=None, y=self.y).mean(axis=0), 0, atol=1e-8)
                    assert_allclose(model.predict(self.x), ys.inverse_transform(predicted))
                    assert_allclose(model.modelParameters['R2Y'], r2_score(ys.transform(y), predicted))
                    assert_allclose(model.modelParameters['SSX'], np.sum((xs - xs.mean(axis=0)) ** 2))
                    # Reconstruction of X from its scores
                    assert_allclose(clone(scaler).fit(self.x).transform(model.inverse_transform(model.scores_t)),
                                    model.scores_t @ model.loadings_p.T + xs.mean(axis=0), atol=1e-8)
                    model.cross_validation(self.x, self.y, cv_method=self.cv)
                    assert_allclose(model.cvParameters['Q2Y'], self.q2(scaler, y, y_scaler))

    def test_classifiers(self):
        for scaler in self.scalers:
            q2 = self.q2(scaler, self.classes.reshape(-1, 1), ChemometricsScaler(0))
            for classifier in (ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA):
                with self.subTest(scaler=scaler, classifier=classifier.__name__):
                    model = classifier(ncomps=3, xscaler=scaler)
                    model.fit(self.x, self.classes)
                    assert_allclose(model.transform(self.x), model.scores_t, atol=1e-8)
                    model.cross_validation(self.x, self.classes, cv_method=self.cv)
                    assert_allclose(model.cvParameters['PLS']['Q2Y'], q2)

    def test_pca(self):
        for scaler in self.scalers:
            with self.subTest(scaler=scaler):
                model = ChemometricsPCA(ncomps=3, scaler=scaler)
                model.fit(self.x)
                total, press = 0, {False: 0, True: 0}
                for train, test in self.cv.split(self.x):
                    fold = clone(scaler).fit(self.x[train])
                    pca, xtest = PCA(3).fit(fold.transform(self.x[train])), fold.transform(self.x[test])
                    total += np.sum((xtest - fold.transform(self.x).mean(axis=0)) ** 2)
                    residuals = xtest - pca.inverse_transform(pca.transform(xtest))
                    press[False] += np.sum(residuals ** 2)
                    press[True] += np.sum((residuals / (1 - np.sum(pca.components_ ** 2, axis=0))) ** 2)
                for impute in press:
                    model.cross_validation(self.x, cv_method=self.cv, press_impute=impute)
                    assert_allclose(model.cvParameters['Q2X'], 1 - press[impute] / total)
                # Imputation doesn't use the value of the variable being imputed
                changed = self.x.copy()
                changed[:, 4] *= 3
                assert_allclose(model._press_impute_pinv(changed, 4), model._press_impute_pinv(self.x, 4))
                error = model._press_impute_pinv(self.x, 4)[:, 4] - self.x[:, 4]
                self.assertLess(np.std(error), np.std(self.x[:, 4]))
                self.assertLess(abs(np.mean(error)), np.std(self.x[:, 4]))


if __name__ == '__main__':
    unittest.main()
