import os
import unittest
from unittest import mock
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pds
import numpy as np
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.cross_decomposition import PLSCanonical, PLSRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import (GroupKFold, KFold, LeaveOneOut, PredefinedSplit, RepeatedKFold, ShuffleSplit,
                                     StratifiedKFold)
from sklearn.preprocessing import StandardScaler

from pyChemometrics import (ChemometricsScaler, ChemometricsPLS, ChemometricsPLSCanonical, ChemometricsPLSDA,
                            ChemometricsPLS_LDA,
                            ChemometricsPLS_Logistic)
from pyChemometrics.utils._diagnostics import suggested_ncomps
from pyChemometrics.objects.ChemometricsPLS import NIPALS_DEFAULTS

"""

Suite of tests to assess coherence and functionality of the PLS regression object.

"""


class TestPLS(unittest.TestCase):
    """

    Test the ChemometricsPLS object functionality, in single Y and multiple Y case.

    """

    def setUp(self):

        try:
            regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression.csv'))
            multiblock_regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression_multiblock.csv'))

        except (IOError, OSError) as ioerr:
            #os.system("python gen_synthetic_datasets.py")
            import tests.gen_synthetic_datasets
            regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression.csv'))
            multiblock_regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression_multiblock.csv'))

        finally:
            # Load expected values for a PLS regression against a Y vector
            self.expected_loadings_p = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_loadings_p.csv'), delimiter=',')
            self.expected_loadings_q = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_loadings_q.csv'), delimiter=',')[np.newaxis, :]
            self.expected_weights_w = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_weights_w.csv'), delimiter=',')
            self.expected_weights_c = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_weights_c.csv'), delimiter=',')[np.newaxis, :]
            self.expected_scores_t = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_scores_t.csv'), delimiter=',')
            self.expected_scores_u = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_scores_u.csv'), delimiter=',')
            self.expected_betacoefs = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_betas.csv'), delimiter=',')[:, np.newaxis]
            self.expected_vips = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_vip.csv'), delimiter=',')
            self.expected_dmodx = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_dmodx.csv'), delimiter=',')

            # Load expected values for a PLS regression model against a Y matrix
            #self.expected_loadings_p_yblock = np.loadtxt('./test_data/pls_reg_yblock_loadings_p.csv', delimiter=',')
            #self.expected_weights_w_yblock = np.loadtxt('./test_data/pls_reg_yblock_weights_w.csv', delimiter=',')
            #self.expected_scores_t_yblock = np.loadtxt('./test_data/pls_reg_yblock_scores_t.csv', delimiter=',')
            #self.expected_scores_u_yblock = np.loadtxt('./test_data/pls_reg_yblock_scores_u.csv', delimiter=',')
            #self.expected_weights_c_yblock = np.loadtxt('./test_data/pls_reg_yblock_weights_c.csv', delimiter=',')
            #self.expected_loadings_q_yblock = np.loadtxt('./test_data/pls_reg_yblock_loadings_q.csv', delimiter=',')
            #self.expected_betacoefs_yblock = np.loadtxt('./test_data/pls_reg_yblock_betacoefs.csv', delimiter=',')

            self.expected_modelParameters = {'R2Y': 0.99442967438303576, 'R2X': 0.024862812917463062,
                                         'SSYcomp': np.array([5.42418672,  1.20742786,  0.27851628]),
                                         'SSXcomp': np.array([9771.727701253702, 9753.909653124007, 9751.37187082537])}

            self.expected_cvParameters = {'Q2Y': 0.13235551819158664, 'Q2X': -0.07088293311330629,
                                      'MeanR2X_Training': 0.028432675283664794,
                                      'MeanR2Y_Training': 0.99636477396947942,
                                      'StdevR2Y_Training': 0.00091660538957527582,
                                      'StdevR2X_Training': 0.0010328402513384574,
                                      'StdevR2X_Test': 0.020839122332640184,
                                      'StdevR2Y_Test': 0.23487165345433084,
                                      'MeanR2X_Test': -0.0226088341347315,
                                      'MeanR2Y_Test': 0.24037626363489187}

            self.expected_t2 = np.array([7.14502906, 6.76939277, 5.74749612])
            self.expected_outliers_t2 = np.array([5, 33])
            self.expected_outliers_dmodx = np.array([1])

            self.expected_scores_t_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_scores_t_par.csv'), delimiter=',')
            self.expected_betas_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_betas_par.csv'), delimiter=',')[:, np.newaxis]
            self.expected_scores_t_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_scores_t_mc.csv'), delimiter=',')
            self.expected_betas_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_betas_mc.csv'), delimiter=',')[:, np.newaxis]

            self.expected_vip_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_vip_mc.csv'), delimiter=',')
            self.expected_vip_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pls_vip_par.csv'), delimiter=',')

            # check this
            self.y = regression_problem.iloc[:, 0].values
            self.ymat = multiblock_regression_problem.values
            self.xmat = regression_problem.iloc[:, 1::].values
            self.xmat_multiy = multiblock_regression_problem.values

            self.expected_permutation = {}

        x_scaler = ChemometricsScaler(1)
        y_scaler = ChemometricsScaler(1)
        self.plsreg = ChemometricsPLS(ncomps=3, xscaler=x_scaler, yscaler=y_scaler)
        self.plsreg_multiblock = ChemometricsPLS(ncomps=3, xscaler=x_scaler, yscaler=y_scaler)

    def test_single_y(self):
        """

        :return:
        """
        self.plsreg.fit(self.xmat, self.y)

        # Test model coefficients , scores and goodness of fit
        assert_allclose(self.plsreg.loadings_p, self.expected_loadings_p)
        assert_allclose(self.plsreg.loadings_q, self.expected_loadings_q)
        assert_allclose(self.plsreg.weights_w, self.expected_weights_w)
        assert_allclose(self.plsreg.weights_c, self.expected_weights_c)
        assert_allclose(self.plsreg.scores_t, self.expected_scores_t)
        assert_allclose(self.plsreg.scores_u, self.expected_scores_u)
        assert_allclose(self.plsreg.beta_coeffs, self.expected_betacoefs)
        assert_allclose(self.plsreg.modelParameters['R2Y'], self.expected_modelParameters['R2Y'])
        assert_allclose(self.plsreg.modelParameters['R2X'], self.expected_modelParameters['R2X'])
        assert_allclose(self.plsreg.modelParameters['SSXcomp'], self.expected_modelParameters['SSXcomp'])
        assert_allclose(self.plsreg.modelParameters['SSYcomp'], self.expected_modelParameters['SSYcomp'])
        assert_allclose(self.plsreg.VIP(), self.expected_vips)

    #def test_multi_y(self):
    #    self.plsreg_multiblock.fit(self.xmat_multiy, self.ymat)
    #    # Assert equality of main model parameters
    #    assert_allclose(self.plsreg_multiblock.loadings_p, self.expected_loadings_p_yblock)
    #    assert_allclose(self.plsreg_multiblock.loadings_q, self.expected_loadings_q_yblock)
    #    assert_allclose(self.plsreg_multiblock.weights_w, self.expected_weights_w_yblock)
    #    assert_allclose(self.plsreg_multiblock.weights_c, self.expected_weights_c_yblock)
    #    assert_allclose(self.plsreg_multiblock.scores_t, self.expected_scores_t_yblock)
    #    assert_allclose(self.plsreg_multiblock.scores_u, self.expected_scores_u_yblock)
    #    assert_allclose(self.plsreg_multiblock.beta_coeffs, self.expected_betacoefs_yblock)
    #    assert_allclose(self.plsreg_multiblock.VIP(), self.expected_vipsw_yblock)
    #    assert_allclose(self.plsreg.modelParameters, self.expected_modelParameters)

    def test_scalers(self):
        """

        :return:
        """
        x_scaler_par = ChemometricsScaler(1 / 2)
        y_scaler_par = ChemometricsScaler(1 / 2)
        x_scaler_mc = ChemometricsScaler(0)
        y_scaler_mc = ChemometricsScaler(0)

        pareto_model = ChemometricsPLS(ncomps=3, xscaler=x_scaler_par, yscaler=y_scaler_par)
        pareto_model_multiy = ChemometricsPLS(ncomps=3, xscaler=x_scaler_par, yscaler=y_scaler_par)
        mc_model = ChemometricsPLS(ncomps=3, xscaler=x_scaler_mc, yscaler=y_scaler_mc)
        mc_model_multiy = ChemometricsPLS(ncomps=3, xscaler=x_scaler_mc, yscaler=y_scaler_mc)

        pareto_model.fit(self.xmat, self.y)
        pareto_model_multiy.fit(self.xmat_multiy, self.ymat)
        mc_model.fit(self.xmat, self.y)
        mc_model_multiy.fit(self.xmat_multiy, self.ymat)

        assert_allclose(pareto_model.scores_t, self.expected_scores_t_par)
        assert_allclose(pareto_model.beta_coeffs, self.expected_betas_par)
        assert_allclose(pareto_model.VIP(), self.expected_vip_par)

        #assert_allclose(pareto_model_multiy.scores_t, self.expected_scores_t_yblock_par)
        #assert_allclose(pareto_model_multiy.beta_coeffs, self.expected_betacoefs_yblock_par)

        assert_allclose(mc_model.scores_t, self.expected_scores_t_mc)
        assert_allclose(mc_model.beta_coeffs, self.expected_betas_mc)
        assert_allclose(mc_model.VIP(), self.expected_vip_mc)

        #assert_allclose(mc_model_multiy.scores_t, self.expected_scores_t_yblock_mc)
        #assert_allclose(mc_model_multiy.beta_coeffs, self.expected_betacoefs_yblock_mc)

    def test_cv_single_y(self):
        """

        :return:
        """
        # Fix the seed for the permutation test and cross_validation
        np.random.seed(0)
        self.plsreg.cross_validation(self.xmat, self.y)

        assert_allclose(self.plsreg.cvParameters['Q2Y'], self.expected_cvParameters['Q2Y'])
        assert_allclose(self.plsreg.cvParameters['Q2X'], self.expected_cvParameters['Q2X'])
        assert_allclose(self.plsreg.cvParameters['MeanR2X_Training'], self.expected_cvParameters['MeanR2X_Training'])
        assert_allclose(self.plsreg.cvParameters['MeanR2Y_Training'], self.expected_cvParameters['MeanR2Y_Training'])
        assert_allclose(self.plsreg.cvParameters['MeanR2X_Test'], self.expected_cvParameters['MeanR2X_Test'])
        assert_allclose(self.plsreg.cvParameters['MeanR2Y_Test'], self.expected_cvParameters['MeanR2Y_Test'])
        assert_allclose(self.plsreg.cvParameters['StdevR2X_Training'], self.expected_cvParameters['StdevR2X_Training'])
        assert_allclose(self.plsreg.cvParameters['StdevR2Y_Training'], self.expected_cvParameters['StdevR2Y_Training'])
        assert_allclose(self.plsreg.cvParameters['StdevR2X_Test'], self.expected_cvParameters['StdevR2X_Test'])
        assert_allclose(self.plsreg.cvParameters['StdevR2Y_Test'], self.expected_cvParameters['StdevR2Y_Test'])

    #def test_cv_multi_y(self):
    #    # Fix the seed for the permutation test and cross_validation
    #    np.random.seed(0)
    #    self.plsreg_multiy.cross_validation(self.xmat_multi, self.da_mat)
    #    assert_allclose(self.plsreg_multiblock.cvParameters, self.expected_cvParams_multi)

    def test_permutation(self):
        """

        :return:
        """
        np.random.seed(42)
        self.plsreg.fit(self.xmat, self.y)
        self.plsreg.cross_validation(self.xmat, self.y)
        perm_result, pvals = self.plsreg.permutation_test(self.xmat, self.y, nperms=20)

        # pvals keys exist and are in valid range
        self.assertIn('Q2Y', pvals)
        self.assertIn('R2Y_Test', pvals)
        self.assertGreaterEqual(pvals['Q2Y'], 0.0)
        self.assertLessEqual(pvals['Q2Y'], 1.0)
        self.assertGreaterEqual(pvals['R2Y_Test'], 0.0)
        self.assertLessEqual(pvals['R2Y_Test'], 1.0)

        # null distributions have correct shape and are actually populated (not all zeros)
        self.assertEqual(perm_result['Q2Y'].shape, (20,))
        self.assertEqual(perm_result['R2Y'].shape, (20,))
        self.assertEqual(perm_result['R2Y_Test'].shape, (20,))
        self.assertFalse(np.all(perm_result['R2Y_Test'] == 0.0),
                         "R2Y_Test null distribution was never populated")

        # a highly predictive model (R2Y ~0.99) should yield a low Q2Y p-value
        self.assertLess(pvals['Q2Y'], 0.5)

    def test_hotellingt2(self):
        """

        :return:
        """
        self.plsreg.fit(self.xmat, self.y)
        t2 = self.plsreg.hotelling_T2(comps=None)
        assert_allclose(t2, self.expected_t2)

    def test_dmodx(self):
        """

        :return:
        """
        self.plsreg.fit(self.xmat, self.y)
        dmodx = self.plsreg.dmodx(self.xmat)
        assert_allclose(dmodx, self.expected_dmodx)

    def test_outliers(self):
        """

        :return:
        """
        self.plsreg.fit(self.xmat, self.y)
        outliers_t2 = self.plsreg.outlier(self.xmat)
        outliers_dmodx = self.plsreg.outlier(self.xmat, measure='DmodX')
        assert_allclose(outliers_t2, self.expected_outliers_t2)
        assert_allclose(outliers_dmodx, self.expected_outliers_dmodx)

    def test_permutation_pvalues(self):
        """
        p-values must match a direct count on the null distribution, here with y unrelated to x.
        """
        # With this seed the p-values are far from 0.1, the constant given by counting the np.where tuple itself
        np.random.seed(1)
        noise = np.random.randn(self.xmat.shape[0])
        self.plsreg.fit(self.xmat, noise)
        self.plsreg.cross_validation(self.xmat, noise)
        null, pvals = self.plsreg.permutation_test(self.xmat, noise, nperms=19)
        self.assertGreater(pvals['Q2Y'], 0.1)
        self.assertAlmostEqual(pvals['Q2Y'], (np.sum(null['Q2Y'] >= null['Observed']['Q2Y']) + 1) / 20)
        self.assertAlmostEqual(pvals['R2Y_Test'], (np.sum(null['R2Y_Test'] >= null['Observed']['R2Y_Test']) + 1) / 20)

    def test_vip_explained_variance(self):
        """
        VIPs weight each component by the variance it explains.
        """
        self.plsreg.fit(self.xmat, self.y)
        params = self.plsreg.modelParameters
        explained = -np.diff(np.r_[params['SSY'], params['SSYcomp']])
        expected = np.sqrt(self.xmat.shape[1] * np.dot(self.plsreg.weights_w ** 2, explained) / explained.sum())
        assert_allclose(self.plsreg.VIP(), expected)

        # X block: residuals of the deflation X - TP'
        xscaled = self.plsreg.x_scaler.transform(self.xmat)
        residuals = [np.sum((xscaled - np.dot(self.plsreg.scores_t[:, :a], self.plsreg.loadings_p[:, :a].T)) ** 2)
                     for a in range(self.plsreg.ncomps + 1)]
        explained = -np.diff(residuals)
        expected = np.sqrt(self.xmat.shape[1] * np.dot(self.plsreg.weights_w ** 2, explained) / explained.sum())
        assert_allclose(self.plsreg.VIP(direction='x'), expected)

    def test_cv_distributions(self):
        """
        Scores are kept per fold and match a model fitted on that fold (up to sign).
        """
        cv = KFold(5, shuffle=True, random_state=1)
        self.plsreg.fit(self.xmat, self.y)
        self.plsreg.cross_validation(self.xmat, self.y, cv_method=cv, outputdist=True)
        params = self.plsreg.cvParameters
        # Martens jackknife standard errors
        rounds = len(params['CV_Loadings_p'])
        for name, full in (('Loadings_p', self.plsreg.loadings_p), ('Loadings_q', self.plsreg.loadings_q),
                           ('Weights_w', self.plsreg.weights_w), ('Weights_c', self.plsreg.weights_c),
                           ('Rotations_ws', self.plsreg.rotations_ws), ('Rotations_cs', self.plsreg.rotations_cs),
                           ('Beta', self.plsreg.beta_coeffs.ravel()), ('VIP', self.plsreg.VIP())):
            values = params['CV_VIPw' if name == 'VIP' else 'CV_' + name]
            expected = np.sqrt((rounds - 1) / rounds * np.sum((values - full) ** 2, axis=0))
            assert_allclose(params['Stdev_' + name], expected)
        self.assertEqual(len(params['CV_Train_Scores_t']), 5)
        self.assertEqual(len(params['CV_Train_Scores_u']), 5)

        for fold, (train, test) in enumerate(cv.split(self.xmat)):
            model = ChemometricsPLS(ncomps=self.plsreg.ncomps, xscaler=self.plsreg.x_scaler,
                                    yscaler=self.plsreg.y_scaler)
            model.fit(self.xmat[train], self.y[train])
            signs = np.sign(np.sum(model.loadings_p * params['CV_Loadings_p'][fold], axis=0))
            for key, expected in (('CV_Train_Scores_t', model.scores_t), ('CV_Train_Scores_u', model.scores_u)):
                index, scores = zip(*params[key][fold])
                assert_allclose(index, train)
                assert_allclose(np.array(scores), expected * signs)

    def test_outlier_options(self):
        """
        The Hotelling T2 limit must respect alpha and the selected components.
        """
        self.plsreg.fit(self.xmat, self.y)
        scores = self.plsreg.transform(self.xmat)
        for comps in (None, [0, 1]):
            used = list(range(self.plsreg.ncomps)) if comps is None else comps
            for alpha in (0.5, 0.001):
                radii = self.plsreg.hotelling_T2(comps=comps, alpha=alpha)
                expected = np.where(((scores[:, used] / radii) ** 2).sum(axis=1) > 1)[0]
                assert_allclose(self.plsreg.outlier(self.xmat, comps=comps, alpha=alpha), expected)

    def test_default_scaler_not_shared(self):
        """
        Fitting one model must not change another model using the default scaler.
        """
        first, second = ChemometricsPLS(), ChemometricsPLS()
        first.fit(self.xmat, self.y)
        expected = first.transform(self.xmat)
        second.fit(self.xmat * 5 + 3, self.y)
        assert_allclose(first.transform(self.xmat), expected)

    def test_cv_multi_y(self):
        """
        Q2Y and coefficients for a Y matrix match a direct calculation with scikit-learn.
        """
        ymat = np.c_[self.y, self.xmat[:, :2] + 1]
        for cv in (KFold(5, shuffle=True, random_state=1), KFold(len(ymat))):
            self.plsreg.fit(self.xmat, ymat)
            self.plsreg.cross_validation(self.xmat, ymat, cv_method=cv, outputdist=True)
            params = self.plsreg.cvParameters
            press = total = 0
            for fold, (train, test) in enumerate(cv.split(self.xmat)):
                x_scaler, y_scaler = StandardScaler().fit(self.xmat[train]), StandardScaler().fit(ymat[train])
                pls = PLSRegression(3, scale=False, **NIPALS_DEFAULTS).fit(x_scaler.transform(self.xmat[train]), y_scaler.transform(ymat[train]))
                press += np.sum((y_scaler.transform(ymat[test]) - pls.predict(x_scaler.transform(self.xmat[test]))) ** 2)
                total += np.sum(((ymat[test] - ymat.mean(axis=0)) / y_scaler.scale_) ** 2)
                assert_allclose(params['CV_Beta'][fold], pls.coef_.T)
            assert_allclose(params['Q2Y'], 1 - press / total)
            self.assertEqual(params['Mean_Beta'].shape, self.plsreg.beta_coeffs.shape)

        np.random.seed(0)
        null, pvals = self.plsreg.permutation_test(self.xmat, ymat, nperms=3)
        self.assertEqual(null['Beta'].shape, (3,) + self.plsreg.beta_coeffs.shape)

    def test_score_new_data(self):
        """
        R2 for samples not used in the model matches the definition used in scikit-learn.
        """
        ymat = np.c_[self.y, self.xmat[:, 0] * 1000 + 50]
        train, test = np.arange(35), np.arange(35, 50)
        for power in (0, 0.5, 1):
            for y in (self.y[:, np.newaxis], ymat):
                with self.subTest(power=power, n_y=y.shape[1]):
                    model = ChemometricsPLS(ncomps=3, xscaler=ChemometricsScaler(power), yscaler=ChemometricsScaler(power))
                    model.fit(self.xmat[train], y[train])
                    for samples in (train, test):
                        x_new, y_new = self.xmat[samples], y[samples]
                        expected = r2_score(y_new / y[train].std(0) ** power,
                                            model.predict(x_new) / y[train].std(0) ** power,
                                            multioutput='variance_weighted')
                        assert_allclose(model.score(x_new, y_new), expected)
                        x_stdev = self.xmat[train].std(0) ** power
                        expected = r2_score(x_new / x_stdev, model.predict(y=y_new) / x_stdev,
                                            multioutput='variance_weighted')
                        assert_allclose(model.score(x_new, y_new, 'x'), expected)
                    assert_allclose(model.score(self.xmat[train], y[train]), model.modelParameters['R2Y'])

    def test_score_undefined(self):
        """
        There is no R2 for a single sample, and this can not affect averages or be reported as significant.
        """
        self.plsreg.fit(self.xmat, self.y)
        self.assertTrue(np.isnan(self.plsreg.score(self.xmat[:1], self.y[:1])))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.plsreg.cross_validation(self.xmat, self.y, cv_method=KFold(len(self.y)))
            _, pvals = self.plsreg.permutation_test(self.xmat, self.y, nperms=2, cv_method=KFold(len(self.y)))
        # In a cross-validation the R2 of the held-out samples is around the mean of the training set, so it is defined
        self.assertTrue(np.isfinite(self.plsreg.cvParameters['MeanR2Y_Test']))
        self.assertTrue(np.isfinite(pvals['R2Y_Test']))
        self.assertTrue(np.isfinite(pvals['Q2Y']))

        # A test set with a single sample, and 2 others
        folds = np.r_[0, np.arange(len(self.y) - 1) % 2 + 1]
        self.plsreg.cross_validation(self.xmat, self.y, cv_method=PredefinedSplit(folds), outputdist=True)
        params = self.plsreg.cvParameters
        self.assertTrue(np.all(np.isfinite(params['CVR2Y_Test'])))
        assert_allclose(params['MeanR2Y_Test'], np.mean(params['CVR2Y_Test']))

    def test_held_out_r2(self):
        """
        R2 of the held-out samples in each round: around the mean of the training set, in its scale.
        """
        folds = np.random.default_rng(0).permutation(len(self.y)) % 5
        for model, y in ((ChemometricsPLS(ncomps=2), self.y),
                         (ChemometricsPLS(ncomps=2, xscaler=ChemometricsScaler(0.5), yscaler=ChemometricsScaler(0)), self.y)):
            model.cross_validation(self.xmat, y, cv_method=PredefinedSplit(folds), outputdist=True)
            for fold in range(5):
                train, test = folds != fold, folds == fold
                fitted = clone(model).fit(self.xmat[train], y[train])
                ytrue = np.asarray(y, dtype=float).reshape(len(y), -1)
                scale = fitted.y_scaler.scale_ if fitted.y_scaler.scale_ is not None else 1
                press = np.sum(((ytrue[test] - fitted.predict(self.xmat[test]).reshape(len(ytrue[test]), -1)) / scale) ** 2)
                total = np.sum(((ytrue[test] - ytrue[train].mean(0)) / scale) ** 2)
                assert_allclose(model.cvParameters['CVR2Y_Test'][fold], 1 - press / total)
                x_scale = fitted.x_scaler.scale_
                xpred = fitted.predict(y=y[test])
                press = np.sum(((self.xmat[test] - xpred) / x_scale) ** 2)
                total = np.sum(((self.xmat[test] - self.xmat[train].mean(0)) / x_scale) ** 2)
                assert_allclose(model.cvParameters['CVR2X_Test'][fold], 1 - press / total)


class TestPLSStatistics(unittest.TestCase):
    """

    Check the statistics with simulated data, where the correct answer is known.

    """

    models = (ChemometricsPLS, ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA)

    def simulate(self, n, p, seed=0):
        loadings = np.random.default_rng(p).standard_normal((2, p))
        rng = np.random.default_rng(seed)
        t = rng.standard_normal((n, 2))
        return t @ loadings + rng.standard_normal((n, p)), t[:, 0] + 0.3 * rng.standard_normal(n)

    def test_t2_false_positives(self):
        for model in (ChemometricsPLS, ChemometricsPLSDA):
            rate = []
            for seed in range(300):
                rng = np.random.default_rng(seed)
                x = rng.standard_normal((110, 2))
                # The classes are always both present
                y = np.arange(10) % 2 if model is ChemometricsPLSDA else rng.standard_normal(10)
                fitted = model(ncomps=2, xscaler=None).fit(x[:10], y)
                rate.append(len(fitted.outlier(x[10:])) / 100)
            assert_allclose(np.mean(rate), 0.05, atol=0.01)

    def test_dmodx_false_positives(self):
        for model in self.models:
            rate = []
            for seed in range(10):
                x, y = self.simulate(2500, 20, seed)
                y = y if model is ChemometricsPLS else (y > 0).astype(int)
                fitted = model(ncomps=2, xscaler=None).fit(x[:500], y[:500])
                rate.append(len(fitted.outlier(x[500:], measure='DmodX')) / 2000)
                assert_allclose(fitted._dmodx_fcrit(x[:3]), fitted._dmodx_fcrit(x))
            assert_allclose(np.mean(rate), 0.05, atol=0.015)

    def test_q2_cv_methods(self):
        """ Q2 can't depend on how many times each sample is tested """
        x, y = self.simulate(80, 20)
        for model in self.models:
            response = y if model is ChemometricsPLS else (y > 0).astype(int)
            fitted = model(ncomps=2).fit(x, response)
            q2 = []
            for cv_method in (RepeatedKFold(n_splits=10, n_repeats=5, random_state=0), LeaveOneOut(),
                              KFold(10, shuffle=True, random_state=0),
                              ShuffleSplit(100, test_size=0.1, random_state=0)):
                fitted.cross_validation(x, response, cv_method=cv_method)
                parameters = fitted.cvParameters.get('PLS', fitted.cvParameters)
                q2.append([parameters['Q2Y'], parameters['Q2X']])
            assert_allclose(q2, np.tile(q2[0], (4, 1)), atol=0.06)
            with self.assertRaises(TypeError):
                fitted.cross_validation(x, response, cv_method='kfold')

    def test_q2_same_units(self):
        """ PRESS and the total sum of squares of Y have the scale of the same training set """
        x, y = self.simulate(60, 20)
        y[0] = 15
        press = total = 0
        for train, test in LeaveOneOut().split(x):
            sd = y[train].std()
            x_scaler = StandardScaler().fit(x[train])
            pls = PLSRegression(2, scale=False, **NIPALS_DEFAULTS).fit(x_scaler.transform(x[train]), y[train] / sd)
            press += np.sum((y[test] / sd - pls.predict(x_scaler.transform(x[test])).ravel()) ** 2)
            total += np.sum(((y[test] - y.mean()) / sd) ** 2)
        model = ChemometricsPLS(ncomps=2, yscaler=ChemometricsScaler(1))
        model.cross_validation(x, y, cv_method=LeaveOneOut())
        assert_allclose(model.cvParameters['Q2Y'], 1 - press / total)

    def test_jackknife_errors(self):
        """ The standard errors are close to the variation between independent datasets """
        for model in (ChemometricsPLS, ChemometricsPLSDA):
            names = ('weights_w', 'loadings_p', 'beta_coeffs')
            values, errors = {name: [] for name in names}, {name: [] for name in names}
            for seed in range(80):
                x, y = self.simulate(60, 10, seed)
                y = y if model is ChemometricsPLS else (y > 0).astype(int)
                fitted = model(ncomps=1, xscaler=None).fit(x, y)
                fitted.cross_validation(x, y, cv_method=KFold(10, shuffle=True, random_state=0))
                # The signs of the weights and loadings are arbitrary
                first = fitted if seed == 0 else first
                sign = np.sign(np.sum(fitted.weights_w * first.weights_w))
                parameters = fitted.cvParameters.get('PLS', fitted.cvParameters)
                for name, key in zip(names, ('Weights_w', 'Loadings_p', 'Beta')):
                    values[name].append(getattr(fitted, name).ravel() * (1 if name == 'beta_coeffs' else sign))
                    errors[name].append(parameters['Stdev_' + key].ravel())
            for name in names:
                assert_allclose(np.mean(errors[name]), np.mean(np.std(values[name], axis=0)), rtol=0.25)

    def test_leverages(self):
        model = ChemometricsPLS(ncomps=2).fit(*self.simulate(40, 10))
        for block, t in (('X', model.scores_t), ('Y', model.scores_u)):
            # Diagonal of the hat matrix of a regression with an intercept
            t = np.column_stack([np.ones(40), t])
            assert_allclose(model.leverages(block), np.diag(t @ np.linalg.pinv(t)))
            assert_allclose(np.sum(model.leverages(block)), 3)

    def test_dmodx_training_correction(self):
        x, y = self.simulate(50, 30, seed=1)
        new = self.simulate(40, 30, seed=2)[0]
        for model in self.models:
            for scaler in (None, ChemometricsScaler(1)):
                fitted = model(ncomps=2, xscaler=scaler).fit(x, y if model is ChemometricsPLS else (y > 0).astype(int))
                assert_allclose(np.mean(fitted.dmodx(x) ** 2), 1)
                uncorrected = np.sqrt(fitted._residual_ssx(new) / 28) / fitted.modelParameters['S0X']
                assert_allclose(fitted.dmodx(new), uncorrected)
                # Any mixture of samples
                mixed = np.vstack([new[:5], x[10:20], new[5:8]])
                assert_allclose(fitted.dmodx(mixed), np.concatenate([fitted.dmodx(new)[:5], fitted.dmodx(x)[10:20],
                                                                     fitted.dmodx(new)[5:8]]))


class TestPLSMultiY(unittest.TestCase):
    """

    Models of several Y variables, against direct calculations with scikit-learn and numpy.

    """

    def simulate(self, q, n=80, p=30, seed=0):
        rng = np.random.default_rng(seed)
        t = rng.standard_normal((n, 4))
        x = t @ rng.standard_normal((4, p)) + rng.standard_normal((n, p))
        return x, t @ rng.standard_normal((4, q)) + 0.5 * rng.standard_normal((n, q))

    def test_nipals_tolerance(self):
        """The first weights are the dominant singular vectors of X'Y, which the default tolerance reaches closely."""
        x, y = self.simulate(4)
        xscaled, yscaled = ChemometricsScaler(1).fit_transform(x), ChemometricsScaler(1).fit_transform(y)
        left, _, right = np.linalg.svd(xscaled.T @ yscaled, full_matrices=False)

        def weight_error(model):
            model.fit(x, y)
            return max(np.max(np.abs(np.abs(model.weights_w[:, 0]) - np.abs(left[:, 0]))),
                       np.max(np.abs(np.abs(model.weights_c[:, 0]) / np.linalg.norm(model.weights_c[:, 0]) - np.abs(right[0]))))

        scalers = {'xscaler': ChemometricsScaler(1), 'yscaler': ChemometricsScaler(1)}
        for model_class in (ChemometricsPLS, ChemometricsPLSCanonical):
            with self.subTest(model=model_class.__name__):
                model = model_class(ncomps=2, **scalers)
                self.assertEqual((model.pls_algorithm.tol, model.pls_algorithm.max_iter), (1e-12, 5000))
                self.assertLess(weight_error(model), 1e-6)
                # The scikit-learn defaults can still be chosen, and are less accurate
                loose = model_class(ncomps=2, tol=1e-6, max_iter=500, **scalers)
                self.assertEqual((loose.pls_algorithm.tol, loose.pls_algorithm.max_iter), (1e-6, 500))
                self.assertGreater(weight_error(loose), weight_error(model))
        self.assertEqual(ChemometricsPLSDA(ncomps=2).pls_algorithm.tol, 1e-12)

    def model(self, ncomps):
        return ChemometricsPLS(ncomps, xscaler=ChemometricsScaler(1), yscaler=ChemometricsScaler(1))

    def x_from_y(self, pls, y, ncomps):
        """ X = Ub_uP' with U = YC*, from a scikit-learn model """
        t, p, c, q = (block[:, :ncomps] for block in (pls.x_scores_, pls.x_loadings_, pls.y_weights_, pls.y_loadings_))
        u = y @ np.linalg.pinv(c @ q.T, rcond=1e-12) @ c
        return np.linalg.lstsq(u, t, rcond=None)[0], u, p

    def test_fit(self):
        for q, ncomps in ((1, 3), (2, 2), (2, 4), (5, 3), (5, 5), (5, 8), (20, 4)):
            x, y = self.simulate(q)
            model = self.model(ncomps).fit(x, y)
            xscaled, yscaled = StandardScaler().fit_transform(x), StandardScaler().fit_transform(y)
            for total in range(1, ncomps + 1):
                pls = PLSRegression(total, scale=False, **NIPALS_DEFAULTS).fit(xscaled, yscaled)
                y_residuals = yscaled - pls.predict(xscaled).reshape(yscaled.shape)
                b_u, u, p = self.x_from_y(pls, yscaled, total)
                x_residuals = xscaled - u @ b_u @ p.T
                assert_allclose(model.modelParameters['SSYcomp'][total - 1], np.sum(y_residuals ** 2))
                assert_allclose(model.modelParameters['SSXcomp'][total - 1], np.sum(x_residuals ** 2), rtol=1e-6)
            assert_allclose(model.predict(x), to_original_units(yscaled - y_residuals, y))
            # The documented inner relations: T = Ub_u and Y = Tb_tQ'
            assert_allclose(model.transform(y=y) @ model.b_u @ model.loadings_p.T, xscaled - x_residuals, atol=1e-6)
            assert_allclose(model.scores_t @ model.b_t @ model.loadings_q.T, yscaled - y_residuals, atol=1e-6)
            # All the variables have a variance of 1
            for name, residuals in (('R2VY', y_residuals), ('R2VX', x_residuals)):
                assert_allclose(model.modelParameters[name], 1 - np.mean(residuals ** 2, axis=0), atol=1e-6)
                total_name = 'R2Y' if name == 'R2VY' else 'R2X'
                assert_allclose(np.mean(model.modelParameters[name]), model.modelParameters[total_name])

    def test_y_rotations(self):
        """ C* = C pinv(Q'C) is valid for any algorithm: in PLS canonical, where C is not Q, it gives the U scores """
        from pyChemometrics.objects.ChemometricsPLS import _inner_relations
        for q, ncomps in ((2, 2), (5, 3), (5, 5), (20, 4)):
            x, y = self.simulate(q)
            xscaled, yscaled = StandardScaler().fit_transform(x), StandardScaler().fit_transform(y)
            pls = PLSCanonical(ncomps, scale=False, **NIPALS_DEFAULTS).fit(xscaled, yscaled)
            if ncomps > 1:
                self.assertFalse(np.allclose(pls.y_weights_, pls.y_loadings_, atol=1e-3))
            scores_t, scores_u = pls.transform(xscaled, yscaled)
            rotations_cs, b_u, b_t = _inner_relations(yscaled, scores_t, pls.y_weights_, pls.y_loadings_)
            assert_allclose(rotations_cs, pls.y_rotations_, atol=1e-10)
            assert_allclose(yscaled @ rotations_cs, scores_u, atol=1e-8)
            assert_allclose(scores_u @ b_u, scores_u @ np.linalg.lstsq(scores_u, scores_t, rcond=None)[0], atol=1e-8)
            # The previous formula, pinv(CQ')C, only gives the U scores with as many components as Y variables,
            # where both are the inverse of Q'
            previous = np.linalg.pinv(pls.y_weights_ @ pls.y_loadings_.T, rcond=1e-12) @ pls.y_weights_
            self.assertEqual(np.allclose(yscaled @ previous, scores_u, atol=1e-3), ncomps == q)
            # The same as the previous formula in PLS regression, including with more components than Y variables
            for total in (ncomps, q + 2):
                pls = PLSRegression(min(total, x.shape[1]), scale=False).fit(xscaled, yscaled)
                c, loadings_q = pls.y_weights_, pls.y_loadings_
                assert_allclose(_inner_relations(yscaled, pls.x_scores_, c, loadings_q)[0],
                                np.linalg.pinv(c @ loadings_q.T, rcond=1e-12) @ c, atol=1e-8)

    def test_x_from_y(self):
        """ The prediction of X can't be worse than its mean, or better than a regression with all of Y """
        for seed in range(10):
            for q, ncomps in ((1, 3), (5, 5), (5, 8), (20, 10)):
                x, y = self.simulate(q, seed=seed)
                model = self.model(ncomps).fit(x, y)
                xscaled, yscaled = model._scale_x(x), model._scale_y(y)
                best = yscaled @ np.linalg.lstsq(yscaled, xscaled, rcond=None)[0]
                limit = 1 - np.sum((xscaled - best) ** 2) / np.sum(xscaled ** 2)
                self.assertTrue(0 < model.modelParameters['R2X'] <= limit + 1e-9)

    def test_cv(self):
        for q, ncomps in ((1, 3), (5, 5)):
            x, y = self.simulate(q)
            y = y * np.geomspace(1, 100, q)
            model = self.model(ncomps)
            model.cross_validation(x, y, cv_method=KFold(5))
            press, total = {'Y': 0, 'X': 0}, {'Y': 0, 'X': 0}
            for train, test in KFold(5).split(x):
                x_scaler, y_scaler = StandardScaler().fit(x[train]), StandardScaler().fit(y[train])
                xscaled, yscaled = x_scaler.transform(x), y_scaler.transform(y)
                pls = PLSRegression(ncomps, scale=False, **NIPALS_DEFAULTS).fit(xscaled[train], yscaled[train])
                b_u, _, p = self.x_from_y(pls, yscaled[train], ncomps)
                u = yscaled[test] @ np.linalg.pinv(pls.y_weights_ @ pls.y_loadings_.T, rcond=1e-12) @ pls.y_weights_
                for block, data, predicted in (('Y', yscaled, pls.predict(xscaled[test]).reshape(-1, q)),
                                               ('X', xscaled, u @ b_u @ p.T)):
                    press[block] = press[block] + np.sum((data[test] - predicted) ** 2, axis=0)
                    total[block] = total[block] + np.sum((data[test] - data.mean(axis=0)) ** 2, axis=0)
            for block in ('Y', 'X'):
                assert_allclose(model.cvParameters['Q2V' + block], 1 - press[block] / total[block], rtol=1e-6)
                assert_allclose(model.cvParameters['Q2' + block], 1 - np.sum(press[block]) / np.sum(total[block]),
                                rtol=1e-6)

    def test_unrelated_and_constant_y(self):
        x, y = self.simulate(3)
        y = np.column_stack([y, np.random.default_rng(1).standard_normal(80), np.ones(80)])
        model = self.model(2).fit(x, y)
        model.cross_validation(x, y, cv_method=KFold(5))
        q2, r2 = model.cvParameters['Q2VY'], model.modelParameters['R2VY']
        self.assertTrue(np.all(q2[:3] > 0.3) and q2[3] < 0.1)
        self.assertTrue(np.isnan(q2[4]) and np.isnan(r2[4]) and np.isfinite(model.cvParameters['Q2Y']))
        # Classes as a matrix of booleans
        model.fit(x, y[:, :2] > 0)
        self.assertEqual(model.modelParameters['R2VY'].shape, (2,))

    def test_cv_groups(self):
        groups = np.repeat(np.arange(20), 3)
        rng = np.random.default_rng(0)
        # No relation between X and Y, except for the replicates
        x = rng.standard_normal((20, 30))[groups] + 0.1 * rng.standard_normal((60, 30))
        y = rng.standard_normal((20, 2))[groups]
        model = self.model(3).fit(x, y)
        model.cross_validation(x, y, cv_method=KFold(5, shuffle=True, random_state=0))
        separated = model.cvParameters['Q2Y']
        model.cross_validation(x, y, cv_method=GroupKFold(5), groups=groups)
        self.assertGreater(separated, 0.3)
        self.assertLess(model.cvParameters['Q2Y'], 0.2)
        model.cross_validation(x, y, groups=pds.Series(groups).astype(str))
        self.assertLess(model.cvParameters['Q2Y'], 0.2)
        with self.assertRaisesRegex(ValueError, 'same group'):
            model.cross_validation(x, y, cv_method=KFold(5, shuffle=True, random_state=0), groups=groups)

    def test_scree_plot(self):
        for q in (1, 3):
            x, y = self.simulate(q)
            y = y * np.geomspace(1, 100, q)
            result = self.model(2).scree_plot(x, y, total_comps=6, cv_method=KFold(5))
            for ncomps in range(1, 7):
                single = self.model(ncomps).fit(x, y)
                single.cross_validation(x, y, cv_method=KFold(5))
                assert_allclose(result['R2Y'][ncomps - 1], single.modelParameters['R2Y'])
                assert_allclose(result['Q2Y'][ncomps - 1], single.cvParameters['Q2Y'])
                assert_allclose(result['Q2VY'][ncomps - 1], single.cvParameters['Q2VY'])
            suggested, q2 = result['Suggested_ncomps'], result['Q2Y']
            self.assertLess(q2[suggested] - q2[suggested - 1], 0.05 * abs(q2[suggested - 1]))
        plt.close('all')

    def test_suggested_ncomps(self):
        for q2, expected in (([0.5, 0.7, 0.71, 0.9], 2), ([0.5, 0.4, 0.8], 1), ([0.1, 0.3, 0.6], None),
                             ([-0.2, -0.5], 1), ([-0.2, 0.3, 0.3], 2)):
            self.assertEqual(suggested_ncomps(q2), expected)

    def test_double_cross_validation(self):
        x, y = self.simulate(2)
        model = self.model(2)
        result = model.double_cross_validation(x, y, total_comps=5, repeats=1, outer_cv=KFold(4), inner_cv=KFold(5))
        press = total = 0
        for (train, test), chosen in zip(KFold(4).split(x), result['Chosen_ncomps'][0]):
            # The choice only depends on the training samples
            inner = self.model(2).scree_plot(x[train], y[train], total_comps=5, cv_method=KFold(5))
            self.assertEqual(chosen, inner['Suggested_ncomps'] or 5)
            fitted = self.model(chosen).fit(x[train], y[train])
            scale = np.std(y[train], axis=0)
            press = press + np.sum(((y[test] - fitted.predict(x[test])) / scale) ** 2, axis=0)
            total = total + np.sum(((y[test] - np.mean(y, axis=0)) / scale) ** 2, axis=0)
        assert_allclose(result['Q2VY'][0], 1 - press / total)
        assert_allclose(result['Q2Y'][0], 1 - np.sum(press) / np.sum(total))
        self.assertFalse(model._isfitted)
        # The default splits are different in each repeat
        result = model.double_cross_validation(pds.DataFrame(x), pds.DataFrame(y), repeats=3)
        self.assertEqual((len(np.unique(result['Q2Y'])), np.shape(result['Chosen_ncomps'])), (3, (3, 7)))
        plt.close('all')

    def test_double_cross_validation_groups(self):
        groups = np.repeat(np.arange(20), 3)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((20, 30))[groups] + 0.1 * rng.standard_normal((60, 30))
        y = rng.standard_normal(20)[groups]
        q2 = [np.mean(self.model(2).double_cross_validation(x, y, repeats=2, groups=labels, plot=False)['Q2Y'])
              for labels in (None, groups)]
        self.assertGreater(q2[0], 0.2)
        self.assertLess(q2[1], 0.1)

    def test_component_selection_invalid(self):
        x, y = self.simulate(1)
        classes = (y[:, 0] > 0).astype(int)
        for method in ('scree_plot', 'double_cross_validation'):
            for model in (ChemometricsPLSDA(), ChemometricsPLS_Logistic(), ChemometricsPLS_LDA()):
                with self.assertRaises(NotImplementedError):
                    getattr(model, method)(x, classes)
            with self.assertRaisesRegex(ValueError, 'at least 2'):
                getattr(self.model(1), method)(x, y, total_comps=1)

    def test_invalid_settings(self):
        for model in (ChemometricsPLS, ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA):
            for settings in ({'xscaler': 5}, {'not_an_option': 1}, {'pls_algorithm': PLSCanonical}):
                with self.assertRaises(TypeError):
                    model(2, **settings)
        with self.assertRaises(TypeError):
            ChemometricsPLS(2, yscaler='uv')

    def test_invalid_arguments(self):
        x, y = self.simulate(1)
        for model, response in ((ChemometricsPLS(2), y), (ChemometricsPLSDA(2), (y[:, 0] > 0).astype(int))):
            with self.assertRaisesRegex(AttributeError, 'not fitted'):
                model.inverse_transform(t=np.ones((3, 2)))
            model.fit(x, response)
            for call, message in ((lambda: model.transform(), 'x or y'),
                                  (lambda: model.inverse_transform(np.ones((3, 2)), np.ones((3, 2))), 'only one of t'),
                                  (lambda: model.inverse_transform(), 't or u'),
                                  (lambda: model.outlier(x, measure='dmodx'), 'T2 .* or DmodX'),
                                  (lambda: model.VIP('c'), 'per X variable'), (lambda: model.VIP('q'), 'per X variable')):
                with self.assertRaisesRegex(ValueError, message):
                    call()

    def test_single_component_T2(self):
        x, y = self.simulate(1)
        model = ChemometricsPLS(1).fit(x, y)
        assert_allclose(model.hotelling_T2(), model.hotelling_T2(comps=[0]))
        model = ChemometricsPLS(3).fit(x, y)
        assert_allclose(model.hotelling_T2(), model.hotelling_T2(comps=[0, 1]))
        with self.assertRaises(IndexError):
            ChemometricsPLS(1).fit(x, y).hotelling_T2(comps=[0, 1])

    def test_dmodx_undefined(self):
        x, y = self.simulate(1, p=5)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for samples, ncomps in ((80, 5), (5, 4)):
                model = ChemometricsPLS(ncomps).fit(x[:samples], y[:samples])
                with self.assertRaisesRegex(ValueError, 'too many components'):
                    model.dmodx(x)
        self.assertEqual(ChemometricsPLS(4).fit(x, y).dmodx(x).shape, (80,))

    def test_score_weights(self):
        x, y = self.simulate(3)
        model = self.model(2).fit(x[:50], y[:50])
        weights = np.random.default_rng(0).integers(0, 4, 80)
        scaled = model.y_scaler.transform(y), model.y_scaler.transform(model.predict(x))
        expected = r2_score(*scaled, sample_weight=weights, multioutput='variance_weighted')
        assert_allclose(model.score(x, y, sample_weight=weights), expected)
        # The same as repeating the samples
        for block in ('x', 'y'):
            assert_allclose(model.score(x, y, block, sample_weight=weights),
                            model.score(np.repeat(x, weights, axis=0), np.repeat(y, weights, axis=0), block))
            assert_allclose(model.score(x, y, block, sample_weight=np.full(80, 2)), model.score(x, y, block))
        self.assertTrue(np.isnan(model.score(x, y, sample_weight=np.arange(80) == 3)))
        for invalid in (np.ones(79), np.zeros(80), -np.ones(80)):
            with self.assertRaisesRegex(ValueError, 'sample_weight'):
                model.score(x, y, sample_weight=invalid)

    def test_lists(self):
        x, y = self.simulate(2)
        expected, model = self.model(2).fit(x, y), self.model(2).fit(x.tolist(), y.tolist())
        assert_allclose(model.predict(x.tolist()), expected.predict(x))
        assert_allclose(model.score(x.tolist(), y.tolist()), expected.score(x, y))

    def test_permutation_groups(self):
        groups = np.repeat(np.arange(12), [2, 3, 4] * 4)
        rng = np.random.default_rng(0)
        y = rng.standard_normal((12, 2))
        x = (y @ rng.standard_normal((2, 10)))[groups] + 0.3 * rng.standard_normal((36, 10))
        order = rng.permutation(36)
        x, groups = x[order], groups[order]
        model = self.model(2).fit(x, y[groups])
        model.cross_validation(x, y[groups])
        before = model.cvParameters
        responses = []
        original = ChemometricsPLS.cross_validation

        def record(model, x, y, **options):
            responses.append(y)
            return original(model, x, y, **options)

        with mock.patch.object(ChemometricsPLS, 'cross_validation', record):
            null, pvalues = model.permutation_test(x, y[groups], nperms=19, groups=groups)
        self.assertIs(model.cvParameters, before)
        assert_allclose(pvalues['Q2Y'], 0.05)
        assert_allclose(responses[0], y[groups])
        # Every group gets all the Y values of another one
        for response in responses[1:]:
            exchanged = np.array([response[groups == group][0] for group in range(12)])
            assert_allclose(response, exchanged[groups])
            assert_allclose(np.sort(exchanged, axis=0), np.sort(y, axis=0))
        with self.assertRaisesRegex(ValueError, 'same Y'):
            model.permutation_test(x, rng.standard_normal(36), nperms=2, groups=groups)

    def test_x_residuals(self):
        x, y = self.simulate(2)
        new = self.simulate(2, seed=3)[0]
        model = self.model(3).fit(x, y)
        assert_allclose(model.x_residuals(x), model._scale_x(x) - model.scores_t @ model.loadings_p.T, atol=1e-10)
        for data in (x, new):
            residuals = model.x_residuals(data)
            assert_allclose(np.sum(residuals ** 2, axis=1), model._residual_ssx(data))
            assert_allclose(model.x_residuals(data, scale=False), residuals * np.std(x, axis=0))

    def test_plots(self):
        x, y = self.simulate(3)
        classes = (y[:, 0] > 0).astype(int)
        for model, response, responses in ((self.model(3), y, 3), (self.model(3), y[:, 0], 1),
                                           (ChemometricsPLSDA(3), classes, 1), (ChemometricsPLS_LDA(3), classes, 1)):
            with self.assertRaisesRegex(AttributeError, 'not fitted'):
                model.plot_scores()
            model.fit(x, response)
            with self.assertRaisesRegex(ValueError, 'cross_validation'):
                model.plot_model_parameters(cross_val=True)
            model.cross_validation(x, response, cv_method=KFold(5))
            results = model.cvParameters.get('PLS', model.cvParameters)
            for comps in ((0, 1), [2, 0], [1]):
                model.plot_scores(comps=comps, color=classes)
                expected = np.c_[np.arange(80), model.scores_t[:, comps]][:, -2:]
                for idx in range(2):
                    assert_allclose(plt.gca().collections[idx].get_offsets(), expected[classes == idx])
                plt.close('all')
            for parameter, values, name in (('w', model.weights_w[:, 1], 'Weights_w'),
                                            ('p', model.loadings_p[:, 1], 'Loadings_p'),
                                            ('q', model.loadings_q[:, 1], 'Loadings_q'),
                                            ('beta', model.beta_coeffs[:, responses - 1], 'Beta'),
                                            ('VIP', model.VIP(), 'VIP')):
                model.plot_model_parameters(parameter, component=2, response=responses)
                assert_allclose(plt.gca().lines[0].get_ydata(), values)
                model.plot_model_parameters(parameter, component=2, response=responses, cross_val=True)
                mean = results['Mean_' + name]
                column = {'beta': responses - 1, 'VIP': 0}.get(parameter, 1)
                # The betas of the classifiers have one row per Y variable
                mean = mean.T if parameter == 'beta' and mean.shape[0] != x.shape[1] else mean
                self.assertEqual(len(plt.gca().lines[0].get_ydata()), len(values))
                assert_allclose(plt.gca().lines[0].get_ydata(), mean.reshape(len(mean), -1)[:, column])
                model.plot_model_parameters(parameter, component=2, cross_val=True, bar=True)
                plt.close('all')
            model.plot_dmodx(x)
            model.plot_leverages()
            plt.close('all')
            for options in ({'parameter': 'loadings'}, {'component': 0}, {'component': 4}, {'response': responses + 1}):
                with self.assertRaises(ValueError):
                    model.plot_model_parameters(**options)
            with self.assertRaises(ValueError):
                model.plot_scores(comps=[0, 3])

    def test_settings_unfit(self):
        x, y = self.simulate(1)
        classes = (y[:, 0] > 0).astype(int)
        for model, response in ((self.model(3), y), (ChemometricsPLSDA(3), classes)):
            settings = [('ncomps', 2), ('x_scaler', ChemometricsScaler(0.5))]
            for name, value in settings + ([('y_scaler', None)] if response is y else []):
                model.fit(x, response)
                model.cross_validation(x, response, cv_method=KFold(5))
                setattr(model, name, value)
                self.assertFalse(model._isfitted)
                for attribute in ('scores_t', 'scores_u', 'weights_w', 'weights_c', 'loadings_p', 'loadings_q', 'rotations_ws',
                                  'rotations_cs', 'b_u', 'b_t', 'beta_coeffs', 'modelParameters', 'cvParameters'):
                    self.assertIsNone(getattr(model, attribute))
                self.assertEqual(model.pls_algorithm.n_components, model.ncomps)
            self.assertEqual(model.fit(x, response).scores_t.shape, (80, 2))

    def test_cv_methods_with_y(self):
        x, y = self.simulate(1)
        classes = (y[:, 0] > 0).astype(int)
        model = self.model(2)
        for response in (classes, classes[:, np.newaxis]):
            model.cross_validation(x, response, cv_method=StratifiedKFold(5))
            self.assertGreater(model.cvParameters['Q2Y'], 0)

    def test_cv_results_replaced(self):
        x, y = self.simulate(2)
        other_x, other_y = self.simulate(2, n=50, seed=5)
        model = self.model(2).fit(x, y)
        model.cross_validation(x, y, cv_method=KFold(5), outputdist=True)
        self.assertEqual([len(scores) for scores in model.cvParameters['CV_Test_Scores_t']], [16] * 5)
        assert_allclose([score for _, score in model.cvParameters['CV_Test_Scores_t'][0]][0].shape, (2,))
        # Cross-validation of other data doesn't depend on the fitted model, or change it
        expected = self.model(2)
        expected.cross_validation(other_x, other_y, cv_method=KFold(5))
        before = model.predict(x)
        model.cross_validation(other_x, other_y, cv_method=KFold(5))
        self.assertEqual(set(model.cvParameters), set(expected.cvParameters))
        for name, value in expected.cvParameters.items():
            if name == 'Rounds':
                for metric, parts in value.items():
                    for part, rounds in parts.items():
                        assert_allclose(model.cvParameters[name][metric][part], rounds, err_msg=metric)
            else:
                assert_allclose(model.cvParameters[name], value, err_msg=name)
        assert_allclose(model.predict(x), before)
        model.fit(x, y)
        self.assertIsNone(model.cvParameters)
        # The observed Q2Y is calculated if necessary
        _, pvalues = model.permutation_test(x, y, nperms=19, cv_method=KFold(5))
        assert_allclose(pvalues['Q2Y'], 0.05)

    def test_u_scores(self):
        """
        transform with x and y gives the T and U scores of the fitted model, for the training samples and any others.
        """
        rng = np.random.default_rng(0)
        x, y = self.simulate(3)
        classes = np.array(['a', 'b', 'c'])[np.argsort(np.argsort(y[:, 0])) * 3 // len(y)]
        for model, response in ((self.model(4), y), (self.model(2), y), (self.model(3), y[:, 0]),
                                (ChemometricsPLS(3, xscaler=ChemometricsScaler(0.5), yscaler=ChemometricsScaler(1)), y),
                                (ChemometricsPLSDA(3), classes), (ChemometricsPLSDA(3), classes == 'a'),
                                (ChemometricsPLS_LDA(2), classes), (ChemometricsPLS_Logistic(3), classes == 'a')):
            with self.subTest(model=type(model).__name__, y=response.shape, ncomps=model.ncomps):
                t, u = model.fit_transform(x, response)
                assert_allclose(t, model.scores_t, atol=1e-10)
                assert_allclose(u, model.scores_u, atol=1e-10)
                # Calculated separately: Y is deflated by each component, and projected on the weights of the next one
                numeric = model._encode_y(response) if hasattr(model, '_encode_y') else response.reshape(len(x), -1)
                residual = model.y_scaler.transform(numeric) - np.mean(model.y_scaler.transform(numeric), axis=0)
                for comp in range(model.ncomps):
                    c = model.weights_c[:, comp]
                    assert_allclose(model.scores_u[:, comp], residual @ c / (c @ c), atol=1e-10)
                    residual = residual - np.outer(model.scores_t[:, comp], model.loadings_q[:, comp])
                # The scores of a sample don't depend on the other samples provided
                some = rng.choice(len(x), 7, replace=False)
                t, u = model.transform(x[some], response[some])
                assert_allclose(t, model.scores_t[some], atol=1e-10)
                assert_allclose(u, model.scores_u[some], atol=1e-10)
                # New samples: the same result one at a time, and only X changes the T scores
                new_x = x[some] + rng.normal(size=x[some].shape)
                t, u = model.transform(new_x, response[some])
                assert_allclose(t, model.transform(new_x))
                assert_allclose(u[:1], model.transform(new_x[:1], response[some][:1])[1])
                self.assertFalse(np.allclose(u[:, 1:], model.scores_u[some][:, 1:]))
                assert_allclose(u[:, 0], model.scores_u[some][:, 0], atol=1e-10)
                # The projection of Y alone is still the one used to predict X from Y
                projection = model.transform(y=response)
                self.assertEqual(projection.shape, model.scores_u.shape)
                if not hasattr(model, '_encode_y'):
                    assert_allclose(model.predict(y=response), model.x_scaler.inverse_transform(
                        projection @ model.b_u @ model.loadings_p.T + model._x_center))
                    with self.assertRaisesRegex(ValueError, 'only one of x and y'):
                        model.predict(x, response)
                self.assertFalse(np.allclose(projection, model.scores_u))
                if model.weights_c.shape[0] == 1:
                    # Both are proportional to a single Y in the first component
                    assert_allclose(np.abs(np.corrcoef(projection[:, 0], model.scores_u[:, 0])[0, 1]), 1)

    def test_cv_u_scores(self):
        x, y = self.simulate(2)
        classes = (y[:, 0] > 0).astype(int)
        for model, response, results, name in ((self.model(3), y, lambda m: m.cvParameters, 'CV_Test_Scores_u'), (
                ChemometricsPLSDA(3), classes, lambda m: m.cvParameters['PLS'], 'CV_TestScores_u')):
            cv = KFold(4)
            model.fit(x, response)
            model.cross_validation(x, response, cv_method=cv, outputdist=True)
            for (train, test), held_out in zip(cv.split(x), results(model)[name]):
                fold = clone(model).fit(x[train], response[train])
                expected = fold.transform(x[test], response[test])[1]
                self.assertEqual([idx for idx, _ in held_out], test.tolist())
                # The sign of each component is the one of the model with all the samples
                assert_allclose(np.abs([scores for _, scores in held_out]), np.abs(expected), atol=1e-10)


def to_original_units(scaled, original):
    return scaled * np.std(original, axis=0) + np.mean(original, axis=0)


if __name__ == '__main__':
    unittest.main()


