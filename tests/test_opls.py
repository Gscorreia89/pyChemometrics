import unittest
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
import scipy.stats as st
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import (GroupKFold, KFold, PredefinedSplit, ShuffleSplit, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from pyChemometrics import (ChemometricsOrthogonalPLS, ChemometricsOrthogonalPLSDA, ChemometricsPLS, ChemometricsPLSDA,
                            ChemometricsScaler)
from pyChemometrics.utils._ortho_filter_pls import OrthogonalPLSRegression


def simulate(n=60, p=40, seed=0):
    """ X with 4 sources of variation, of which 2 are related to y """
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n, 4))
    x = t @ rng.standard_normal((4, p)) + 0.5 * rng.standard_normal((n, p)) + 5
    return x, t[:, 0] + 0.5 * t[:, 1] + 0.3 * rng.standard_normal(n) + 3


def trygg_wold(x, y, n_ortho):
    """
    O-PLS for a single y, written directly from the steps in Trygg and Wold, J. Chemometrics 2002; 16: 119-128.
    x and y are mean centered. Returns the predictive w, t, p and c, and the orthogonal W, T and P.
    """
    x = x.copy()
    w = x.T @ y / (y.T @ y)
    w /= np.linalg.norm(w)
    w_ortho, t_ortho, p_ortho = np.zeros((x.shape[1], n_ortho)), np.zeros((x.shape[0], n_ortho)), np.zeros((x.shape[1], n_ortho))
    for k in range(n_ortho):
        t = x @ w
        p = x.T @ t / (t.T @ t)
        wo = p - (w.T @ p / (w.T @ w)) * w
        wo /= np.linalg.norm(wo)
        to = x @ wo
        po = x.T @ to / (to.T @ to)
        x -= to @ po.T
        w_ortho[:, [k]], t_ortho[:, [k]], p_ortho[:, [k]] = wo, to, po
    t = x @ w
    return w, t, x.T @ t / (t.T @ t), (y.T @ t / (t.T @ t)).item(), w_ortho, t_ortho, p_ortho


class TestOrthogonalPLSAlgorithm(unittest.TestCase):
    """

    The algorithm, against the steps of the publication and against PLS regression.

    """

    def test_reference(self):
        x, y = simulate()
        xc, yc = x - x.mean(axis=0), (y - y.mean()).reshape(-1, 1)
        for ncomps in (1, 2, 3, 6):
            model = OrthogonalPLSRegression(ncomps).fit(x, y)
            w, t, p, c, w_ortho, t_ortho, p_ortho = trygg_wold(xc, yc, ncomps - 1)
            assert_allclose(model.x_weights_, np.c_[w, w_ortho], atol=1e-10)
            assert_allclose(model.x_scores_, np.c_[t, t_ortho], atol=1e-9)
            assert_allclose(model.x_loadings_, np.c_[p, p_ortho], atol=1e-10)
            assert_allclose(model.y_weights_, [[c] + [0] * (ncomps - 1)], atol=1e-12)
            # The input is not changed
            assert_allclose(x.mean(axis=0), 5, atol=1)

    def test_properties(self):
        x, y = simulate()
        xc, yc = x - x.mean(axis=0), (y - y.mean()).reshape(-1, 1)
        for ncomps in (2, 4, 7):
            model = OrthogonalPLSRegression(ncomps).fit(x, y)
            scores = model.x_scores_
            # The orthogonal scores are not related to y, and all the scores are orthogonal to each other
            assert_allclose(scores[:, 1:].T @ yc, 0, atol=1e-9)
            products = scores.T @ scores
            assert_allclose(products - np.diag(np.diag(products)), 0, atol=1e-8)
            # The predictive scores increase with y
            self.assertGreater((scores[:, [0]].T @ yc).item(), 0)
            self.assertGreater(model.y_weights_[0, 0], 0)
            # T = XW*, also for new samples
            assert_allclose(xc @ model.x_rotations_, scores, atol=1e-9)
            assert_allclose(model.transform(x[:3]), scores[:3], atol=1e-9)
            assert_allclose(model.transform(x[[5]]), scores[[5]], atol=1e-9)
            # The weights have length 1, and the orthogonal ones are orthogonal to the predictive
            assert_allclose(np.linalg.norm(model.x_weights_, axis=0), 1)
            assert_allclose(model.x_weights_[:, 1:].T @ model.x_weights_[:, 0], 0, atol=1e-10)
            # Same predictions as PLS regression with the same number of components
            pls = PLSRegression(ncomps, scale=False).fit(x, y)
            assert_allclose(model.coef_, pls.coef_.reshape(1, -1), atol=1e-10)
            assert_allclose(model.predict(x).ravel(), pls.predict(x).ravel())
            # The predictive component is the single component of a PLS model of the filtered X
            filtered = xc - scores[:, 1:] @ model.x_loadings_[:, 1:].T
            single = PLSRegression(1, scale=False).fit(filtered, yc)
            assert_allclose(np.abs(single.transform(filtered).ravel()), np.abs(scores[:, 0]), atol=1e-9)

    def test_invalid(self):
        x, y = simulate()
        with self.assertRaisesRegex(ValueError, 'single Y variable'):
            OrthogonalPLSRegression(2).fit(x, np.c_[y, y])
        with self.assertRaisesRegex(ValueError, 'constant'):
            OrthogonalPLSRegression(2).fit(x, np.ones(len(y)))
        for ncomps in (0, x.shape[1] + 1):
            with self.assertRaisesRegex(ValueError, 'number of components'):
                OrthogonalPLSRegression(ncomps).fit(x, y)
        # X with a single source of variation, which is all related to y: nothing is orthogonal
        rng = np.random.default_rng(0)
        t = rng.standard_normal((30, 1))
        single = t @ rng.standard_normal((1, 8))
        with self.assertWarnsRegex(UserWarning, 'no orthogonal variation'):
            model = OrthogonalPLSRegression(3).fit(single, t.ravel())
        assert_allclose(model.x_scores_[:, 1:], 0)
        assert_allclose(model.predict(single).ravel(), t.ravel(), atol=1e-9)


class TestChemometricsOrthogonalPLS(unittest.TestCase):

    def setUp(self):
        self.x, self.y = simulate()
        self.model = ChemometricsOrthogonalPLS(ncomps=3).fit(self.x, self.y)
        self.pls = ChemometricsPLS(ncomps=3, xscaler=ChemometricsScaler()).fit(self.x, self.y)

    def tearDown(self):
        plt.close('all')

    def test_fit(self):
        model, x, y = self.model, self.x, self.y
        self.assertTrue(is_regressor(model))
        self.assertFalse(is_classifier(model))
        # Same model of Y as PLS
        assert_allclose(model.predict(x), self.pls.predict(x))
        assert_allclose(model.beta_coeffs, self.pls.beta_coeffs, atol=1e-10)
        assert_allclose(model.modelParameters['R2Y'], self.pls.modelParameters['R2Y'])
        assert_allclose(model.score(x, y), self.pls.modelParameters['R2Y'])
        # The parts of the model
        self.assertEqual(model.scores_t.shape, (60, 3))
        assert_array_equal(model.t_pred, model.scores_t[:, [0]])
        assert_array_equal(model.t_ortho, model.scores_t[:, 1:])
        assert_array_equal(model.p_pred, model.loadings_p[:, [0]])
        assert_array_equal(model.p_ortho, model.loadings_p[:, 1:])
        assert_array_equal(model.w_pred, model.weights_w[:, [0]])
        assert_array_equal(model.w_ortho, model.weights_w[:, 1:])
        yscaled = model._scale_y(y.reshape(-1, 1))
        assert_allclose(model.t_ortho.T @ yscaled, 0, atol=1e-9)
        # Explained variance of X: the components and the residuals add to the total
        xscaled = model._scale_x(x)
        residuals = model.x_residuals(x)
        assert_allclose(residuals, xscaled - model.scores_t @ model.loadings_p.T, atol=1e-10)
        assert_allclose(np.sum(model.modelParameters['R2Xcomp']), 1 - np.sum(residuals ** 2) / np.sum(xscaled ** 2))
        assert_allclose(model.modelParameters['SSX'], np.sum(xscaled ** 2))
        self.assertTrue(np.all(model.modelParameters['R2Xcomp'] > 0))

    def test_transform(self):
        model, x, y = self.model, self.x, self.y
        assert_allclose(model.transform(x), model.scores_t, atol=1e-10)
        assert_allclose(model.transform(x[[7]]), model.scores_t[[7]], atol=1e-10)
        assert_allclose(model.transform(y=y), model.scores_u)
        t, u = model.transform(x, y)
        assert_allclose(t, model.scores_t, atol=1e-10)
        assert_allclose(u, model.scores_u)
        t, u = ChemometricsOrthogonalPLS(ncomps=3).fit_transform(x, y)
        assert_allclose(t, model.scores_t, atol=1e-10)
        assert_allclose(model.inverse_transform(u=model.scores_u).ravel(), y)
        assert_allclose(model.inverse_transform(t=model.scores_t),
                        model.x_scaler.inverse_transform(model.scores_t @ model.loadings_p.T))
        for arguments in ({}, {'t': model.scores_t, 'u': model.scores_u}):
            with self.assertRaises(ValueError):
                model.inverse_transform(**arguments)
        with self.assertRaises(ValueError):
            model.transform()
        with self.assertRaises(AttributeError):
            ChemometricsOrthogonalPLS().transform(x)

    def test_x_from_y(self):
        """ X is predicted from y with the predictive component, and can't be better than a regression on y """
        model, x, y = self.model, self.x, self.y
        xscaled, yscaled = model._scale_x(x), model._scale_y(y.reshape(-1, 1))
        best = yscaled @ np.linalg.lstsq(yscaled, xscaled, rcond=None)[0]
        limit = 1 - np.sum((xscaled - best) ** 2) / np.sum(xscaled ** 2)
        r2x = model.modelParameters['R2X']
        self.assertTrue(0 < r2x <= limit + 1e-12)
        self.assertGreater(r2x, 0.95 * limit)
        assert_allclose(model.score(x, y, block_to_score='x'), r2x)
        predicted = model.x_scaler.transform(model.predict(y=y))
        assert_allclose(predicted, model.scores_u @ model.b_u @ model.p_pred.T, atol=1e-10)
        assert_allclose(1 - np.sum((xscaled - predicted) ** 2) / np.sum(xscaled ** 2), r2x)
        # The inner relation: the U score regressed on the predictive T score
        assert_allclose(model.b_t, 1)
        with self.assertRaisesRegex(ValueError, 'only one of x and y'):
            model.predict(x, y)
        with self.assertRaises(ValueError):
            model.predict()

    def test_remove_orthogonal(self):
        x, y = self.x, self.y
        model = ChemometricsOrthogonalPLS(ncomps=4, xscaler=None).fit(x, y)
        filtered = model.remove_orthogonal(x)
        assert_allclose(filtered, x - model.t_ortho @ model.p_ortho.T)
        # A PLS model of the filtered data with one component gives the predictive component
        single = ChemometricsPLS(ncomps=1, xscaler=None).fit(filtered, y)
        assert_allclose(np.abs(single.scores_t), np.abs(model.t_pred), atol=1e-9)
        assert_allclose(single.predict(filtered), model.predict(x))
        # New samples are filtered with the orthogonal components of the model
        new = x[:5] * 1.1
        scores = model.transform(new)
        assert_allclose(model.remove_orthogonal(new), new - scores[:, 1:] @ model.p_ortho.T)
        # The sign of a PLS component is arbitrary
        sign = np.sign(np.sum(single.scores_t * model.t_pred))
        assert_allclose(sign * single.transform(model.remove_orthogonal(new)).ravel(), scores[:, 0], atol=1e-9)

    def test_scalers(self):
        """ Scalers without mean centering give a consistent model """
        x, y = self.x, self.y
        model = ChemometricsOrthogonalPLS(ncomps=3, xscaler=MinMaxScaler(), yscaler=MinMaxScaler()).fit(x, y)
        assert_allclose(model.transform(x), model.scores_t, atol=1e-10)
        assert_allclose(model.scores_t.mean(axis=0), 0, atol=1e-10)
        pls = ChemometricsPLS(ncomps=3, xscaler=MinMaxScaler(), yscaler=MinMaxScaler()).fit(x, y)
        assert_allclose(model.predict(x), pls.predict(x))
        assert_allclose(model.inverse_transform(u=model.transform(y=y)).ravel(), y)
        # The scaler given by the user is not fitted
        scaler = ChemometricsScaler(0.5)
        fitted = ChemometricsOrthogonalPLS(ncomps=2, xscaler=scaler).fit(x, y)
        self.assertFalse(hasattr(scaler, 'scale_'))
        self.assertEqual(fitted.x_scaler.scale_power, 0.5)
        with self.assertRaises(TypeError):
            ChemometricsOrthogonalPLS(xscaler='uv')
        with self.assertRaises(TypeError):
            ChemometricsOrthogonalPLS(yscaler=1)

    def test_diagnostics(self):
        model, x = self.model, self.x
        n = len(x)
        # Hotelling T2 limit for a new observation, with the unbiased variance of the scores
        for orth_comps, columns in (((0,), [0, 1]), ([1], [0, 2]), (None, [0, 1, 2]), ([], [0])):
            k = len(columns)
            limit = k * (n ** 2 - 1) / (n * (n - k)) * st.f.ppf(0.95, k, n - k)
            assert_allclose(model.hotelling_T2(orth_comps=orth_comps),
                            np.sqrt(limit * model.scores_t[:, columns].var(axis=0, ddof=1)))
        with self.assertRaises(ValueError):
            model.hotelling_T2(orth_comps=[2])
        assert_allclose(ChemometricsOrthogonalPLS(ncomps=1).fit(x, self.y).hotelling_T2().shape, (1,))
        assert_allclose(np.sum(model.leverages()), model.ncomps + 1)
        # The corrected DmodX of the training samples has a mean square of 1
        dmodx = model.dmodx(x)
        assert_allclose(np.mean(dmodx ** 2), 1)
        new = x + np.random.default_rng(1).standard_normal(x.shape)
        residuals = np.sum(model.x_residuals(new) ** 2, axis=1)
        assert_allclose(model.dmodx(new), np.sqrt(residuals / (x.shape[1] - 3)) / model.modelParameters['S0X'])
        assert_array_equal(model.outlier(x, measure='DmodX'), np.where(dmodx > model._dmodx_fcrit(x))[0])
        radii = model.hotelling_T2(orth_comps=None)
        assert_array_equal(model.outlier(x), np.where(np.sum((model.scores_t / radii) ** 2, axis=1) > 1)[0])
        self.assertEqual(len(model.outlier(x * 10)), n)
        with self.assertRaises(ValueError):
            model.outlier(x, measure='other')

    def test_cross_validation(self):
        model, x, y = self.model, self.x, self.y
        for cv_method in (KFold(7, shuffle=True, random_state=0), ShuffleSplit(10, test_size=0.2, random_state=0)):
            model.cross_validation(x, y, cv_method=cv_method, outputdist=True)
            self.pls.cross_validation(x, y, cv_method=cv_method)
            results, expected = model.cvParameters, self.pls.cvParameters
            # The same as PLS for everything related to Y
            for name in ('Q2Y', 'MeanR2Y_Training', 'MeanR2Y_Test', 'StdevR2Y_Test'):
                assert_allclose(results[name], expected[name])
            assert_allclose(results['Mean_Beta'].ravel(), expected['Mean_Beta'].ravel(), atol=1e-10)
            assert_allclose(results['Stdev_Beta'].ravel(), expected['Stdev_Beta'].ravel(), atol=1e-10)
            # X predicted from Y with the models of each round
            press, total = 0, 0
            for train, test in cv_method.split(x):
                fold = ChemometricsOrthogonalPLS(ncomps=3).fit(x[train], y[train])
                xscaled = fold._scale_x(x)
                predicted = fold._scale_x(fold.predict(y=y[test]))
                press += np.sum((xscaled[test] - predicted) ** 2, axis=0)
                total += np.sum((xscaled[test] - xscaled.mean(axis=0)) ** 2, axis=0)
            assert_allclose(results['Q2X'], 1 - np.sum(press) / np.sum(total))
            assert_allclose(results['Q2VX'], 1 - press / total)
            self.assertLess(results['Q2X'], model.modelParameters['R2X'])
            for name in ('Loadings_p', 'Weights_w', 'Rotations_ws'):
                self.assertEqual(results['Mean_' + name].shape, (x.shape[1], 3))
                self.assertEqual(results['CV_' + name].shape, (cv_method.get_n_splits(), x.shape[1], 3))
                # The signs are the same in every round, so the means are close to the model with all the samples
                full = getattr(model, {'Loadings_p': 'loadings_p', 'Weights_w': 'weights_w',
                                       'Rotations_ws': 'rotations_ws'}[name])
                self.assertGreater(np.corrcoef(results['Mean_' + name][:, 0], full[:, 0])[0, 1], 0.99)
                self.assertTrue(np.all(results['Stdev_' + name] >= 0))
            self.assertEqual(results['Held_Out_Scores_t'].shape, model.scores_t.shape)
        # Every sample is tested once with KFold, and the held-out predictive scores still follow y
        model.cross_validation(x, y, cv_method=KFold(5))
        self.assertGreater(np.corrcoef(model.cvParameters['Held_Out_Scores_t'][:, 0], y)[0, 1], 0.9)
        # Fitting again removes the results
        model.fit(x, y)
        self.assertIsNone(model.cvParameters)
        with self.assertRaises(TypeError):
            model.cross_validation(x, y, cv_method=7)

    def test_vip(self):
        model, x, y = self.model, self.x, self.y
        total, predictive, orthogonal = (model.VIP(part) for part in ('total', 'predictive', 'orthogonal'))
        assert_allclose(model.VIP(), total)
        # Direct calculation (equations 2.10 to 2.14 of the thesis of Galindo-Prieto, as in the paper): normalised
        # loadings, with the variation of X and Y explained by each component
        p = model.loadings_p / np.linalg.norm(model.loadings_p, axis=0)
        xscaled, yscaled = model._scale_x(x), model._scale_y(y.reshape(-1, 1))
        ssx = np.array([np.sum(np.outer(model.scores_t[:, a], model.loadings_p[:, a]) ** 2) for a in range(3)])
        ssy_pred = np.sum((model.t_pred * model.c_pred) ** 2)
        assert_allclose(ssy_pred, np.sum(yscaled ** 2) * model.modelParameters['R2Y'])
        assert_allclose(np.sum(ssx), np.sum(xscaled ** 2) - np.sum(model.x_residuals(x) ** 2))
        n_vars = x.shape[1]
        ssx_cum, ssy_cum = np.sum(ssx), ssy_pred
        k_pred = n_vars / (ssx[0] / ssx_cum + ssy_pred / ssy_cum)
        k_orth = n_vars / (np.sum(ssx[1:]) / ssx_cum + 0 / ssy_cum)
        assert_allclose(predictive, np.sqrt(k_pred * (p[:, 0] ** 2 * ssx[0] / ssx_cum + p[:, 0] ** 2 * ssy_pred / ssy_cum)))
        assert_allclose(orthogonal, np.sqrt(k_orth * (p[:, 1:] ** 2 @ ssx[1:]) / ssx_cum))
        assert_allclose(total, np.sqrt(n_vars / 2 * (p ** 2 @ ssx / ssx_cum + p[:, 0] ** 2 * ssy_pred / ssy_cum)))
        # Each has a mean square of 1, and with one predictive component its VIP is only the normalised loading
        for vip in (total, predictive, orthogonal):
            assert_allclose(np.mean(vip ** 2), 1)
        assert_allclose(predictive, np.sqrt(n_vars) * np.abs(p[:, 0]))
        # The total is the weighted mean of the two parts
        assert_allclose(total ** 2, predictive ** 2 / k_pred * n_vars / 2 + orthogonal ** 2 / k_orth * n_vars / 2)
        # Without orthogonal components everything is predictive
        single = ChemometricsOrthogonalPLS(ncomps=1).fit(x, y)
        assert_allclose(single.VIP('orthogonal'), 0)
        assert_allclose(single.VIP('predictive'), single.VIP())
        assert_allclose(single.VIP(), np.sqrt(n_vars) * np.abs(single.p_pred.ravel()) / np.linalg.norm(single.p_pred))
        # A variable with a larger part in the predictive component has a larger VIP
        self.assertEqual(np.argmax(model.VIP('predictive')), np.argmax(np.abs(model.p_pred)))
        with self.assertRaises(ValueError):
            model.VIP('w')
        with self.assertRaises(AttributeError):
            ChemometricsOrthogonalPLS().VIP()
        model.cross_validation(x, y, cv_method=KFold(7, shuffle=True, random_state=0), outputdist=True)
        self.assertEqual(model.cvParameters['Mean_VIP'].shape, (n_vars,))
        for name, part in (('VIP_Predictive', predictive), ('VIP_Orthogonal', orthogonal)):
            self.assertEqual(model.cvParameters['CV_' + name].shape, (7, n_vars))
            assert_allclose(np.mean(model.cvParameters['CV_' + name] ** 2, axis=1), 1)
            self.assertGreater(np.corrcoef(model.cvParameters['Mean_' + name], part)[0, 1], 0.9)
            self.assertTrue(np.all(model.cvParameters['Stdev_' + name] > 0))
        with mock.patch.object(plt, 'show'):
            for parameter, part in (('VIP', total), ('VIP_pred', predictive), ('VIP_ortho', orthogonal)):
                assert_allclose(model._variable_parameter(parameter, 1, 1, False)[0], part)
                mean, error = model._variable_parameter(parameter, 1, 1, True)
                assert_allclose(mean, model.cvParameters[{'VIP': 'Mean_VIP', 'VIP_pred': 'Mean_VIP_Predictive',
                                                          'VIP_ortho': 'Mean_VIP_Orthogonal'}[parameter]])
                self.assertEqual(error.shape, (n_vars,))
                model.plot_model_parameters(parameter)
                model.plot_model_parameters(parameter, cross_val=True, bar=True)
                ax = model.plot_loadings(parameter=parameter, kind='bar', cross_val=True)
                self.assertEqual(ax.get_xlabel(), parameter)
                model.plot_loadings(parameter=parameter, interactive=True)
                with self.assertRaisesRegex(ValueError, "doesn't have components"):
                    model.plot_loadings(parameter=parameter, kind='scatter')
                plt.close('all')
        self.assertEqual(model.cvParameters['CV_VIP'].shape, (7, n_vars))
        self.assertGreater(np.corrcoef(model.cvParameters['Mean_VIP'], total)[0, 1], 0.99)
        self.assertTrue(np.all(model.cvParameters['Stdev_VIP'] > 0))

    def test_scree_plot(self):
        x, y = self.x, self.y
        cv_method = KFold(7, shuffle=True, random_state=0)
        model = ChemometricsOrthogonalPLS(ncomps=2)
        with mock.patch.object(plt, 'show'), mock.patch('builtins.print') as printed:
            result = model.scree_plot(x, y, total_comps=4, cv_method=cv_method)
            labels = [tick.get_text() for tick in plt.gcf().axes[0].get_xticklabels()]
            expected = ChemometricsPLS(ncomps=2).scree_plot(x, y, total_comps=4, cv_method=cv_method)
            plt.close('all')
        self.assertFalse(model._isfitted)
        self.assertEqual(model.ncomps, 2)
        # The orthogonal components do not change the predictions of the PLS model with the same number of components
        assert_allclose(result['R2Y'], expected['R2Y'])
        assert_allclose(result['Q2Y'], expected['Q2Y'])
        self.assertEqual(result['Suggested_ncomps'], expected['Suggested_ncomps'])
        if result['Suggested_ncomps'] is not None:
            self.assertEqual(result['Suggested_orthogonal'], result['Suggested_ncomps'] - 1)
            self.assertIn('ncomps = {0}'.format(result['Suggested_ncomps']), printed.call_args_list[0].args[0])
        # The same as the models with each number of components
        for ncomps in range(1, 5):
            fitted = ChemometricsOrthogonalPLS(ncomps=ncomps).fit(x, y)
            fitted.cross_validation(x, y, cv_method=cv_method)
            assert_allclose(result['Q2Y'][ncomps - 1], fitted.cvParameters['Q2Y'])
            assert_allclose(result['R2Y'][ncomps - 1], fitted.modelParameters['R2Y'])
            explained = fitted._explained_ss('x') / fitted.modelParameters['SSX']
            assert_allclose(result['R2X_Predictive'][ncomps - 1], explained[0])
            assert_allclose(result['R2X_Orthogonal'][ncomps - 1], np.sum(explained[1:]), atol=1e-12)
            # Together, what the model explains of X
            residuals = np.sum(fitted.x_residuals(x) ** 2) / fitted.modelParameters['SSX']
            assert_allclose(result['R2X_Predictive'][ncomps - 1] + result['R2X_Orthogonal'][ncomps - 1], 1 - residuals)
        self.assertEqual(labels, ['1 + 0', '1 + 1', '1 + 2', '1 + 3'])
        with self.assertRaises(ValueError):
            model.scree_plot(x, y, total_comps=1)
        with self.assertRaises(TypeError):
            model.scree_plot(x, y, cv_method='other')
        groups = np.repeat(np.arange(20), 3)
        with mock.patch.object(plt, 'show'), mock.patch('builtins.print'):
            grouped = model.scree_plot(x, y, total_comps=3, groups=groups)
            plt.close('all')
        self.assertEqual(grouped['Q2Y'].shape, (3,))

    def test_permutation_test(self):
        model, x, y = self.model, self.x, self.y
        cv_method = KFold(5, shuffle=True, random_state=0)
        np.random.seed(0)
        null, pvalues = model.permutation_test(x, y, nperms=20, cv_method=cv_method)
        self.assertEqual(set(pvalues), {'Q2Y', 'R2Y_Test'})
        self.assertEqual(set(null['Observed']), {'Q2Y', 'R2Y_Test'})
        for name in ('R2Y', 'R2X', 'Q2Y', 'Q2X', 'R2Y_Test', 'R2X_Test'):
            self.assertEqual(null[name].shape, (20,))
        for name in ('Loadings_p', 'Weights_w', 'Rotations_ws'):
            self.assertEqual(null[name].shape, (20, x.shape[1], 3))
        self.assertEqual(null['Beta'].shape, (20, x.shape[1], 1))
        self.assertEqual(null['VIP'].shape, (20, x.shape[1]))
        # A real relation: better than every permutation, so the smallest possible p-value
        assert_allclose(pvalues['Q2Y'], 1 / 21)
        self.assertTrue(np.all(null['Q2Y'] < null['Observed']['Q2Y']))
        # The same splits as cross_validation, and the model itself is not changed
        self.assertIsNone(model.cvParameters)
        model.cross_validation(x, y, cv_method=cv_method)
        assert_allclose(null['Observed']['Q2Y'], model.cvParameters['Q2Y'])
        # The same null distribution of Q2Y as the PLS model with the same number of components
        np.random.seed(0)
        expected = self.pls.permutation_test(x, y, nperms=20, cv_method=cv_method)
        assert_allclose(null['Q2Y'], expected[0]['Q2Y'])
        assert_allclose(null['R2Y'], expected[0]['R2Y'])
        assert_allclose(pvalues['Q2Y'], expected[1]['Q2Y'])
        # No relation: not significant
        noise = np.random.default_rng(5).standard_normal(len(y))
        random_model = ChemometricsOrthogonalPLS(ncomps=3)
        np.random.seed(1)
        self.assertGreater(random_model.permutation_test(x, noise, nperms=20)[1]['Q2Y'], 0.1)
        self.assertTrue(random_model._isfitted)
        # Groups exchange their values as a whole, and need a single value each
        groups = np.repeat(np.arange(20), 3)
        with self.assertRaisesRegex(ValueError, 'same Y'):
            model.permutation_test(x, y, nperms=2, groups=groups)
        grouped = np.random.default_rng(6).standard_normal(20)[groups]
        null, pvalues = model.permutation_test(x, grouped, nperms=3, groups=groups)
        self.assertEqual(null['Q2Y'].shape, (3,))
        with mock.patch.object(plt, 'show'):
            model.plot_permutation_test((null, pvalues))
            model.plot_permutation_test((null, pvalues), metric='R2Y_Test')
            with self.assertRaises(ValueError):
                model.plot_permutation_test((null, pvalues), metric='AUC')

    def test_groups(self):
        x, y = self.x, self.y
        groups = np.repeat(np.arange(20), 3)
        self.model.cross_validation(x, y, groups=groups)
        self.assertTrue(np.isfinite(self.model.cvParameters['Q2Y']))
        self.model.cross_validation(x, y, cv_method=GroupKFold(4), groups=groups)
        with self.assertRaisesRegex(ValueError, 'same group'):
            self.model.cross_validation(x, y, cv_method=KFold(7), groups=groups)

    def test_settings(self):
        model, x, y = self.model, self.x, self.y
        expected = model.scores_t.copy()
        new = clone(model)
        self.assertFalse(new._isfitted)
        self.assertIsNone(new.scores_t)
        self.assertIsNone(new.t_pred)
        self.assertEqual(new.get_params()['ncomps'], 3)
        assert_allclose(new.fit(x, y).scores_t, expected)
        assert_allclose(model.scores_t, expected)
        model.ncomps = 5
        self.assertFalse(model._isfitted)
        self.assertEqual(model.fit(x, y).t_ortho.shape[1], 4)
        model.set_params(ncomps=2, xscaler=ChemometricsScaler(0.5))
        self.assertEqual(model.fit(x, y).scores_t.shape[1], 2)
        self.assertEqual(model.x_scaler.scale_power, 0.5)
        model.y_scaler = None
        self.assertFalse(model._isfitted)
        pipeline = make_pipeline(ChemometricsScaler(0), ChemometricsOrthogonalPLS(ncomps=2))
        self.assertEqual(len(cross_val_score(pipeline, x, y, cv=3)), 3)

    def test_dataframes(self):
        x, y = self.x, self.y
        names = ['v{0}'.format(i) for i in range(x.shape[1])]
        frame, response = pds.DataFrame(x, columns=names), pds.Series(y)
        model = ChemometricsOrthogonalPLS(ncomps=3).fit(frame, response)
        assert_allclose(model.scores_t, self.model.scores_t)
        assert_array_equal(model.feature_names_in_, names)
        assert_allclose(model.predict(frame), self.model.predict(x))
        with self.assertRaisesRegex(ValueError, 'same order'):
            model.transform(frame[names[::-1]])
        # A list and a column vector are also accepted
        assert_allclose(ChemometricsOrthogonalPLS(ncomps=3).fit(x, list(y)).scores_t, self.model.scores_t)
        assert_allclose(ChemometricsOrthogonalPLS(ncomps=3).fit(x, y.reshape(-1, 1)).scores_t, self.model.scores_t)
        with self.assertRaisesRegex(ValueError, 'single Y variable'):
            ChemometricsOrthogonalPLS().fit(x, np.c_[y, y])

    def test_plots(self):
        model, x, y = self.model, self.x, self.y
        model.cross_validation(x, y, cv_method=KFold(5))
        with mock.patch.object(plt, 'show'):
            ax = model.plot_scores(color=y, color_label='y')
            self.assertTrue(ax.get_xlabel().startswith('Tpred'))
            self.assertTrue(ax.get_ylabel().startswith('Tortho1'))
            self.assertTrue(model.plot_scores(orthogonal_component=2, held_out=True).get_ylabel().startswith('Tortho2'))
            with self.assertRaises(ValueError):
                model.plot_scores(orthogonal_component=3)
            model.plot_loadings(comps=0)
            model.plot_loadings(comps=2, parameter='w', cross_val=True, kind='bar')
            model.plot_loadings(comps=[0, 1], kind='scatter')
            model.plot_loadings(parameter='beta', back_scale=False)
            for parameter in ('w_pred', 'p_pred', 'w_ortho', 'p_ortho', 'beta'):
                model.plot_model_parameters(parameter, orthogonal_component=2, cross_val=parameter != 'w_pred')
            with self.assertRaises(ValueError):
                model.plot_model_parameters('p_ortho', orthogonal_component=3)
            with self.assertRaises(ValueError):
                model.plot_model_parameters('q')
            model.plot_explained_variance()
            model.plot_cv_metrics()
            model.plot_dmodx(x)
            model.plot_leverages()
            single = ChemometricsOrthogonalPLS(ncomps=1).fit(x, y)
            self.assertEqual(single.plot_scores().get_xlabel(), 'Sample Index')

    def test_splot(self):
        x, y = self.x, self.y
        # Pareto scaling, where the covariance and the correlation are different
        model = ChemometricsOrthogonalPLS(ncomps=3, xscaler=ChemometricsScaler(0.5)).fit(x, y)
        scaled, scores = model.x_scaler.transform(x), model.scores_t[:, 0]
        covariance = np.array([np.cov(scores, column)[0, 1] for column in scaled.T])
        correlation = np.array([np.corrcoef(scores, column)[0, 1] for column in scaled.T])
        with mock.patch.object(plt, 'show'):
            ax = model.plot_splot(top=3)
            points = ax.collections[0].get_offsets()
            assert_allclose(points[:, 0], covariance, atol=1e-10)
            assert_allclose(points[:, 1], correlation, atol=1e-10)
            self.assertTrue(np.all(np.abs(points[:, 1]) <= 1))
            self.assertEqual(len(ax.texts), 3)
            self.assertIn('p[1]', ax.get_xlabel())
            self.assertIn('p(corr)[1]', ax.get_ylabel())
            # Unit variance scaling: a straight line
            points = self.model.plot_splot().collections[0].get_offsets()
            self.assertAlmostEqual(abs(np.corrcoef(points[:, 0], points[:, 1])[0, 1]), 1, places=10)
            # Names from the DataFrame, colors, and given axes
            names = ['v{0}'.format(i) for i in range(x.shape[1])]
            framed = ChemometricsOrthogonalPLS(ncomps=2, xscaler=ChemometricsScaler(0.5)).fit(pds.DataFrame(x, columns=names), y)
            _, axes = plt.subplots()
            self.assertIs(framed.plot_splot(color=np.abs(framed.VIP()), color_label='VIP', ax=axes), axes)
            self.assertTrue(all(text.get_text() in names for text in axes.texts))
            with self.assertRaises(ValueError):
                model.plot_splot(names=names[:-1])
            with self.assertRaises(ValueError):
                model.plot_splot(color=np.ones(3))
        with self.assertRaises(AttributeError):
            ChemometricsOrthogonalPLS().plot_splot()
        figure = model.plot_splot(interactive=True)
        assert_allclose(np.asarray(figure.data[-1].x, dtype=float), covariance, atol=1e-10)
        # The discriminant model has the same plot
        labels = np.where(y > np.median(y), 'a', 'b')
        classifier = ChemometricsOrthogonalPLSDA(ncomps=2, xscaler=ChemometricsScaler(0.5)).fit(x, labels)
        with mock.patch.object(plt, 'show'):
            points = classifier.plot_splot().collections[0].get_offsets()
        scaled, scores = classifier.x_scaler.transform(x), classifier.scores_t[:, 0]
        assert_allclose(points[:, 1], [np.corrcoef(scores, column)[0, 1] for column in scaled.T], atol=1e-10)


class TestChemometricsOrthogonalPLSDA(unittest.TestCase):

    def setUp(self):
        self.x, y = simulate(n=70, seed=3)
        self.labels = np.where(y > np.median(y), 'treated', 'control')
        self.model = ChemometricsOrthogonalPLSDA(ncomps=3).fit(self.x, self.labels)
        self.plsda = ChemometricsPLSDA(ncomps=3).fit(self.x, self.labels)

    def tearDown(self):
        plt.close('all')

    def test_fit(self):
        model, x, labels = self.model, self.x, self.labels
        self.assertTrue(is_classifier(model))
        assert_array_equal(model.classes_, ['control', 'treated'])
        # Same classifier as PLS-DA with the same number of components
        assert_array_equal(model.predict(x), self.plsda.predict(x))
        assert_allclose(model.beta_coeffs, self.plsda.beta_coeffs, atol=1e-10)
        assert_allclose(model.modelParameters['PLS']['R2Y'], self.plsda.modelParameters['PLS']['R2Y'])
        expected, found = self.plsda.modelParameters['DA'], model.modelParameters['DA']
        for name in ('Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MatthewsMCC', '0-1Loss'):
            assert_allclose(found[name], expected[name])
        assert_array_equal(found['ConfusionMatrix'], expected['ConfusionMatrix'])
        assert_allclose(model.score(x, labels), np.mean(model.predict(x) == labels))
        self.assertEqual(model.modelParameters['S0X'], model.modelParameters['PLS']['S0X'])
        # The second class has the higher predictive scores, and the orthogonal scores don't separate the classes
        treated = labels == 'treated'
        self.assertGreater(model.t_pred[treated].mean(), model.t_pred[~treated].mean())
        assert_allclose(model.t_ortho[treated].mean(axis=0), model.t_ortho[~treated].mean(axis=0), atol=1e-9)
        # Other ways of giving the same classes
        for y in (treated.astype(int), pds.Series(labels), np.c_[~treated, treated].astype(int)):
            assert_allclose(ChemometricsOrthogonalPLSDA(ncomps=3).fit(x, y).scores_t, model.scores_t)
        t, u = model.transform(x, labels)
        assert_allclose(t, model.scores_t, atol=1e-10)
        assert_allclose(u, model.scores_u)
        self.assertEqual(model.dmodx(x).shape, (70,))

    def test_invalid(self):
        x, labels = self.x, self.labels
        three = np.array(['a', 'b', 'c'])[np.arange(70) % 3]
        with self.assertRaisesRegex(ValueError, 'only available for 2 classes'):
            ChemometricsOrthogonalPLSDA().fit(x, three)
        with self.assertRaisesRegex(ValueError, 'only available for 2 classes'):
            ChemometricsOrthogonalPLSDA().fit(x, np.repeat('a', 70))
        with self.assertRaisesRegex(ValueError, 'not seen'):
            self.model.transform(y=three)
        with self.assertRaises(AttributeError):
            ChemometricsOrthogonalPLSDA().predict(x)
        with self.assertRaisesRegex(ValueError, 'both classes'):
            self.model.cross_validation(x[np.argsort(labels)], np.sort(labels), cv_method=KFold(2))

    def test_cross_validation(self):
        model, x, labels = self.model, self.x, self.labels
        cv_method = StratifiedKFold(5, shuffle=True, random_state=0)
        model.cross_validation(x, labels, cv_method=cv_method, outputdist=True)
        self.plsda.cross_validation(x, labels, cv_method=cv_method, outputdist=True)
        results, expected = model.cvParameters, self.plsda.cvParameters
        assert_allclose(results['PLS']['Q2Y'], expected['PLS']['Q2Y'])
        # R2Y of the held-out samples, around the mean of the training set: the same from both implementations
        assert_allclose(results['PLS']['MeanR2Y_Test'], expected['PLS']['MeanR2Y_Test'])
        assert_allclose(results['Rounds']['R2Y']['Held-out'], expected['Rounds']['R2Y']['Held-out'])
        for fold, (train, test) in enumerate(cv_method.split(x, labels)):
            fitted = clone(model).fit(x[train], labels[train])
            dummy = (labels == fitted.classes_[1]).astype(float)
            press = np.sum((dummy[test] - fitted._predict_y(x[test]).ravel()) ** 2)
            total = np.sum((dummy[test] - dummy[train].mean()) ** 2)
            assert_allclose(results['Rounds']['R2Y']['Held-out'][fold], 1 - press / total)
        for name in expected['DA']:
            if name.startswith(('Mean_', 'Stdev_')) and 'Coefs' not in name:
                assert_allclose(np.ravel(results['DA'][name]), np.ravel(expected['DA'][name]), err_msg=name)
        assert_allclose(results['DA']['ROC_Rounds'], expected['DA']['ROC_Rounds'])
        self.assertEqual(set(results['Rounds']), set(expected['Rounds']))
        for name in results['Rounds']:
            if name != 'R2X':
                for part in ('Training', 'Held-out'):
                    assert_allclose(np.ravel(results['Rounds'][name][part]), np.ravel(expected['Rounds'][name][part]))
        # The held-out predictions use the positions in the original data
        predictions = dict(pair for cv_round in results['DA']['CV_TestSamplePrediction'] for pair in cv_round)
        self.assertEqual(sorted(predictions), list(range(70)))
        accuracy = np.mean([predictions[i] == labels[i] for i in range(70)])
        assert_allclose(accuracy, np.average(results['DA']['CV_TestAccuracy'],
                                             weights=[len(test) for _, test in cv_method.split(x, labels)]))
        self.assertEqual(results['PLS']['Mean_Loadings_p'].shape, (x.shape[1], 3))
        self.assertEqual(results['Held_Out_Scores_t'].shape, (70, 3))
        # Default method, and groups
        model.cross_validation(x, labels)
        model.cross_validation(x, labels, groups=np.argsort(np.argsort(labels, kind='stable')) // 2)
        self.assertTrue(0 <= model.cvParameters['DA']['Mean_Accuracy'] <= 1)

    def test_vip_and_permutation_test(self):
        model, x, labels = self.model, self.x, self.labels
        assert_allclose(np.mean(model.VIP() ** 2), 1)
        cv_method = StratifiedKFold(5, shuffle=True, random_state=0)
        np.random.seed(0)
        null, pvalues = model.permutation_test(x, labels, nperms=15, cv_method=cv_method)
        self.assertEqual(set(pvalues), {'Q2Y', 'AUC', 'f1', 'Accuracy'})
        self.assertEqual(set(null['Observed']), set(pvalues))
        for name in ('Q2Y', 'AUC', 'f1', 'Accuracy', 'Precision', 'Recall', '0-1Loss', 'R2Y'):
            self.assertEqual(null[name].shape, (15,))
        self.assertEqual(null['VIP'].shape, (15, x.shape[1]))
        for metric in pvalues:
            assert_allclose(pvalues[metric], 1 / 16)
        # Random classes are predicted at chance level
        self.assertLess(abs(np.mean(null['Accuracy']) - 0.5), 0.1)
        assert_allclose(null['0-1Loss'], 1 - null['Accuracy'])
        # Same result as PLS-DA with the same number of components
        np.random.seed(0)
        expected = self.plsda.permutation_test(x, labels, nperms=15, cv_method=cv_method)
        for name in ('Q2Y', 'AUC', 'Accuracy', 'f1'):
            assert_allclose(null[name], expected[0][name])
            assert_allclose(null['Observed'][name], expected[0]['Observed'][name])
        model.cross_validation(x, labels, cv_method=cv_method)
        self.assertEqual(model.cvParameters['PLS']['Mean_VIP'].shape, (x.shape[1],))
        with mock.patch.object(plt, 'show'):
            model.plot_permutation_test((null, pvalues), metric='AUC')
            model.plot_loadings(parameter='VIP', cross_val=True, kind='bar')
            model.plot_model_parameters('VIP')

    def test_scree_plot(self):
        x, labels = self.x, self.labels
        cv_method = StratifiedKFold(5, shuffle=True, random_state=0)
        model = ChemometricsOrthogonalPLSDA(ncomps=2)
        with mock.patch.object(plt, 'show'), mock.patch('builtins.print'):
            result = model.scree_plot(x, labels, total_comps=3, cv_method=cv_method)
            default = model.scree_plot(x, labels, total_comps=3)
            plt.close('all')
        self.assertEqual(default['Q2Y'].shape, (3,))
        for ncomps in range(1, 4):
            fitted = ChemometricsOrthogonalPLSDA(ncomps=ncomps).fit(x, labels)
            fitted.cross_validation(x, labels, cv_method=cv_method)
            assert_allclose(result['Q2Y'][ncomps - 1], fitted.cvParameters['PLS']['Q2Y'])
            assert_allclose(result['R2Y'][ncomps - 1], fitted.modelParameters['PLS']['R2Y'])
        with self.assertRaisesRegex(ValueError, 'both classes'):
            model.scree_plot(x, labels, cv_method=PredefinedSplit((labels == labels[0]).astype(int)))
        with self.assertRaisesRegex(ValueError, '2 classes'):
            model.scree_plot(x, np.arange(len(labels)) % 3)

    def test_settings(self):
        model, x, labels = self.model, self.x, self.labels
        new = clone(model)
        self.assertIsNone(new.classes_)
        self.assertEqual(set(new.get_params(deep=False)), {'ncomps', 'xscaler'})
        assert_allclose(new.fit(x, labels).scores_t, model.scores_t)
        self.assertEqual(len(cross_val_score(ChemometricsOrthogonalPLSDA(ncomps=2), x, labels, cv=3)), 3)
        model.y_scaler = ChemometricsScaler(1)
        self.assertFalse(model.y_scaler.with_std)

    def test_plots(self):
        model, x, labels = self.model, self.x, self.labels
        with self.assertRaisesRegex(ValueError, 'cross_validation'):
            model.plot_roc()
        model.cross_validation(x, labels, cv_method=StratifiedKFold(5))
        with mock.patch.object(plt, 'show'):
            model.plot_roc()
            model.plot_scores(color=labels)
            model.plot_scores(held_out=True, color=labels)
            model.plot_cv_metrics()
            model.plot_cv_metrics(['AUC', 'R2Y'])
            model.plot_loadings(cross_val=True)
            model.plot_model_parameters('p_pred', cross_val=True)
            model.plot_explained_variance()
            model.plot_dmodx(x)


if __name__ == '__main__':
    unittest.main()
