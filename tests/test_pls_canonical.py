import unittest
from unittest import mock
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
from numpy.testing import assert_allclose
from sklearn.base import clone, is_regressor
from sklearn.cross_decomposition import PLSCanonical, PLSRegression
from sklearn.model_selection import KFold

from pyChemometrics import ChemometricsPLS, ChemometricsPLSCanonical, ChemometricsScaler
from pyChemometrics.objects.ChemometricsPLS import NIPALS_DEFAULTS


def sum_squares(values):
    return np.sum(np.square(values))


class TestChemometricsPLSCanonical(unittest.TestCase):
    """

    PLS canonical: the decomposition of scikit-learn's PLSCanonical, with each block predicted from the other one through
    the inner relation between the scores.

    """

    ncomps = 3

    def setUp(self):
        rng = np.random.default_rng(1)
        n, p, q = 60, 30, 8
        shared = rng.standard_normal((n, 3))
        self.x = (shared @ rng.standard_normal((3, p)) + rng.standard_normal((n, 2)) @ rng.standard_normal((2, p))
                  + 0.5 * rng.standard_normal((n, p)))
        self.y = (shared @ rng.standard_normal((3, q)) + rng.standard_normal((n, 2)) @ rng.standard_normal((2, q))
                  + 0.5 * rng.standard_normal((n, q)))
        self.model = self.new_model().fit(self.x, self.y)
        self.xscaled, self.yscaled = self.model._scale_x(self.x), self.model._scale_y(self.y)

    def new_model(self, ncomps=None, **kwargs):
        return ChemometricsPLSCanonical(ncomps=ncomps or self.ncomps, xscaler=ChemometricsScaler(1),
                                        yscaler=ChemometricsScaler(1), **kwargs)

    def test_decomposition(self):
        model, xscaled, yscaled = self.model, self.xscaled, self.yscaled
        reference = PLSCanonical(self.ncomps, scale=False, **NIPALS_DEFAULTS).fit(xscaled, yscaled)
        scores_t, scores_u = reference.transform(xscaled, yscaled)
        assert_allclose(model.scores_t, scores_t, atol=1e-10)
        assert_allclose(model.scores_u, scores_u, atol=1e-10)
        for name, expected in (('loadings_p', 'x_loadings_'), ('loadings_q', 'y_loadings_'), ('weights_w', 'x_weights_'),
                               ('weights_c', 'y_weights_'), ('rotations_ws', 'x_rotations_'),
                               ('rotations_cs', 'y_rotations_')):
            assert_allclose(getattr(model, name), getattr(reference, expected), atol=1e-10, err_msg=name)
        # T = XW* and U = YC*, with W* = W(P'W)^-1 and C* = C(Q'C)^-1
        assert_allclose(model.rotations_ws, model.weights_w @ np.linalg.inv(model.loadings_p.T @ model.weights_w))
        assert_allclose(model.rotations_cs, model.weights_c @ np.linalg.inv(model.loadings_q.T @ model.weights_c))
        # Each block is deflated with its own scores: both sets are orthogonal, and are not in the residuals
        for scores in (scores_t, scores_u):
            gram = scores.T @ scores
            assert_allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-8)
        assert_allclose(scores_t.T @ (xscaled - scores_t @ model.loadings_p.T), 0, atol=1e-8)
        assert_allclose(scores_u.T @ (yscaled - scores_u @ model.loadings_q.T), 0, atol=1e-8)
        # Unlike in PLS regression, the weights and loadings of Y are different
        self.assertGreater(np.max(np.abs(model.weights_c - model.loadings_q)), 0.01)
        regression = PLSRegression(self.ncomps, scale=False, **NIPALS_DEFAULTS).fit(xscaled, yscaled)
        assert_allclose(model.scores_t[:, 0], regression.x_scores_[:, 0], rtol=1e-4)
        self.assertGreater(np.max(np.abs(model.scores_t[:, 1] - regression.x_scores_[:, 1])), 0.01)

    def test_transform(self):
        model, x, y = self.model, self.x, self.y
        scores_t, scores_u = model.transform(x, y)
        assert_allclose(scores_t, model.scores_t)
        assert_allclose(scores_u, model.scores_u)
        assert_allclose(model.transform(x), model.scores_t)
        assert_allclose(model.transform(y=y), model.scores_u)
        # The U scores of new samples do not depend on X
        assert_allclose(model.transform(x[5:9] + 1, y[5:9])[1], model.scores_u[5:9])
        assert_allclose(model.inverse_transform(u=model.scores_u), model._unscale_y(model.scores_u @ model.loadings_q.T))
        fitted = self.new_model().fit_transform(x, y)
        assert_allclose(fitted[0], model.scores_t)
        assert_allclose(fitted[1], model.scores_u)

    def test_prediction(self):
        model, x, y, xscaled, yscaled = self.model, self.x, self.y, self.xscaled, self.yscaled
        scores_t, scores_u = model.scores_t, model.scores_u
        b_t = np.linalg.lstsq(scores_t, scores_u, rcond=None)[0]
        b_u = np.linalg.lstsq(scores_u, scores_t, rcond=None)[0]
        assert_allclose(model.b_t, b_t, atol=1e-10)
        assert_allclose(model.b_u, b_u, atol=1e-10)
        # The same for both blocks: Y = T b_t Q' and X = U b_u P'
        y_predicted, x_predicted = scores_t @ b_t @ model.loadings_q.T, scores_u @ b_u @ model.loadings_p.T
        assert_allclose(model._scale_y(model.predict(x)), y_predicted, atol=1e-10)
        assert_allclose(model._scale_x(model.predict(y=y)), x_predicted, atol=1e-10)
        assert_allclose(model.beta_coeffs, model.rotations_ws @ b_t @ model.loadings_q.T, atol=1e-10)
        assert_allclose(model.modelParameters['R2Y'], 1 - sum_squares(yscaled - y_predicted) / sum_squares(yscaled))
        assert_allclose(model.modelParameters['R2X'], 1 - sum_squares(xscaled - x_predicted) / sum_squares(xscaled))
        assert_allclose(model.score(x, y), model.modelParameters['R2Y'])
        assert_allclose(model.score(x, y, 'x'), model.modelParameters['R2X'])
        # Not more than the least squares prediction from the same scores, and much better than W*Q', which takes U as T
        least_squares = scores_t @ np.linalg.lstsq(scores_t, yscaled, rcond=None)[0]
        self.assertLessEqual(model.modelParameters['R2Y'], 1 - sum_squares(yscaled - least_squares) / sum_squares(yscaled))
        naive = xscaled @ model.rotations_ws @ model.loadings_q.T
        self.assertGreater(model.modelParameters['R2Y'], 1 - sum_squares(yscaled - naive) / sum_squares(yscaled) + 0.1)
        # New samples
        assert_allclose(model.predict(x[:4]), model.predict(x)[:4])
        assert_allclose(model.predict(y=y[:4]), model.predict(y=y)[:4])

    def test_symmetry(self):
        """
        Exchanging the blocks gives the same model, with the same predictions. The SVD is used in both because the
        NIPALS iterations start from a different block, and only agree up to their tolerance.
        """
        x, y = self.x, self.y
        model, swapped = self.new_model(algorithm='svd').fit(x, y), self.new_model(algorithm='svd').fit(y, x)
        signs = np.sign(np.sum(model.scores_t * swapped.scores_u, axis=0))
        assert_allclose(swapped.scores_u * signs, model.scores_t, atol=1e-8)
        assert_allclose(swapped.scores_t * signs, model.scores_u, atol=1e-8)
        assert_allclose(swapped.loadings_q * signs, model.loadings_p, atol=1e-8)
        assert_allclose(swapped.rotations_cs * signs, model.rotations_ws, atol=1e-8)
        assert_allclose(swapped.predict(y=x), model.predict(x), atol=1e-8)
        assert_allclose(swapped.predict(x=y), model.predict(y=y), atol=1e-8)
        assert_allclose(swapped.modelParameters['R2X'], model.modelParameters['R2Y'])
        assert_allclose(swapped.modelParameters['R2Y'], model.modelParameters['R2X'])
        cv_method = KFold(5, shuffle=True, random_state=0)
        model.cross_validation(x, y, cv_method=cv_method)
        swapped.cross_validation(y, x, cv_method=cv_method)
        assert_allclose(swapped.cvParameters['Q2X'], model.cvParameters['Q2Y'])
        assert_allclose(swapped.cvParameters['Q2Y'], model.cvParameters['Q2X'])
        assert_allclose(swapped.cvParameters['MeanR2X_Test'], model.cvParameters['MeanR2Y_Test'])

    def test_components(self):
        """
        The first components are the same whatever their total number, which is used for the values per component.
        """
        model, x, y = self.model, self.x, self.y
        cv_method = KFold(7, shuffle=True, random_state=0)
        with mock.patch.object(plt, 'show'), mock.patch('builtins.print'):
            scree = model.scree_plot(x, y, total_comps=4, cv_method=cv_method)
            plt.close('all')
        for ncomps in range(1, 5):
            smaller = self.new_model(ncomps).fit(x, y)
            smaller.cross_validation(x, y, cv_method=cv_method)
            assert_allclose(scree['R2Y'][ncomps - 1], smaller.modelParameters['R2Y'])
            assert_allclose(scree['Q2Y'][ncomps - 1], smaller.cvParameters['Q2Y'])
            if ncomps <= self.ncomps:
                assert_allclose(model.modelParameters['SSYcomp'][ncomps - 1] / model.modelParameters['SSY'],
                                1 - smaller.modelParameters['R2Y'])
                assert_allclose(model.modelParameters['SSXcomp'][ncomps - 1] / model.modelParameters['SSX'],
                                1 - smaller.modelParameters['R2X'])
                assert_allclose(smaller._scale_y(smaller.predict(x)), model.scores_t[:, :ncomps] @ model._scores_to_y(ncomps),
                                atol=1e-8)
        # Variation of Y predicted through each component, and the VIP calculated with it
        explained = model._explained_ss('y')
        assert_allclose(np.sum(explained), sum_squares(model._scale_y(model.predict(x))))
        assert_allclose(np.mean(model.VIP() ** 2), 1)
        weights = model.weights_w ** 2 / np.sum(model.weights_w ** 2, axis=0)
        assert_allclose(model.VIP(), np.sqrt(x.shape[1] * weights @ explained / np.sum(explained)))

    def test_validation(self):
        model, x, y = self.model, self.x, self.y
        cv_method = KFold(7, shuffle=True, random_state=0)
        model.cross_validation(x, y, cv_method=cv_method, outputdist=True)
        press_y, press_x, ss_y, ss_x = 0, 0, 0, 0
        for train, test in cv_method.split(x):
            fitted = self.new_model().fit(x[train], y[train])
            press_y += sum_squares(fitted._scale_y(y[test]) - fitted._scale_y(fitted.predict(x[test])))
            press_x += sum_squares(fitted._scale_x(x[test]) - fitted._scale_x(fitted.predict(y=y[test])))
            ss_y += sum_squares(fitted._scale_y(y[test]) - fitted._scale_y(y).mean(0))
            ss_x += sum_squares(fitted._scale_x(x[test]) - fitted._scale_x(x).mean(0))
        assert_allclose(model.cvParameters['Q2Y'], 1 - press_y / ss_y)
        assert_allclose(model.cvParameters['Q2X'], 1 - press_x / ss_x)
        self.assertGreater(model.cvParameters['Q2Y'], 0.1)
        self.assertGreater(model.cvParameters['Q2X'], 0.1)
        self.assertEqual(model.cvParameters['Mean_Rotations_cs'].shape, model.rotations_cs.shape)
        np.random.seed(0)
        null, pvalues = model.permutation_test(x, y, nperms=10, cv_method=cv_method)
        assert_allclose(pvalues['Q2Y'], 1 / 11)
        self.assertEqual(null['Q2Y'].shape, (10,))
        with mock.patch.object(plt, 'show'), mock.patch('builtins.print'):
            result = model.double_cross_validation(x, y, total_comps=3, repeats=1, plot=False)
        self.assertIn('Suggested_ncomps', result)

    def test_diagnostics_and_plots(self):
        model, x, y = self.model, self.x, self.y
        self.assertEqual(model.dmodx(x).shape, (len(x),))
        self.assertEqual(model.hotelling_T2().shape, (2,))
        assert_allclose(np.sum(model.leverages()), self.ncomps + 1)
        model.cross_validation(x, y)
        with mock.patch.object(plt, 'show'):
            model.plot_scores()
            model.plot_scores(held_out=True)
            model.plot_loadings()
            model.plot_loadings(parameter='VIP', kind='bar', cross_val=True)
            model.plot_explained_variance()
            model.plot_cv_metrics()
            model.plot_dmodx(x)
            plt.close('all')

    def test_settings(self):
        model, x, y = self.model, self.x, self.y
        self.assertTrue(is_regressor(model))
        self.assertIsInstance(model.pls_algorithm, PLSCanonical)
        copied = clone(model)
        self.assertIsInstance(copied, ChemometricsPLSCanonical)
        self.assertFalse(copied._isfitted)
        self.assertEqual(set(copied.get_params(deep=False)), {'ncomps', 'xscaler', 'yscaler'})
        assert_allclose(copied.fit(x, y).scores_t, model.scores_t)
        copied.ncomps = 2
        self.assertFalse(copied._isfitted)
        assert_allclose(copied.fit(x, y).scores_t, model.scores_t[:, :2], atol=1e-6)
        # Not more components than variables in either block
        with self.assertRaises(ValueError):
            self.new_model(2).fit(x, y[:, 0])
        # With a single Y and component, the same as the PLS regression
        single, regression = ChemometricsPLSCanonical(1).fit(x, y[:, 0]), ChemometricsPLS(1).fit(x, y[:, 0])
        assert_allclose(single.predict(x), regression.predict(x))
        assert_allclose(single.modelParameters['R2X'], regression.modelParameters['R2X'])
        with self.assertRaises(TypeError):
            ChemometricsPLSCanonical(2, xscaler='other')
        with self.assertRaises(TypeError):
            ChemometricsPLS(2, pls_algorithm=PLSCanonical)
        # DataFrames
        frame_x, frame_y = pds.DataFrame(x), pds.DataFrame(y, columns=['y{0}'.format(idx) for idx in range(y.shape[1])])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            from_frames = self.new_model().fit(frame_x, frame_y)
        assert_allclose(from_frames.scores_t, model.scores_t)
        assert_allclose(np.asarray(from_frames.predict(frame_x)), model.predict(x))


if __name__ == '__main__':
    unittest.main()
