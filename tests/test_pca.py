import unittest
from unittest import mock
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pds
import numpy as np
from numpy.testing import assert_allclose
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut, LeaveOneOut,
                                     RepeatedKFold, ShuffleSplit)
from pyChemometrics import ChemometricsGLog, ChemometricsPCA, ChemometricsRobustScaler, ChemometricsScaler
from pyChemometrics.utils._splits import FixedSplits


"""
Suite of tests to assess coherence and functionality of the PCA object.

"""


def assert_components_allclose(actual, expected, loadings, expected_loadings):
    """
    Compare values with one row per component, ignoring the sign of the components. This is arbitrary, and the
    convention used changed in scikit-learn 1.5. The loadings set the sign, so scores must be consistent with them.
    """
    signs = np.sign(np.sum(loadings * expected_loadings, axis=1))
    assert_allclose(actual * signs[:, np.newaxis], expected)


class TestPCA(unittest.TestCase):
    """

    Verify outputs of the ChemometricsPCA object

    """

    def setUp(self):
        """

        :return:
        """
        try:
            # Generate a fake classification dataset
            t_dset = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/classification_twoclass.csv'))
            self.xmat = t_dset.iloc[:, 1::].values

        except (IOError, OSError, FileNotFoundError) as ioerr:
            import tests.gen_synthetic_datasets
            #os.system('python gen_synthetic_datasets.py')
            t_dset = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/classification_twoclass.csv'))
            self.xmat = t_dset.iloc[:, 1::].values

        self.expected_modelParameters = {'R2X': 0.12913056143673818,
                                          'S0': 0.9803124001345157,
                                         'VarExp': np.array([9.44045066, 8.79710591, 8.11561924]),
                                          'VarExpRatio': np.array([0.04625821, 0.04310582, 0.03976653])}
        self.expected_cvParameters = {'Q2X': -0.051123490235851055, 'Mean_VarExp_Test': -0.0090083829247783621,
                                      'Stdev_VarExp_Test': 0.0037778709253728452,
                                      'Mean_VarExpRatio_Training': np.array([0.05108043,  0.04669199,  0.04380617]),
                                      'Stdev_VarExpRatio_Training': np.array([0.00130025,  0.00094489,  0.00044059])}

        self.expected_scores = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_scores.csv'), delimiter=',')
        self.expected_loadings = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_loadings.csv'), delimiter=',')

        self.expected_scores_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_scores_mc.csv'), delimiter=',')
        self.expected_loadings_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_loadings_mc.csv'), delimiter=',')

        self.expected_scores_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_scores_par.csv'), delimiter=',')
        self.expected_loadings_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_loadings_par.csv'), delimiter=',')

        self.expected_dmodx = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_dmodx.csv'), delimiter=',')
        cvloadings = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/pca_cvloads.csv'), delimiter=',')
        self.expected_cv_meanloadings = cvloadings[0:3, :]
        self.expected_cv_stdevloadings = cvloadings[3::, :]

        self.expected_t2 = np.array([9.18687435, 8.86831934, 8.51789426])
        self.expected_outlier_dmodx = np.array([20, 26])
        self.expected_outlier_t2 = np.array([])
        self.x_scaler = ChemometricsScaler(1)
        self.pcamodel = ChemometricsPCA(ncomps=3, scaler=self.x_scaler)

    def test_fit(self):
        """

        :return:
        """
        self.pcamodel.fit(self.xmat)

        for key, item in self.expected_modelParameters.items():
            assert_allclose(self.pcamodel.modelParameters[key], item, rtol=1e-05)

        assert_components_allclose(self.pcamodel.scores.T, self.expected_scores.T, self.pcamodel.loadings, self.expected_loadings)
        assert_components_allclose(self.pcamodel.loadings, self.expected_loadings, self.pcamodel.loadings, self.expected_loadings)

    def test_transform(self):
        """

        :return:
        """
        self.pcamodel.fit(self.xmat)
        assert_components_allclose(self.pcamodel.transform(self.xmat).T, self.expected_scores.T, self.pcamodel.loadings, self.expected_loadings)

    def test_fit_transform(self):
        """

        :return:
        """
        scores = self.pcamodel.fit_transform(self.xmat)
        assert_components_allclose(scores.T, self.expected_scores.T, self.pcamodel.loadings, self.expected_loadings)

    def test_cv(self):
        """

        :return:
        """
        # Restart the seed and perform cross validation
        np.random.seed(0)
        self.pcamodel.cross_validation(self.xmat, cv_method=KFold(7, shuffle=True))

        assert_allclose(self.pcamodel.cvParameters['Q2X'], self.expected_cvParameters['Q2X'], rtol=1e-5)
        assert_allclose(self.pcamodel.cvParameters['Mean_VarExpRatio_Training'], self.expected_cvParameters['Mean_VarExpRatio_Training'], rtol=1e-5)
        assert_allclose(self.pcamodel.cvParameters['Stdev_VarExpRatio_Training'], self.expected_cvParameters['Stdev_VarExpRatio_Training'], rtol=1e-5)
        assert_allclose(self.pcamodel.cvParameters['Mean_VarExp_Test'], self.expected_cvParameters['Mean_VarExp_Test'], rtol=1e-5)
        assert_allclose(self.pcamodel.cvParameters['Stdev_VarExp_Test'], self.expected_cvParameters['Stdev_VarExp_Test'], rtol=1e-5)

        assert_components_allclose(np.array(self.pcamodel.cvParameters['Mean_Loadings']), self.expected_cv_meanloadings, self.pcamodel.loadings, self.expected_loadings)
        assert_allclose(np.array(self.pcamodel.cvParameters['Stdev_Loadings']), self.expected_cv_stdevloadings)

    def test_hotellingT2(self):
        """

        :return:
        """
        self.pcamodel.fit(self.xmat)
        assert_allclose(self.pcamodel.hotelling_T2(None, 0.05), self.expected_t2, rtol=1e-05)

    def test_dmodx(self):
        """

        :return:
        """
        self.pcamodel.fit(self.xmat)
        assert_allclose(self.pcamodel.dmodx(self.xmat), self.expected_dmodx)

    def test_scalers(self):
        """

        :return:
        """
        x_scaler_par = ChemometricsScaler(1 / 2)
        x_scaler_mc = ChemometricsScaler(0)

        pareto_model = ChemometricsPCA(ncomps=3, scaler=x_scaler_par)
        mc_model = ChemometricsPCA(ncomps=3, scaler=x_scaler_mc)

        pareto_model.fit(self.xmat)
        mc_model.fit(self.xmat)

        assert_components_allclose(pareto_model.loadings, self.expected_loadings_par, pareto_model.loadings, self.expected_loadings_par)
        assert_components_allclose(pareto_model.scores.T, self.expected_scores_par.T, pareto_model.loadings, self.expected_loadings_par)

        assert_components_allclose(mc_model.loadings, self.expected_loadings_mc, mc_model.loadings, self.expected_loadings_mc)
        assert_components_allclose(mc_model.scores.T, self.expected_scores_mc.T, mc_model.loadings, self.expected_loadings_mc)

    def test_outliers(self):
        """

        :return:
        """
        self.pcamodel.fit(self.xmat)
        outliers_t2 = self.pcamodel.outlier(self.xmat)
        outliers_dmodx = self.pcamodel.outlier(self.xmat, measure='DmodX')
        assert_allclose(outliers_t2, self.expected_outlier_t2)
        assert_allclose(outliers_dmodx, self.expected_outlier_dmodx)
        return None

    def test_outlier_invalid(self):
        with self.assertRaisesRegex(ValueError, 'T2 .* or DmodX'):
            self.pcamodel.fit(self.xmat).outlier(self.xmat, measure='dmodx')

    def test_outlier_options(self):
        """
        The Hotelling T2 limit must respect alpha and the selected components.
        """
        self.pcamodel.fit(self.xmat)
        for comps in (None, [0, 1], [2]):
            used = [0, 1, 2] if comps is None else comps
            for alpha in (0.5, 0.05, 0.001):
                radii = self.pcamodel.hotelling_T2(comps=comps, alpha=alpha)
                expected = np.where(((self.pcamodel.scores[:, used] / radii) ** 2).sum(axis=1) > 1)[0]
                assert_allclose(self.pcamodel.outlier(self.xmat, comps=comps, alpha=alpha), expected)
        self.assertGreater(len(self.pcamodel.outlier(self.xmat, alpha=0.5)),
                           len(self.pcamodel.outlier(self.xmat, alpha=0.001)))

    def test_cv_loadings_alignment(self):
        """
        Each CV loading must have the sign closest to its own component in the global model.
        """
        self.pcamodel.fit(self.xmat)
        for seed in range(10):
            self.pcamodel.cross_validation(self.xmat, cv_method=KFold(7, shuffle=True, random_state=seed),
                                           outputdist=True)
            for comp, cv_loads in enumerate(self.pcamodel.cvParameters['CV_Loadings']):
                reference = self.pcamodel.loadings[comp]
                for load in cv_loads:
                    self.assertLessEqual(np.abs(reference - load).sum(), np.abs(reference + load).sum())

    def test_permutation_loadings(self):
        """
        Each component has its own null distribution.
        """
        x = self.xmat[:, :6].copy()
        np.random.seed(0)
        permuted = self.pcamodel.permutationtest_loadings(x, nperms=3)
        self.assertEqual(len(permuted), 3)
        self.assertFalse(np.shares_memory(permuted[0], permuted[1]))
        self.assertFalse(np.allclose(permuted[0], permuted[1]))

    def test_default_scaler_not_shared(self):
        """
        Fitting one model must not change another, nor the scaler supplied by the user.
        """
        first, second = ChemometricsPCA(), ChemometricsPCA()
        first.fit(self.xmat)
        expected = first.transform(self.xmat)
        second.fit(self.xmat * 5 + 3)
        assert_allclose(first.transform(self.xmat), expected)

        scaler = ChemometricsScaler(1)
        first.scaler = scaler
        first.fit(self.xmat)
        self.assertIsNot(first.scaler, scaler)
        self.assertFalse(hasattr(scaler, 'scale_'))

    def test_x_residuals(self):
        """
        Residual matrix in the model scale and in the original scale.
        """
        for scaler in (ChemometricsScaler(1), None):
            model = ChemometricsPCA(ncomps=3, scaler=scaler)
            model.fit(self.xmat)
            residuals = model.x_residuals(self.xmat)
            assert_allclose(residuals, model.scaler.transform(self.xmat) - np.dot(model.scores, model.loadings), atol=1e-10)
            assert_allclose(np.sum(residuals ** 2, axis=1), model._residual_ssx(self.xmat))
            assert_allclose(model.x_residuals(self.xmat, scale=False) + model.inverse_transform(model.scores), self.xmat)

    def test_plots(self):
        """
        All the options of the plotting methods.
        """
        model = self.pcamodel
        model.fit(self.xmat)
        model.cross_validation(self.xmat)
        n = self.xmat.shape[0]
        labels = np.arange(n) % 3
        for comps in ([0, 1], [2, 0], [1], np.array([0, 1])):
            for color in (None, labels, labels.astype(float), np.array(['a', 'b', 'c'])[labels], np.linspace(0, 5, n)):
                model.plot_scores(comps=comps, color=color)
                collections = plt.gcf().axes[0].collections
                expected = model.scores[:, comps] if len(comps) == 2 else np.c_[np.arange(n), model.scores[:, comps[0]]]
                if color is not None and np.unique(color).size == 3:
                    for idx in range(3):
                        assert_allclose(collections[idx].get_offsets(), expected[labels == idx])
                    self.assertEqual(len({tuple(points.get_facecolor()[0]) for points in collections[:3]}), 3)
                else:
                    assert_allclose(collections[0].get_offsets(), expected)
                    if color is not None:
                        assert_allclose(collections[0].get_array(), color)
                plt.close('all')
        for comps in ([0, 1, 2], [0, 3]):
            with self.assertRaises(ValueError):
                model.plot_scores(comps=comps)

        for options in ({}, {'cross_val': True}, {'cross_val': True, 'bar': True}, {'bar': True, 'component': 3}):
            model.plot_model_parameters(**options)
        model.plot_dmodx(self.xmat, alpha=0.5)
        model.plot_leverages()
        for total_comps in (1, 2, 3):
            model.scree_plot(self.xmat, total_comps=total_comps)
        self.assertEqual(model.repeated_cv(self.xmat, total_comps=2, repeats=2).shape, (2, 2))
        plt.close('all')


class TestPCAStatistics(unittest.TestCase):
    """

    Check the statistics with simulated data, where the correct answer is known.

    """

    def simulate(self, n, p, seed=0, ncomps=2, noise=1.):
        # The loadings are always the same for each p
        loadings = np.random.default_rng(p).standard_normal((ncomps, p))
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, ncomps)) @ loadings + noise * rng.standard_normal((n, p))

    def test_t2_false_positives(self):
        for alpha in (0.05, 0.2):
            rate = []
            for seed in range(400):
                x = np.random.default_rng(seed).standard_normal((110, 2))
                model = ChemometricsPCA(ncomps=2, scaler=None).fit(x[:10])
                rate.append(len(model.outlier(x[10:], alpha=alpha)) / 100)
            assert_allclose(np.mean(rate), alpha, rtol=0.15)

    def test_dmodx_false_positives(self):
        rate = []
        for seed in range(20):
            x = self.simulate(2500, 20, seed)
            model = ChemometricsPCA(ncomps=2, scaler=None).fit(x[:500])
            rate.append(len(model.outlier(x[500:], measure='DmodX')) / 2000)
            # The limit depends on the samples in the model, not in the new data
            assert_allclose(model._dmodx_fcrit(x[:3]), model._dmodx_fcrit(x))
        assert_allclose(np.mean(rate), 0.05, atol=0.01)

    def test_press(self):
        """ The closed form solution against removing the variables one by one """
        x = self.simulate(60, 12)
        model = ChemometricsPCA(ncomps=3).fit(x[:40])
        test = model._scale_x(x[40:])
        press = 0
        for var in range(12):
            loadings = np.delete(model.loadings, var, axis=1)
            predicted = np.delete(test, var, axis=1) @ np.linalg.pinv(loadings) @ model.loadings[:, var]
            press += np.sum((test[:, var] - predicted) ** 2)
        assert_allclose(np.sum(model._press_impute_erfk(test)), press)

    def test_q2_all_components(self):
        """ Nothing can be predicted when each variable is modelled on its own """
        x = self.simulate(40, 4)
        model = ChemometricsPCA(ncomps=4)
        model.cross_validation(x, cv_method=KFold(5))
        # Slightly below 0, as the mean is the one from the training set
        self.assertTrue(-0.2 < model.cvParameters['Q2X'] <= 0)

    def test_q2_cv_methods(self):
        """ Q2X can't depend on how many times each sample is tested """
        model = ChemometricsPCA(ncomps=2).fit(self.simulate(80, 20))
        q2 = []
        for cv_method in (KFold(7, shuffle=True, random_state=0), LeaveOneOut(),
                          ShuffleSplit(30, test_size=0.2, random_state=0),
                          ShuffleSplit(300, test_size=0.05, random_state=0),
                          RepeatedKFold(n_splits=7, n_repeats=3, random_state=0)):
            model.cross_validation(self.simulate(80, 20), cv_method=cv_method)
            q2.append(model.cvParameters['Q2X'])
        assert_allclose(q2, q2[0], atol=0.03)
        for cv_method in (5, 'kfold'):
            with self.assertRaises(TypeError):
                model.cross_validation(self.simulate(80, 20), cv_method=cv_method)

    def test_q2_same_units(self):
        """ PRESS and the total sum of squares have the scale of the same training set """
        x = self.simulate(60, 20)
        x[0, 0] = 60
        press = total = 0
        for train, test in LeaveOneOut().split(x):
            mean, sd = x[train].mean(axis=0), x[train].std(axis=0)
            loadings = np.linalg.svd((x[train] - mean) / sd, full_matrices=False)[2][:2]
            scaled = (x[test] - mean) / sd
            residuals = (scaled - scaled @ loadings.T @ loadings) / (1 - np.sum(loadings ** 2, axis=0))
            press, total = press + np.sum(residuals ** 2), total + np.sum(((x[test] - x.mean(axis=0)) / sd) ** 2)
        model = ChemometricsPCA(ncomps=2)
        model.cross_validation(x, cv_method=LeaveOneOut())
        assert_allclose(model.cvParameters['Q2X'], 1 - press / total)

    def test_number_of_components(self):
        x = self.simulate(80, 20, ncomps=3)
        noise = np.random.default_rng(0).standard_normal((80, 20))
        model = ChemometricsPCA(ncomps=1)
        model._screecv_optimize_ncomps(x, total_comps=6)
        self.assertEqual(np.argmax(model.cvParameters['Q2X_Scree']) + 1, 3)
        bicv = [ChemometricsPCA(ncomps=n).fit(x)._bicross_validation(x) for n in (1, 2, 3)]
        self.assertTrue(bicv[0] < bicv[1] < bicv[2])
        for data, expected in ((x, 3), (noise, 1)):
            result = model._screecv_optimize_ncomps(data, total_comps=6, stopping_condition=0.05)
            self.assertEqual(result['Scree_n_components'], expected)
        self.assertLess(ChemometricsPCA(ncomps=2).fit(noise)._bicross_validation(noise), 0)

    def test_bicv_no_leak(self):
        """ The held out samples don't take part in the scaling """
        x = self.simulate(40, 10)
        np.random.seed(0)
        rows = list(KFold(n_splits=4, shuffle=True).split(x))
        columns = list(KFold(n_splits=3, shuffle=True).split(x.T))
        press = total = 0
        for a, b in rows:
            scaled = (x - x[a].mean(axis=0)) / x[a].std(axis=0)
            for c, d in columns:
                u, s, v = np.linalg.svd(scaled[np.ix_(a, c)], full_matrices=False)
                inverse = v[:2].T @ np.diag(1 / s[:2]) @ u[:, :2].T
                predicted = scaled[np.ix_(b, c)] @ inverse @ scaled[np.ix_(a, d)]
                press += np.sum((scaled[np.ix_(b, d)] - predicted) ** 2)
                total += np.sum(scaled[np.ix_(b, d)] ** 2)
        np.random.seed(0)
        assert_allclose(ChemometricsPCA(ncomps=2).fit(x)._bicross_validation(x, 4, 3), 1 - press / total)
        # More components than the rank of the data
        x = self.simulate(40, 10, noise=0)
        assert_allclose(ChemometricsPCA(ncomps=5).fit(x)._bicross_validation(x), 1)

    def test_permutation_components(self):
        x = self.simulate(60, 20)
        model = ChemometricsPCA(ncomps=2).fit(x)
        original = x.copy()
        np.random.seed(0)
        permuted = np.array(model.permutationtest_components(x, nperms=20))
        assert_allclose(x, original)
        self.assertEqual(len(np.unique(permuted[:, 0])), 20)
        self.assertTrue(np.all(permuted < model.modelParameters['VarExpRatio']))

    def test_permutation_loadings_sign(self):
        """ The sign of every permuted model is aligned, whatever the algorithm returns """
        class RandomSign(PCA):
            def fit(self, X, y=None):
                super().fit(X)
                self.components_ = self.components_ * np.random.choice([-1, 1], (self.n_components, 1))
                return self

        x = self.simulate(60, 6)
        results = []
        for algorithm in (PCA, RandomSign):
            np.random.seed(0)
            model = ChemometricsPCA(ncomps=1, pca_algorithm=PCA).fit(x)
            model.pca_algorithm = algorithm(n_components=1)
            # Draw the same permutations in both
            state, shuffle = np.random.RandomState(0), np.random.shuffle
            np.random.shuffle = state.shuffle
            try:
                results.append(model.permutationtest_loadings(x, nperms=5)[0])
            finally:
                np.random.shuffle = shuffle
        assert_allclose(results[0], results[1], atol=1e-8)

    def test_exact_solver(self):
        x = self.simulate(60, 1200)
        first, second = [ChemometricsPCA(ncomps=8).fit(x) for _ in range(2)]
        assert_allclose(first.loadings, second.loadings)
        exact = np.linalg.svd(first._scale_x(x), full_matrices=False)[2][:8]
        assert_allclose(np.abs(np.sum(exact * first.loadings, axis=1)), 1)
        self.assertEqual(ChemometricsPCA(svd_solver='randomized').pca_algorithm.svd_solver, 'randomized')

    def test_settings_unfit(self):
        x = self.simulate(40, 10)
        for change in ({'ncomps': 1}, {'scaler': None}):
            model = ChemometricsPCA(ncomps=2).fit(x)
            model.set_params(**change)
            with self.assertRaisesRegex(AttributeError, 'not fitted'):
                model.hotelling_T2()

    def test_leverages(self):
        model = ChemometricsPCA(ncomps=2).fit(self.simulate(40, 10))
        t = model.scores
        # Diagonal of the hat matrix of a regression with an intercept
        t = np.column_stack([np.ones(40), t])
        assert_allclose(model.leverages(), np.diag(t @ np.linalg.inv(t.T @ t) @ t.T))
        assert_allclose(np.mean(model.leverages()), 3 / 40)
        # There is no mean in this one
        model = ChemometricsPCA(ncomps=2, pca_algorithm=TruncatedSVD).fit(self.simulate(40, 10))
        assert_allclose(np.sum(model.leverages()), 2)

    def test_jackknife_errors(self):
        """ The standard errors are close to the variation between independent datasets, for any CV method """
        methods = (KFold(7, shuffle=True, random_state=0), LeaveOneOut(),
                   ShuffleSplit(40, test_size=0.2, random_state=0),
                   RepeatedKFold(n_splits=7, n_repeats=4, random_state=0))
        values, errors = [], []
        reference = np.linalg.svd(np.random.default_rng(10).standard_normal((1, 10)))[2][0]
        for seed in range(80):
            x = self.simulate(50, 10, seed, ncomps=1)
            model = ChemometricsPCA(ncomps=1, scaler=None).fit(x)
            values.append(model.loadings[0] * np.sign(model.loadings[0] @ reference))
            errors.append([])
            for cv_method in methods:
                model.cross_validation(x, cv_method=cv_method, outputdist=True)
                errors[-1].append(model.cvParameters['Stdev_Loadings'][0])
                if cv_method is methods[0]:
                    deviations = model.cvParameters['CV_Loadings'][0] - model.loadings[0]
                    assert_allclose(errors[-1][0], np.sqrt(6 / 7 * np.sum(deviations ** 2, axis=0)))
        assert_allclose(np.mean(errors, axis=(0, 2)), np.mean(np.std(values, axis=0)), rtol=0.15)

    def test_dmodx_training_correction(self):
        x = self.simulate(50, 30, seed=1)
        new = self.simulate(40, 30, seed=2)
        for scaler in (None, ChemometricsScaler(1)):
            model = ChemometricsPCA(ncomps=2, scaler=scaler).fit(x)
            assert_allclose(np.mean(model.dmodx(x) ** 2), 1)
            uncorrected = np.sqrt(model._residual_ssx(new) / 28) / model.modelParameters['S0']
            assert_allclose(model.dmodx(new), uncorrected)
            # Any mixture of samples
            mixed = np.vstack([new[:5], x[10:20], new[5:8], x[:1]])
            assert_allclose(model.dmodx(mixed), np.concatenate([model.dmodx(new)[:5], model.dmodx(x)[10:20],
                                                                model.dmodx(new)[5:8], model.dmodx(x)[:1]]))
            assert_allclose(model.dmodx(x[3:4]), model.dmodx(x)[3:4])
        # The expected proportion of training samples above the limit
        rate = []
        for seed in range(100):
            x = self.simulate(50, 50, seed)
            rate.append(len(ChemometricsPCA(ncomps=2, scaler=None).fit(x).outlier(x, measure='DmodX')) / 50)
        assert_allclose(np.mean(rate), 0.05, atol=0.015)

    def test_explained_per_variable(self):
        x = self.simulate(60, 20) * np.geomspace(1, 10, 20)
        # Not related to the others
        x[:, 3] = np.random.default_rng(5).standard_normal(60)
        for scaler in (None, ChemometricsScaler(0.5), ChemometricsScaler(1)):
            model = ChemometricsPCA(ncomps=2, scaler=scaler).fit(x)
            scaled = model._scale_x(x)
            residuals = scaled - model.scores @ model.loadings
            r2 = model.modelParameters['R2VX']
            assert_allclose(r2, 1 - np.sum(residuals ** 2, axis=0) / np.sum(scaled ** 2, axis=0))
            # R2X is the mean, weighted by the variance of each variable
            assert_allclose(np.average(r2, weights=np.var(scaled, axis=0)), model.modelParameters['R2X'])
            for press_impute in (True, False):
                model.cross_validation(x, cv_method=KFold(5), press_impute=press_impute)
                press, total = np.zeros(20), np.zeros(20)
                for train, test in KFold(5).split(x):
                    fold = ChemometricsPCA(ncomps=2, scaler=scaler).fit(x[train])
                    test_scaled = fold._scale_x(x[test])
                    error = test_scaled - test_scaled @ fold.loadings.T @ fold.loadings
                    if press_impute:
                        error = error / (1 - np.sum(fold.loadings ** 2, axis=0))
                    press += np.sum(error ** 2, axis=0)
                    total += np.sum((test_scaled - np.mean(fold._scale_x(x), axis=0)) ** 2, axis=0)
                q2 = model.cvParameters['Q2VX']
                assert_allclose(q2, 1 - press / total)
                assert_allclose(np.average(q2, weights=total), model.cvParameters['Q2X'])
                if press_impute:
                    self.assertLess(q2[3], 0.05)

    def test_explained_constant_variable(self):
        x = np.column_stack([self.simulate(60, 20), np.full(60, 0.1)])
        model = ChemometricsPCA(ncomps=2).fit(x)
        model.cross_validation(x, cv_method=KFold(5))
        for values in (model.modelParameters['R2VX'], model.cvParameters['Q2VX']):
            self.assertEqual(list(np.flatnonzero(np.isnan(values))), [20])
        self.assertTrue(np.isfinite(model.cvParameters['Q2X']))

    def test_goodness_by_ncomps(self):
        """ The single fit for all the numbers of components gives the same as fitting each of them """
        x = self.simulate(40, 15, ncomps=3)
        splits = FixedSplits(KFold(5), x)
        for settings, nested in (({}, True), ({'scaler': None}, True), ({'scaler': ChemometricsRobustScaler()}, True),
                                 ({'scaler': ChemometricsGLog(lam=1.)}, True), ({'svd_solver': 'arpack'}, True),
                                 ({'svd_solver': 'covariance_eigh'}, True), ({'whiten': True}, False),
                                 ({'svd_solver': 'randomized', 'random_state': 0}, False),
                                 ({'pca_algorithm': TruncatedSVD, 'algorithm': 'arpack'}, False)):
            model = ChemometricsPCA(ncomps=2, **settings)
            # All the components, except for ARPACK which can't calculate the last one
            total = 14 if 'arpack' in settings.values() else 15
            self.assertEqual(model._has_nested_components(x, total, splits), nested)
            result = list(model._goodness_by_ncomps(x, total, splits))
            for ncomps, (r2, q2) in enumerate(result, 1):
                single = ChemometricsPCA(ncomps=ncomps, **settings).fit(x)
                single.cross_validation(x, cv_method=splits)
                assert_allclose([r2, q2], [single.modelParameters['R2X'], single.cvParameters['Q2X']], atol=1e-9)
            self.assertEqual(ncomps, total)

    def test_too_many_components(self):
        x = self.simulate(40, 5)
        model = ChemometricsPCA(ncomps=2).fit(x)
        # Only a problem when these are reached
        result = model._screecv_optimize_ncomps(x, total_comps=10, cv_method=KFold(5), stopping_condition=0.05)
        self.assertLess(result['Scree_n_components'], 5)
        with self.assertRaises(ValueError):
            model._screecv_optimize_ncomps(x, total_comps=10, cv_method=KFold(5))

    def test_cv_number_of_fits(self):
        """ One fit per round and another for the whole data, also when choosing the number of components """
        x = self.simulate(40, 20)
        model = ChemometricsPCA(ncomps=2).fit(x)
        with mock.patch.object(PCA, 'fit', autospec=True, side_effect=PCA.fit) as fit:
            model.cross_validation(x, cv_method=KFold(5))
        self.assertEqual(fit.call_count, 6)
        with mock.patch.object(PCA, 'fit', autospec=True, side_effect=PCA.fit) as fit:
            model._screecv_optimize_ncomps(x, total_comps=6, cv_method=KFold(5))
        self.assertEqual(fit.call_count, 6)

    def test_cv_results_replaced(self):
        x, other = self.simulate(60, 20, seed=0), self.simulate(60, 20, seed=1)
        model = ChemometricsPCA(ncomps=2).fit(x)
        model.cross_validation(x, cv_method=KFold(7), outputdist=True, bicv=True)
        previous = model.cvParameters
        # A failed cross-validation doesn't change the results
        with self.assertRaises(ValueError):
            model.cross_validation(x, groups=np.zeros(60))
        self.assertIs(model.cvParameters, previous)
        model.cross_validation(x, cv_method=KFold(4))
        self.assertFalse({'CV_Loadings', 'CV_VarExp_Test', 'CV_VarExpRatio_Training', 'Q2X_BCV'}
                         & set(model.cvParameters))
        for fit in (model.fit, model.fit_transform):
            model.cross_validation(x)
            fit(other)
            self.assertIsNone(model.cvParameters)

    def test_cv_other_data(self):
        """ The results only depend on the data being cross-validated, and the model doesn't change """
        x, other = self.simulate(60, 20, seed=0), self.simulate(40, 20, seed=1) * 3
        for scaler in (None, ChemometricsScaler(1)):
            expected = ChemometricsPCA(ncomps=2, scaler=scaler).fit(other)
            expected.cross_validation(other, cv_method=KFold(5), outputdist=True)
            model = ChemometricsPCA(ncomps=2, scaler=scaler).fit(x)
            scores, loadings, projected = model.scores.copy(), model.loadings.copy(), model.transform(other)
            model.cross_validation(other, cv_method=KFold(5), outputdist=True)
            self.assertEqual(set(model.cvParameters), set(expected.cvParameters))
            for name, value in expected.cvParameters.items():
                if name == 'Rounds':
                    for metric, parts in value.items():
                        for part, rounds in parts.items():
                            assert_allclose(model.cvParameters[name][metric][part], rounds, err_msg=metric)
                else:
                    assert_allclose(model.cvParameters[name], value, err_msg=name)
            assert_allclose(model.scores, scores)
            assert_allclose(model.loadings, loadings)
            assert_allclose(model.transform(other), projected)

    def simulate_replicates(self, subjects=20, replicates=3, seed=0):
        groups = np.repeat(np.arange(subjects), replicates)
        noise = 0.3 * np.random.default_rng(seed + 1).standard_normal((len(groups), 30))
        order = np.random.default_rng(seed).permutation(len(groups))
        return (self.simulate(subjects, 30, seed, noise=1.5)[groups] + noise)[order], groups[order]

    def test_cv_groups(self):
        x, groups = self.simulate_replicates()
        model = ChemometricsPCA(ncomps=5, scaler=ChemometricsScaler(1)).fit(x)
        model.cross_validation(x, cv_method=GroupKFold(5), groups=groups)
        grouped = model.cvParameters['Q2X']
        # The same as providing the splits, with any type of label
        model.cross_validation(x, cv_method=PredefinedSplits(GroupKFold(5).split(x, groups=groups)))
        assert_allclose(model.cvParameters['Q2X'], grouped)
        names = np.array(['subject {0}'.format(group) for group in groups])
        mixed = [int(group) if group < 5 else name for group, name in zip(groups, names)]
        for labels in (names, list(names), mixed, pds.Series(names), pds.Series(names, dtype='category')):
            model.cross_validation(x, cv_method=LeaveOneGroupOut(), groups=labels, outputdist=True)
            self.assertEqual(len(model.cvParameters['CV_VarExp_Test']), 20)
        model.cross_validation(x, cv_method=GroupShuffleSplit(5, random_state=0), groups=groups)
        # Replicates in both sets are too optimistic, including in the bi-cross-validation
        np.random.seed(0)
        model.cross_validation(x, bicv=True)
        separated = dict(model.cvParameters)
        model.cross_validation(x, bicv=True, groups=groups)
        for q2 in ('Q2X', 'Q2X_BCV'):
            self.assertGreater(separated[q2], model.cvParameters[q2] + 0.1)

    def test_cv_groups_default(self):
        x, groups = self.simulate_replicates()
        splits = FixedSplits(None, x, groups).splits
        self.assertEqual(len(splits), 7)
        for training, test in splits:
            self.assertFalse(set(groups[training]) & set(groups[test]))
        # Less groups than folds
        x, groups = self.simulate_replicates(subjects=4, replicates=6)
        self.assertEqual(len(FixedSplits(None, x, groups).splits), 4)
        ChemometricsPCA(ncomps=1).fit(x).cross_validation(x, groups=groups, bicv=True)

    def test_cv_groups_invalid(self):
        x, groups = self.simulate_replicates()
        model = ChemometricsPCA(ncomps=2).fit(x)
        for cv_method in (KFold(5, shuffle=True, random_state=0), LeaveOneOut(), ShuffleSplit(3, random_state=0)):
            with self.assertRaisesRegex(ValueError, 'same group'):
                model.cross_validation(x, cv_method=cv_method, groups=groups)
        missing = [None] + list(groups[1:])
        for invalid, message in ((groups[:-1], 'one value per sample'), (np.zeros(60), 'At least 2'),
                                 (missing, 'missing'), (np.array(missing, dtype=float), 'missing'),
                                 (pds.Series(missing, dtype='Int64'), 'missing')):
            with self.assertRaisesRegex(ValueError, message):
                model.cross_validation(x, groups=invalid)
        self.assertIsNone(model.cvParameters)
        # Rows in a different order
        data = pds.DataFrame(x)
        with self.assertWarnsRegex(UserWarning, 'groups.loc'):
            model.cross_validation(data, groups=pds.Series(groups)[::-1])

    def test_groups_number_of_components(self):
        x, groups = self.simulate_replicates()
        model = ChemometricsPCA(ncomps=2).fit(x)
        model.cross_validation(x, cv_method=GroupKFold(5), groups=groups)
        result = model._screecv_optimize_ncomps(x, total_comps=3, cv_method=GroupKFold(5), groups=groups)
        assert_allclose(result['Q2X_Scree'][1], model.cvParameters['Q2X'])
        model.scree_plot(x, total_comps=3, groups=groups)
        q2x = model.repeated_cv(x, total_comps=2, repeats=3, groups=groups)
        # Different splits in each repeat
        self.assertEqual(len(np.unique(q2x[0])), 3)
        plt.close('all')


class PredefinedSplits:
    """

    Minimal cross-validation object, without support for groups.

    """

    def __init__(self, splits):
        self.splits = list(splits)

    def split(self, x):
        return iter(self.splits)

    def get_n_splits(self):
        return len(self.splits)


if __name__ == '__main__':
    unittest.main()
