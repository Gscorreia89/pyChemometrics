import sys
import unittest
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import metrics
from sklearn.model_selection import KFold, LeaveOneOut, RepeatedStratifiedKFold, ShuffleSplit

from pyChemometrics import (ChemometricsGLog, ChemometricsPCA, ChemometricsPLS, ChemometricsPLS_LDA, ChemometricsPLS_Logistic,
                            ChemometricsPLSDA, ChemometricsScaler)
from pyChemometrics.utils._plot_data import hotelling_limit, split_at_gaps


class TestPlots(unittest.TestCase):
    """

    The values in the plots are compared with separate calculations, in the static and interactive versions.

    """

    def setUp(self):
        rng = np.random.default_rng(0)
        self.n, self.p = 60, 30
        latent = rng.normal(size=(self.n, 3))
        self.x = latent @ rng.normal(size=(3, self.p)) * np.arange(1, self.p + 1) + rng.normal(size=(self.n, self.p)) * 5
        self.y = latent[:, :2] @ np.array([[1, 0.5], [0, 1]]) + rng.normal(size=(self.n, 2)) * 0.3
        self.classes = np.array(['a', 'b', 'c'])[np.argsort(np.argsort(latent[:, 0])) * 3 // self.n]
        self.cv = KFold(5, shuffle=True, random_state=0)

    def tearDown(self):
        plt.close('all')

    def models(self):
        scaler = ChemometricsScaler(1)
        yield ChemometricsPCA(3, scaler=scaler), None
        yield ChemometricsPLS(3, xscaler=scaler), self.y
        yield ChemometricsPLS(3, xscaler=scaler), self.y[:, 0]
        for model in (ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA):
            yield model(3, xscaler=scaler), self.classes
            yield model(3, xscaler=scaler), self.classes == 'a'

    def fitted(self, cross_validation=True):
        for model, y in self.models():
            with self.subTest(model=type(model).__name__, y=None if y is None else y.shape):
                model.fit(self.x, y)
                if cross_validation:
                    model.cross_validation(self.x, *([] if y is None else [y]), cv_method=self.cv)
                yield model, y

    def test_hotelling_limit(self):
        rng = np.random.default_rng(1)
        for model, _ in self.fitted(cross_validation=False):
            scores = model.scores if isinstance(model, ChemometricsPCA) else model.scores_t
            # The same as the method of the models, because the T scores are not correlated
            _, outline = hotelling_limit(scores[:, [0, 2]], 0.1)
            assert_allclose(outline.max(axis=0), model.hotelling_T2([0, 2], alpha=0.1), rtol=1e-3)
            _, limits = hotelling_limit(scores[:, [1]], 0.1)
            assert_allclose(limits, model.hotelling_T2([1], alpha=0.1) * [-1, 1])
        # With correlated scores, the proportion of new samples outside is still alpha
        mixing = np.array([[1, 0.9], [0, 0.3]])
        for k in (1, 2):
            outside = []
            for _ in range(400):
                is_outside, outline = hotelling_limit((rng.normal(size=(20, 2)) @ mixing)[:, :k], 0.1)
                outside.append(is_outside((rng.normal(size=(50, 2)) @ mixing)[:, :k]).mean())
            self.assertAlmostEqual(np.mean(outside), 0.1, delta=0.015)
        center = outline.mean(axis=0)
        self.assertFalse(is_outside(center + 0.999 * (outline - center)).any())
        self.assertTrue(is_outside(center + 1.01 * (outline - center)).all())

    def test_scores(self):
        names = np.array(['s{0}'.format(idx) for idx in range(self.n)])
        for model, y in self.fitted():
            sets = [({}, model.scores)] if y is None else [({}, model.scores_t), (
                {'held_out': True}, model.cvParameters['Held_Out_Scores_t'])]
            if y is not None:
                sets.append(({'scores': 'u'}, model.scores_u))
            for options, scores in sets:
                for comps in ([0, 1], [2, 0], 1):
                    expected = scores[:, comps] if np.ndim(comps) else np.c_[np.arange(self.n), scores[:, comps]]
                    ax = model.plot_scores(comps, alpha=0.4, labels=names, **options)
                    assert_allclose(ax.collections[0].get_offsets(), expected)
                    figure = model.plot_scores(comps, alpha=0.4, labels=names, interactive=True, **options)
                    points = next(trace for trace in figure.data if trace.text is not None)
                    assert_allclose(np.c_[points.x, points.y], expected)
                    assert_array_equal(points.text, names)
                    # The samples outside of the limit, with their names
                    outside = ax.collections[1].get_offsets()
                    self.assertGreater(len(outside), 0)
                    assert_array_equal([text.get_text() for text in ax.texts],
                                       [names[np.argmin(np.abs(expected - point).sum(axis=1))] for point in outside])
                    plt.close('all')

    def test_color(self):
        model = ChemometricsPCA(2).fit(self.x)
        many_classes = np.array(['class {0:02d}'.format(idx) for idx in range(20)])[np.arange(self.n) % 20]
        for color, n_classes in ((self.classes, 3), (self.classes == 'a', 2), (np.arange(self.n) % 4, 4),
                                 (np.arange(self.n) % 4 * 1., 4), (many_classes, 20), (pd.Series(self.classes), 3),
                                 (np.arange(self.n), None), (self.y[:, 0], None)):
            ax = model.plot_scores(color=color, color_label='Name')
            figure = model.plot_scores(color=color, color_label='Name', interactive=True)
            if n_classes is None:
                self.assertIsNone(ax.get_legend())
                assert_allclose(ax.collections[0].get_array(), color)
            else:
                handles, labels = ax.get_legend_handles_labels()
                assert_array_equal(labels, np.unique(color).astype(str))
                # No two classes look the same
                styles = {(tuple(h.get_facecolor()[0]), h.get_paths()[0].vertices.tobytes()) for h in handles}
                self.assertEqual(len(styles), n_classes)
                traces = [trace for trace in figure.data if trace.text is not None]
                self.assertEqual(len({(trace.marker.color, trace.marker.symbol) for trace in traces}), n_classes)
                self.assertEqual(sum(len(trace.x) for trace in traces), self.n)
            plt.close('all')
        with self.assertRaisesRegex(ValueError, 'color has 10 values'):
            model.plot_scores(color=np.arange(10))
        with self.assertRaisesRegex(ValueError, '10 labels'):
            model.plot_scores(labels=np.arange(10))

    def test_inner_relation(self):
        model = ChemometricsPLS(3).fit(self.x, self.y)
        ax = model.plot_scores(1, scores='tu')
        assert_allclose(ax.collections[0].get_offsets(), np.c_[model.scores_t[:, 1], model.scores_u[:, 1]])
        slope = np.polyfit(model.scores_t[:, 1], model.scores_u[:, 1], 1)[0]
        x, y = ax.lines[0].get_data()
        assert_allclose(y, slope * x)
        with self.assertRaises(ValueError):
            model.plot_scores([0, 1], scores='tu')
        # With a single Y, u1 is proportional to it and u2 to its residuals
        y = self.y[:, 0] - self.y[:, 0].mean()
        model.fit(self.x, self.y[:, 0])
        residuals = y - model.scores_t[:, 0] * model.loadings_q[0, 0]
        u = model.plot_scores(scores='u').collections[0].get_offsets()
        assert_allclose(np.abs(np.corrcoef(u.T, [y, residuals])[[0, 1], [2, 3]]), 1)
        with self.assertRaisesRegex(ValueError, 'proportional'):
            hotelling_limit(np.c_[y, 2 * y])

    def test_held_out_scores(self):
        """
        The held-out scores don't separate random classes, unlike the ones from the fitted model.
        """
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(40, 500)), np.arange(40) % 2
        model = ChemometricsPLSDA(2, xscaler=ChemometricsScaler(1)).fit(x, y)
        model.cross_validation(x, y, cv_method=RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0), outputdist=True)

        def separation(scores):
            return abs(scores[y == 1, 0].mean() - scores[y == 0, 0].mean()) / scores[:, 0].std()

        held_out = model.cvParameters['Held_Out_Scores_t']
        self.assertGreater(separation(model.scores_t), 1.5)
        self.assertLess(separation(held_out), 0.8)
        pairs = [pair for cv_round in model.cvParameters['PLS']['CV_TestScores_t'] for pair in cv_round]
        for sample in (0, 17):
            assert_allclose(held_out[sample], np.mean([scores for idx, scores in pairs if idx == sample], axis=0))
        # Samples which were never in a test set have no score
        model.cross_validation(x, y, cv_method=ShuffleSplit(2, test_size=10, random_state=0))
        missing = np.isnan(model.cvParameters['Held_Out_Scores_t']).all(axis=1)
        self.assertTrue(20 <= missing.sum() <= 30)
        model.plot_scores(held_out=True)

    def test_spectrum(self):
        ppm = np.linspace(0, 9, self.p)
        for model, y in self.fitted():
            scores, loadings = (model.scores, model.loadings.T) if y is None else (model.scores_t, model.loadings_p)
            correlation = [abs(np.corrcoef(self.x[:, j], scores[:, 1])[0, 1]) for j in range(self.p)]
            for options, scale in (({}, 1), ({'back_scale': True}, np.std(self.x, axis=0))):
                expected = loadings[:, 1] * scale
                ax = model.plot_loadings(1, kind='nmr', xaxis=ppm, **options)
                segments = np.array(ax.collections[0].get_segments())
                assert_allclose(segments[:, 0], np.c_[ppm, expected][:-1])
                assert_allclose(ax.collections[0].get_array(), np.maximum(correlation[:-1], correlation[1:]))
                self.assertTrue(ax.xaxis_inverted())
                figure = model.plot_loadings(1, kind='nmr', xaxis=ppm, interactive=True, **options)
                assert_allclose(figure.data[-1].y, expected)
                assert_allclose(figure.data[-1].customdata, correlation)
                # All the segments have one of the colors
                colored = [trace for trace in figure.data[:-1] if trace.mode == 'lines']
                self.assertEqual(sum(np.isfinite(trace.y).sum() for trace in colored), 2 * (self.p - 1))
            ax = model.plot_loadings(1, cross_val=True, color=False)
            results = model.cvParameters.get('PLS', model.cvParameters)
            mean = results['Mean_Loadings'][1] if y is None else results['Mean_Loadings_p'][:, 1]
            error = results['Stdev_Loadings'][1] if y is None else results['Stdev_Loadings_p'][:, 1]
            assert_allclose(ax.lines[-1].get_ydata(), mean)
            assert_allclose(ax.collections[0].get_paths()[0].get_extents().ymax, np.max(mean + 2 * error))
            self.assertFalse(ax.xaxis_inverted())
            plt.close('all')

    def test_gaps(self):
        # Not sorted, and without the water region
        ppm = np.array([9, 8.9, 8.8, 4, 3.9, 3.8, 3.7])
        x, values = split_at_gaps(ppm, np.arange(7))
        assert_array_equal(values, [6, 5, 4, 3, np.nan, 2, 1, 0])
        self.assertTrue(np.all(np.diff(x) >= 0))
        assert_array_equal(split_at_gaps(ppm[:1], [5])[1], [5])

    def test_lcms(self):
        rng = np.random.default_rng(0)
        rt, mz = rng.uniform(0, 10, self.p), rng.uniform(100, 900, self.p)
        for model, y in self.fitted(cross_validation=False):
            parameters = {'p': model.loadings[0]} if y is None else {
                'p': model.loadings_p[:, 0], 'w': model.weights_w[:, 0], 'VIP': model.VIP(), 'beta': model.beta_coeffs[:, 0]}
            for parameter, values in parameters.items():
                ax = model.plot_loadings(kind='lcms', parameter=parameter, xaxis=rt, yaxis=mz, top=3)
                order = np.argsort(np.abs(values))
                assert_allclose(ax.collections[0].get_offsets(), np.c_[rt, mz][order])
                assert_allclose(ax.collections[0].get_array(), values[order])
                self.assertEqual([int(text.get_text()) for text in ax.texts], order[::-1][:3].tolist())
                trace, = model.plot_loadings(kind='lcms', parameter=parameter, xaxis=rt, yaxis=mz, interactive=True).data
                assert_allclose(trace.marker.color, values[order])
                assert_allclose(np.c_[trace.x, trace.y], np.c_[rt, mz][order])
                plt.close('all')
            with self.assertRaisesRegex(ValueError, 'retention time'):
                model.plot_loadings(kind='lcms', xaxis=rt)

    def test_bar_and_scatter(self):
        names = np.array(['m{0}'.format(idx) for idx in range(self.p)])
        for model, y in self.fitted():
            results = model.cvParameters.get('PLS', model.cvParameters)
            if y is None:
                mean, error, loadings = results['Mean_Loadings'][0], results['Stdev_Loadings'][0], model.loadings.T
            else:
                mean, error, loadings = results['Mean_Loadings_p'][:, 0], results['Stdev_Loadings_p'][:, 0], model.loadings_p
            largest = np.argsort(-np.abs(mean))[:7]
            ax = model.plot_loadings(kind='bar', names=names, top=7, cross_val=True, sigma=3)
            assert_allclose([bar.get_width() for bar in ax.patches], mean[largest])
            self.assertEqual([label.get_text() for label in ax.get_yticklabels()], names[largest].tolist())
            trace, = model.plot_loadings(kind='bar', names=names, top=7, cross_val=True, sigma=3, interactive=True).data
            assert_allclose(trace.x, mean[largest])
            assert_allclose(trace.error_x.array, 3 * error[largest])
            ax = model.plot_loadings([0, 2], kind='scatter')
            assert_allclose(ax.collections[0].get_offsets(), loadings[:, [0, 2]])
            trace = model.plot_loadings([0, 2], kind='scatter', interactive=True).data[0]
            assert_allclose(np.c_[trace.x, trace.y], loadings[:, [0, 2]])
            plt.close('all')

    def test_dataframe_names(self):
        ppm = np.round(np.linspace(9, 1, self.p), 3)
        for columns in (ppm, ppm.astype(str)):
            model = ChemometricsPCA(2).fit(pd.DataFrame(self.x, columns=columns))
            assert_allclose(model.plot_loadings(kind='nmr', interactive=True).data[-1].x, ppm[::-1])
        columns = ['m{0}'.format(idx) for idx in range(self.p)]
        model = ChemometricsPCA(2).fit(pd.DataFrame(self.x, columns=columns))
        self.assertIn(model.plot_loadings(kind='bar', interactive=True).data[0].text[0], columns)
        assert_allclose(model.plot_loadings(interactive=True).data[-1].x, np.arange(self.p))

    def test_explained_variance(self):
        for model, y in self.fitted(cross_validation=False):
            xscaled = (self.x - self.x.mean(axis=0)) / self.x.std(axis=0)
            scores, loadings = (model.scores, model.loadings.T) if y is None else (model.scores_t, model.loadings_p)
            left = [np.sum((xscaled - scores[:, :a] @ loadings[:, :a].T) ** 2) for a in range(4)]
            expected = -np.diff(left) / np.sum(xscaled ** 2)
            ax = model.plot_explained_variance()
            assert_allclose([bar.get_height() for bar in ax.patches[:3]], expected)
            assert_allclose(ax.lines[0].get_ydata(), np.cumsum(expected))
            figure = model.plot_explained_variance(interactive=True)
            assert_allclose(figure.data[0].y, expected)
            if y is not None:
                r2y = model.modelParameters.get('PLS', model.modelParameters)['R2Y']
                assert_allclose(ax.lines[1].get_ydata()[-1], r2y)
                assert_allclose(figure.data[3].y[-1], r2y)
            plt.close('all')

    def test_cv_metrics(self):
        for model, y in self.fitted():
            rounds, results = model.cvParameters['Rounds'], model.cvParameters.get('PLS', model.cvParameters)
            if y is None:
                assert_allclose(rounds['R2X']['Held-out'].mean(), results['Mean_VarExp_Test'])
                assert_allclose(rounds['R2X']['Training'].mean(), results['Mean_VarExpRatio_Training'].sum())
            else:
                assert_allclose(rounds['R2Y']['Held-out'].mean(), results['MeanR2Y_Test'])
                assert_allclose(rounds['R2X']['Training'].mean(), results['MeanR2X_Training'])
            if 'Accuracy' in rounds:
                classifier = model.cvParameters[model._classifier_key]
                assert_allclose(rounds['Accuracy']['Held-out'].mean(), classifier['Mean_Accuracy'])
                assert_allclose(rounds['F1']['Held-out'].mean(), classifier['Mean_f1'])
                auc = [name for name in rounds if name.startswith('AUC')]
                self.assertEqual(len(auc), 1 if model.n_classes == 2 else 3)
                assert_allclose([np.nanmean(rounds[name]['Held-out']) for name in auc], np.ravel(classifier['Mean_AUC']))
                ax = model.plot_cv_metrics('AUC')
                self.assertEqual(len(ax.get_xticks()), len(auc))
                shown = [label.get_text().replace('\n', ' ') for label in model.plot_cv_metrics().get_xticklabels()]
                self.assertEqual('MCC' in shown, model.n_classes == 2)
                self.assertNotIn('R2Y', shown)
            metric = 'R2X'
            ax = model.plot_cv_metrics([metric])
            for points, part in zip(ax.collections, ('Training', 'Held-out')):
                assert_allclose(points.get_offsets()[:, 1], rounds[metric][part])
            assert_allclose(ax.collections[2].get_offsets()[0, 1], results['Q2X'])
            figure = model.plot_cv_metrics([metric], interactive=True)
            assert_allclose(figure.data[0].y, rounds[metric]['Training'])
            assert_allclose(figure.data[3].y, rounds[metric]['Held-out'])
            assert_allclose(figure.data[4].y, [results['Q2X']])
            with self.assertRaisesRegex(ValueError, 'Unknown metrics: other'):
                model.plot_cv_metrics(['other'])
            plt.close('all')

    def test_roc(self):
        for model, y in self.fitted():
            if not isinstance(model, ChemometricsPLSDA):
                self.assertFalse(hasattr(model, 'plot_roc'))
                continue
            key, classes = model._classifier_key, np.unique(y)
            positives = classes[1:] if classes.size == 2 else classes
            # Calculated again for each test set, with the classes against the others
            curves, areas = [], []
            for train, test in self.cv.split(self.x):
                fold = type(model)(3, xscaler=ChemometricsScaler(1)).fit(self.x[train], y[train])
                scores = fold._class_score(self.x[test]).reshape(len(test), -1)
                areas.append([metrics.roc_auc_score(y[test] == label, scores[:, i]) for i, label in enumerate(positives)])
                roc = [metrics.roc_curve(y[test] == label, scores[:, i])[:2] for i, label in enumerate(positives)]
                curves.append([np.interp(np.linspace(0, 1, 101), *points) for points in roc])
            curves, areas = np.mean(curves, axis=0), np.array(areas)
            assert_allclose(np.ravel(model.cvParameters[key]['Mean_AUC']), areas.mean(axis=0))

            ax, figure = model.plot_roc(), model.plot_roc(interactive=True)
            lines = [line for line in ax.lines if 'AUC' in line.get_label()]
            traces = [trace for trace in figure.data if trace.name is not None and 'AUC' in trace.name]
            self.assertEqual(len(lines), len(positives))
            for line, trace, curve, area in zip(lines, traces, curves, areas.T):
                assert_allclose(line.get_ydata(), np.append(0, curve))
                assert_allclose(trace.y, np.append(0, curve))
                self.assertIn('AUC {0:.2f} \u00b1 {1:.2f}'.format(area.mean(), area.std()), line.get_label())
                self.assertEqual(line.get_label(), trace.name)
            if classes.size > 2:
                # The same color when there are less classes
                selected = [line for line in model.plot_roc('c').lines if 'AUC' in line.get_label()]
                self.assertEqual(len(selected), 1)
                self.assertEqual(selected[0].get_color(), lines[2].get_color())
                with self.assertRaisesRegex(ValueError, 'Unknown classes: d'):
                    model.plot_roc(['a', 'd'])
            else:
                # The random line, the mean and the 5 rounds
                self.assertEqual(len(ax.lines), 7)
                with self.assertRaisesRegex(ValueError, 'single ROC'):
                    model.plot_roc(True)
            plt.close('all')
        with self.assertRaisesRegex(ValueError, 'more samples in each test set'):
            model.cross_validation(self.x, y, cv_method=LeaveOneOut())
            model.plot_roc()
        with self.assertRaisesRegex(ValueError, 'Run cross_validation'):
            model.fit(self.x, y).plot_roc()

    def test_permutation_test(self):
        for model, y in self.fitted(cross_validation=False):
            if y is None:
                continue
            null, pvalues = result = model.permutation_test(self.x, y, nperms=12, cv_method=self.cv)
            self.assertEqual(set(null['Observed']), set(pvalues))
            for metric in pvalues:
                ax = model.plot_permutation_test(result, metric)
                self.assertEqual(sum(bar.get_height() for bar in ax.patches), 12)
                self.assertAlmostEqual(ax.patches[0].get_x(), null[metric].min())
                assert_allclose(ax.lines[0].get_xdata(), null['Observed'][metric])
                label = ax.lines[0].get_label()
                self.assertIn('p = {0:.2g}'.format(pvalues[metric]), label)
                figure = model.plot_permutation_test(result, metric, interactive=True)
                self.assertEqual(sum(figure.data[0].y), 12)
                assert_allclose(figure.data[1].x, null['Observed'][metric])
                self.assertEqual(figure.data[1].name, label)
                plt.close('all')
            with self.assertRaisesRegex(ValueError, 'metric must be one of Q2Y'):
                model.plot_permutation_test(result, 'other')
            with self.assertRaisesRegex(ValueError, 'not defined'):
                model.plot_permutation_test((null, {'Q2Y': np.nan}))

    def test_undefined_metrics(self):
        model = ChemometricsPLS(2).fit(self.x, self.y[:, 0])
        with self.assertRaisesRegex(ValueError, 'Run cross_validation'):
            model.plot_cv_metrics()
        model.cross_validation(self.x, self.y[:, 0], cv_method=LeaveOneOut())
        # The held-out R2 is around the training mean, so it is defined for a single sample
        self.assertTrue(np.all(np.isfinite(model.cvParameters['Rounds']['R2Y']['Held-out'])))
        with mock.patch.object(plt, 'show'):
            model.plot_cv_metrics('R2Y')
        model.cvParameters['Rounds']['R2Y']['Held-out'][:] = np.nan
        with self.assertRaisesRegex(ValueError, 'more samples in each test set'):
            model.plot_cv_metrics('R2Y')

    def test_user_axes(self):
        model = ChemometricsPCA(2).fit(self.x)
        figure, axes = plt.subplots(1, 3)
        with mock.patch.object(plt, 'show') as show:
            self.assertIs(model.plot_scores(ax=axes[0]), axes[0])
            self.assertIs(model.plot_loadings(ax=axes[1]), axes[1])
            self.assertIs(model.plot_explained_variance(ax=axes[2]), axes[2])
            show.assert_not_called()
            model.plot_scores()
            show.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'matplotlib'):
            model.plot_scores(ax=axes[0], interactive=True)

    def test_invalid_options(self):
        pls, pca = ChemometricsPLS(2).fit(self.x, self.y), ChemometricsPCA(2).fit(self.x)
        for options in ({'kind': 'other'}, {'comps': 2}, {'comps': [0, 1]}, {'comps': [0], 'kind': 'scatter'}, {'comps': -1},
                        {'parameter': 'q'}, {'xaxis': [1, 2]}, {'names': ['a']}, {'color': [1, 2]}, {'cross_val': True},
                        {'kind': 'scatter', 'cross_val': True}, {'parameter': 'w', 'kind': 'nmr', 'comps': 5}):
            for model in (pls, pca):
                with self.subTest(**options), self.assertRaises(ValueError):
                    model.plot_loadings(**options)
        for options in ({'parameter': 'beta', 'response': 3}, {'parameter': 'VIP', 'kind': 'scatter'},
                        {'parameter': 'beta', 'back_scale': True}):
            with self.subTest(**options), self.assertRaises(ValueError):
                pls.plot_loadings(**options)
        with self.assertRaisesRegex(ValueError, 'held_out'):
            pls.plot_scores(scores='u', held_out=True)
        glog = ChemometricsPCA(2, scaler=ChemometricsGLog()).fit(np.abs(self.x) + 1)
        with self.assertRaisesRegex(ValueError, 'back_scale'):
            glog.plot_loadings(back_scale=True)
        for model in (ChemometricsPCA(2), ChemometricsPLS(2)):
            for plot in (model.plot_scores, model.plot_loadings, model.plot_explained_variance):
                with self.assertRaisesRegex(AttributeError, 'not fitted'):
                    plot()

    def test_without_plotly(self):
        model = ChemometricsPCA(2).fit(self.x)
        with mock.patch.dict(sys.modules, {'plotly': None, 'plotly.graph_objects': None}):
            sys.modules.pop('pyChemometrics.utils._plot_interactive', None)
            model.plot_scores()
            with self.assertRaisesRegex(ImportError, 'interactive'):
                model.plot_scores(interactive=True)


if __name__ == '__main__':
    unittest.main()
