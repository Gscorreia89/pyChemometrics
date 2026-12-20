import functools
import os
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pds
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import metrics
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (KFold, PredefinedSplit, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyChemometrics import ChemometricsPLSDA, ChemometricsPLS_LDA, ChemometricsPLS_Logistic
from pyChemometrics.objects.ChemometricsPLS import NIPALS_DEFAULTS
from pyChemometrics.utils._splits import FixedSplits, default_cv


class PLSScores(PLSRegression):
    """
    PLS scores for a scikit-learn Pipeline, fitted on a dummy matrix. Independent from the pyChemometrics code.
    """

    def fit(self, X, y):
        dummy = pds.get_dummies(y).values.astype(float)
        return super().fit(X, dummy if dummy.shape[1] > 2 else dummy[:, 1])

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


def for_all_models(test):
    """
    Run a test for every classifier and dataset.
    """
    @functools.wraps(test)
    def wrapper(self):
        for model_name, (model, key) in self.models.items():
            for data_name, (x, y) in self.datasets.items():
                with self.subTest(model=model_name, data=data_name):
                    test(self, model, key, x, y)
    return wrapper


class TestPLSClassifiers(unittest.TestCase):
    """

    Behaviour shared by all the PLS classifiers, for 2 and more classes.

    """

    def setUp(self):
        data_dir = os.path.join(os.path.dirname(__file__), 'test_data')
        twoclass = pds.read_csv(os.path.join(data_dir, 'classification_twoclass.csv'))
        multiclass = pds.read_csv(os.path.join(data_dir, 'classification_multiclass.csv'))
        self.datasets = {'two': (twoclass.iloc[:, 1::].values, twoclass['Class'].values),
                         'multi': (multiclass.iloc[:, 5::].values, multiclass['Class_Vector'].values)}
        self.models = {'PLSDA': (ChemometricsPLSDA, 'DA'), 'Logistic': (ChemometricsPLS_Logistic, 'Logistic'),
                       'LDA': (ChemometricsPLS_LDA, 'DA')}
        self.cv = StratifiedKFold(5, shuffle=True, random_state=0)


    def test_against_sklearn(self):
        """
        Fitted and cross-validated predictions match an equivalent scikit-learn Pipeline.
        """
        classifiers = ((ChemometricsPLS_Logistic, {}, LogisticRegression()),
                       (ChemometricsPLS_LDA, {}, QuadraticDiscriminantAnalysis()),
                       (ChemometricsPLS_LDA, {'da_algorithm': LinearDiscriminantAnalysis},
                        LinearDiscriminantAnalysis()))
        for model_class, kwargs, classifier in classifiers:
            for data_name, (x, y) in self.datasets.items():
                with self.subTest(classifier=classifier, data=data_name):
                    pipeline = make_pipeline(StandardScaler(), PLSScores(2, scale=False, **NIPALS_DEFAULTS), classifier)
                    model = model_class(ncomps=2, **kwargs)
                    model.fit(x, y)
                    assert_array_equal(model.predict(x), pipeline.fit(x, y).predict(x))

                    model.cross_validation(x, y, cv_method=self.cv, outputdist=True)
                    params = model.cvParameters[model._classifier_key]
                    predicted = np.empty_like(y)
                    for fold in params['CV_TestSamplePrediction']:
                        for sample, label in fold:
                            predicted[sample] = label
                    assert_array_equal(predicted, cross_val_predict(pipeline, x, y, cv=self.cv))
                    self.assertAlmostEqual(params['Mean_Accuracy'],
                                           np.mean([np.mean(predicted[test] == y[test])
                                                    for _, test in self.cv.split(x, y)]))

    @for_all_models
    def test_fit(self, model_class, key, x, y):
        model = model_class(ncomps=2)
        model.fit(x, y)
        params = model.modelParameters[key]
        self.assertEqual(params['Accuracy'], metrics.accuracy_score(y, model.predict(x)))
        self.assertEqual(model.score(x, y), params['Accuracy'])
        self.assertGreater(params['Accuracy'], 0.7)
        assert_array_equal(params['ConfusionMatrix'], metrics.confusion_matrix(y, model.predict(x)))
        # The PLS part is the same in all the models
        reference = ChemometricsPLSDA(ncomps=2)
        reference.fit(x, y)
        for metric, value in reference.modelParameters['PLS'].items():
            assert_allclose(model.modelParameters['PLS'][metric], value)
        assert_allclose(model.VIP(), reference.VIP())

    @for_all_models
    def test_label_encoding(self, model_class, key, x, y):
        """
        Same results whatever the labels, and for a dummy matrix.
        """
        names = np.array(['a', 'b', 'c', 'd'])
        y = y.astype(int)
        results = []
        for labels in (y, y + 1, names[y], np.eye(y.max() + 1)[y]):
            model = model_class(ncomps=2)
            model.fit(x, labels)
            model.cross_validation(x, labels, cv_method=KFold(4, shuffle=True, random_state=0))
            cv_params = model.cvParameters
            results.append([model.modelParameters[key]['Accuracy'], model.modelParameters[key]['F1'],
                            model.score(x, labels), cv_params['PLS']['Q2Y'], cv_params[key]['Mean_f1'],
                            np.mean(cv_params[key]['Mean_AUC'])])
            self.assertEqual(model.transform(y=labels).shape, (len(y), 2))
            self.assertEqual([scores.shape for scores in model.fit_transform(x, labels)], [(len(y), 2)] * 2)
        for result in results[1:]:
            assert_allclose(result, results[0])

    @for_all_models
    def test_cv_q2(self, model_class, key, x, y):
        """
        Q2Y matches a direct calculation with scikit-learn.
        """
        model = model_class(ncomps=2)
        model.fit(x, y)
        model.cross_validation(x, y, cv_method=self.cv)
        dummy = pds.get_dummies(y).values.astype(float)
        dummy = dummy if dummy.shape[1] > 2 else dummy[:, [1]]
        press = 0
        for train, test in self.cv.split(x, y):
            pls = make_pipeline(StandardScaler(), PLSRegression(2, scale=False, **NIPALS_DEFAULTS)).fit(x[train], dummy[train])
            press += np.sum((dummy[test] - pls.predict(x[test]).reshape(dummy[test].shape)) ** 2)
        self.assertAlmostEqual(model.cvParameters['PLS']['Q2Y'], 1 - press / np.sum((dummy - dummy.mean(0)) ** 2))

    @for_all_models
    def test_cv_class_missing_in_test(self, model_class, key, x, y):
        """
        ROC and AUC ignore the test sets where they are not defined, instead of becoming NaN.
        """
        # 4 balanced test sets and another with samples from the last class only
        folds = np.empty(len(y), dtype=int)
        for fold, (_, test) in enumerate(StratifiedKFold(4).split(x, y)):
            folds[test] = fold
        folds[np.where(y == y.max())[0][:3]] = 4
        model = model_class(ncomps=2)
        model.fit(x, y)
        model.cross_validation(x, y, cv_method=PredefinedSplit(folds), outputdist=True)
        params = model.cvParameters[key]
        self.assertTrue(np.isnan(params['CV_TestAUC']).any())
        self.assertTrue(np.all(np.isfinite(params['Mean_AUC'])))
        self.assertTrue(np.all(np.isfinite(params['Mean_ROC'])))
        n_classes = np.unique(y).size
        self.assertEqual(params['Mean_ROC'].shape, (101,) if n_classes == 2 else (n_classes, 101))
        self.assertEqual(len(params['CV_TrainConfusionMatrix']), 5)

    def test_matthews_correlation(self):
        # Defined for any number of classes, from the whole confusion matrix (Gorodkin's multiclass form)
        for name, (x, y) in self.datasets.items():
            for model_class, key in self.models.values():
                with self.subTest(data=name, model=model_class.__name__):
                    model = model_class(ncomps=2)
                    model.fit(x, y)
                    results = model.modelParameters[key]
                    confusion = results['ConfusionMatrix'].astype(float)
                    total, correct = confusion.sum(), np.trace(confusion)
                    true, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
                    expected = (correct * total - true @ predicted) / np.sqrt(
                        (total ** 2 - predicted @ predicted) * (total ** 2 - true @ true))
                    assert_allclose(results['MatthewsMCC'], expected)
                    model.cross_validation(x, y, cv_method=self.cv, outputdist=True)
                    rounds = model.cvParameters[key]['CV_TestMCC']
                    self.assertTrue(np.all(np.isfinite(rounds)))
                    assert_allclose(model.cvParameters[key]['Mean_MCC'], rounds.mean())

    def test_cv_class_missing_in_training(self):
        x, y = self.datasets['multi']
        order = np.argsort(y)
        model = ChemometricsPLSDA(ncomps=2)
        with self.assertRaisesRegex(ValueError, 'all the classes'):
            model.cross_validation(x[order], y[order], cv_method=KFold(2))

    @for_all_models
    def test_permutation(self, model_class, key, x, y):
        np.random.seed(0)
        model = model_class(ncomps=2)
        model.fit(x, y)
        model.cross_validation(x, y, cv_method=self.cv)
        null, pvals = model.permutation_test(x, y, nperms=9, cv_method=self.cv)
        observed = {'Q2Y': model.cvParameters['PLS']['Q2Y'], 'f1': model.cvParameters[key]['Mean_f1'],
                    'AUC': np.mean(model.cvParameters[key]['Mean_AUC'])}
        for metric, value in observed.items():
            self.assertAlmostEqual(pvals[metric], (np.sum(null[metric] >= value) + 1) / 10)
        self.assertEqual(null['Beta'].shape[:2], (9, x.shape[1]))

    @for_all_models
    def test_cv_results_replaced(self, model_class, key, x, y):
        def assert_same(results, expected):
            self.assertEqual(set(results), set(expected))
            for name, value in expected.items():
                if isinstance(value, dict):
                    assert_same(results[name], value)
                else:
                    assert_allclose(results[name], value, err_msg=name)

        model = model_class(ncomps=2).fit(x, y)
        model.cross_validation(x, y, cv_method=self.cv, outputdist=True)
        predicted = model.predict(x)
        # Other data, with the labels in the opposite order, so the loadings also change
        rng = np.random.default_rng(0)
        other_x, other_y = x + np.std(x, axis=0) * rng.standard_normal(x.shape), np.max(y) - y
        cases = [(other_x, other_y)]
        if np.unique(y).size > 2:
            # And without one of the classes
            cases.append((other_x[other_y != 0], other_y[other_y != 0]))
        for new_x, new_y in cases:
            cv = StratifiedKFold(3)
            expected = model_class(ncomps=2)
            expected.cross_validation(new_x, new_y, cv_method=cv)
            model.cross_validation(new_x, new_y, cv_method=cv)
            assert_same(model.cvParameters, expected.cvParameters)
            assert_array_equal(model.predict(x), predicted)
        for fit in (model.fit, model.fit_transform):
            model.cross_validation(x, y, cv_method=self.cv)
            fit(x, y)
            self.assertIsNone(model.cvParameters)

    def simulate_replicates(self, n_classes, subjects=8, seed=0):
        """ Classes without any relation to X, for subjects with a different number of replicates """
        rng = np.random.default_rng(seed)
        groups = rng.permutation(np.repeat(np.arange(subjects * n_classes), [2, 3, 4, 3] * (subjects * n_classes // 4)))
        x = rng.standard_normal((subjects * n_classes, 20))[groups] + 0.2 * rng.standard_normal((len(groups), 20))
        return x, np.array(['a', 'b', 'c'])[groups % n_classes], groups

    def test_cv_groups(self):
        for model_class, key in self.models.values():
            for n_classes in (2, 3):
                x, y, groups = self.simulate_replicates(n_classes)
                model = model_class(ncomps=3).fit(x, y)
                cv = StratifiedGroupKFold(4)
                model.cross_validation(x, y, cv_method=cv, groups=groups, outputdist=True)
                predictions = model.cvParameters[key]['CV_TestSamplePrediction']
                for (train, test), predicted in zip(cv.split(x, y, groups), predictions):
                    assert_array_equal([index for index, _ in predicted], test)
                    expected = model_class(ncomps=3).fit(x[train], y[train]).predict(x[test])
                    assert_array_equal([label for _, label in predicted], expected)
                grouped = model.cvParameters[key]['Mean_Accuracy']
                model.cross_validation(x, y, cv_method=StratifiedKFold(4, shuffle=True, random_state=0))
                self.assertGreater(model.cvParameters[key]['Mean_Accuracy'], grouped + 0.15)
                with self.assertRaisesRegex(ValueError, 'same group'):
                    model.cross_validation(x, y, cv_method=StratifiedKFold(4), groups=groups)

    def test_cv_groups_default(self):
        """ The classes are in all the training sets, even with few groups """
        for subjects, expected in ((8, 7), (4, 4)):
            for seed in range(20):
                x, y, groups = self.simulate_replicates(3, subjects, seed)
                splits = FixedSplits(default_cv(7, groups, classes=y), x, groups, y).splits
                self.assertEqual(len(splits), expected)
                for train, test in splits:
                    self.assertEqual(len(np.unique(y[train])), 3)
                    self.assertFalse(set(groups[train]) & set(groups[test]))
        model = ChemometricsPLSDA(ncomps=2)
        model.cross_validation(x, pds.get_dummies(y), groups=pds.Series(groups).astype(str))
        # All the subjects of a class in the same test set
        with self.assertRaisesRegex(ValueError, 'StratifiedGroupKFold'):
            ChemometricsPLSDA(ncomps=2).cross_validation(
                x, y, cv_method=PredefinedSplit((y == 'a').astype(int)), groups=groups)

    def test_permutation_groups(self):
        for model_class, key in self.models.values():
            x, y, groups = self.simulate_replicates(2)
            model = model_class(ncomps=2).fit(x, y)
            labels = []
            original = model_class.cross_validation

            def record(model, x, y, **options):
                labels.append(y)
                return original(model, x, y, **options)

            with mock.patch.object(model_class, 'cross_validation', record):
                null, pvalues = model.permutation_test(x, y, nperms=5, groups=groups)
            self.assertIsNone(model.cvParameters)
            for metric in ('Q2Y', 'AUC', 'f1', 'Accuracy'):
                assert_allclose(pvalues[metric], (np.sum(null[metric] >= null['Observed'][metric]) + 1) / 6)
            assert_array_equal(labels[0], y)
            first = [np.where(groups == group)[0][0] for group in range(16)]
            for permuted in labels[1:]:
                assert_array_equal(permuted, permuted[first][groups])
                assert_array_equal(np.sort(permuted[first]), np.sort(y[first]))
            changed = y.copy()
            changed[0] = 'a' if y[0] == 'b' else 'b'
            with self.assertRaisesRegex(ValueError, 'same Y'):
                model.permutation_test(x, changed, nperms=2, groups=groups)

    def test_undefined_pvalue(self):
        """
        With a single sample per test set there is no AUC, which must not be reported as significant.
        """
        x, y = self.datasets['two']
        model = ChemometricsPLSDA(ncomps=1)
        model.fit(x, y)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.cross_validation(x, y, cv_method=KFold(len(y)))
            _, pvals = model.permutation_test(x, y, nperms=2, cv_method=KFold(len(y)))
        self.assertTrue(np.isnan(pvals['AUC']))
        self.assertFalse(np.isnan(pvals['Q2Y']))

    @for_all_models
    def test_change_settings(self, model_class, key, x, y):
        """
        Models can be fitted again after changing the number of components or the scaler.
        """
        model = model_class(ncomps=1)
        model.fit(x, y)
        model.ncomps = 2
        model.x_scaler = None
        model.cross_validation(x, y, cv_method=self.cv)
        expected = model_class(ncomps=2, xscaler=None)
        expected.fit(x, y)
        assert_array_equal(model.predict(x), expected.predict(x))
        self.assertEqual(model.dmodx(x).shape, (len(y),))
        self.assertEqual(model.hotelling_T2().shape, (2,))

    def test_logistic_coefs(self):
        """
        CV coefficients follow the sign changes of the PLS components.
        """
        for name, (x, y) in self.datasets.items():
            with self.subTest(data=name):
                model = ChemometricsPLS_Logistic(ncomps=2)
                self.assertIsNone(model.logistic_coefs)
                model.fit(x, y)
                model.cross_validation(x, y, cv_method=self.cv, outputdist=True)
                params = model.cvParameters['Logistic']
                self.assertEqual(params['Mean_Coefs'].shape, model.logistic_coefs.shape)
                # Signs must be consistent with the PLS rotations: their product, the effect of each
                # variable on the class score, is the same as in a model fitted on the training set only
                for fold, (train, _) in enumerate(self.cv.split(x, y)):
                    expected = ChemometricsPLS_Logistic(ncomps=2)
                    expected.fit(x[train], y[train])
                    assert_allclose(np.dot(params['CV_Coefs'][fold], model.cvParameters['PLS']['CV_Rotations_ws'][fold].T),
                                    np.dot(expected.logistic_coefs, expected.rotations_ws.T))

    def test_lda_probability(self):
        x, y = self.datasets['multi']
        model = ChemometricsPLS_LDA(ncomps=2)
        model.fit(x, y)
        assert_allclose(model.modelParameters['DA']['Probability'].sum(axis=1), 1)
        with self.assertRaises(TypeError):
            ChemometricsPLS_LDA(da_algorithm=LogisticRegression)


if __name__ == '__main__':
    unittest.main()
