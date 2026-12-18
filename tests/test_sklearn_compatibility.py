import os
import unittest

import numpy as np
import pandas as pds
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.validation import check_is_fitted

from pyChemometrics import (ChemometricsPCA, ChemometricsPLS, ChemometricsPLSDA, ChemometricsPLS_LDA,
                            ChemometricsPLS_Logistic, ChemometricsScaler)

CLASSIFIERS = (ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA)


class TestSklearnCompatibility(unittest.TestCase):
    """

    Use of the models with the scikit-learn model selection tools.

    """

    def setUp(self):
        data = pds.read_csv(os.path.join(os.path.dirname(__file__), 'test_data', 'classification_multiclass.csv'))
        self.y = data['Class_Vector'].values
        self.xmat = data.iloc[:, 5::].values

    def test_clone(self):
        settings = {'ncomps': 3}
        models = [ChemometricsPCA(scaler=ChemometricsScaler(0.5), svd_solver='full', **settings)]
        models += [model(xscaler=ChemometricsScaler(0.5), tol=1e-5, **settings)
                   for model in (ChemometricsPLS,) + CLASSIFIERS]
        models[3].logreg_algorithm = LogisticRegression(max_iter=700)
        for model in models:
            with self.subTest(model=type(model).__name__):
                args = (self.xmat,) if isinstance(model, ChemometricsPCA) else (self.xmat, self.y)
                model.fit(*args)
                expected = model.transform(self.xmat)
                new = clone(model)
                with self.assertRaises(Exception):
                    new.predict(self.xmat) if hasattr(new, 'predict') else new.transform(self.xmat)
                self.assertFalse(new._isfitted)
                self.assertIsNone(new.modelParameters)
                self.assertEqual(repr(new), repr(clone(new)))
                new.fit(self.xmat * 3 + 1, *args[1:])
                # The original is not affected
                assert_allclose(model.transform(self.xmat), expected)
                # Same settings, so same results
                new.fit(*args)
                assert_allclose(new.transform(self.xmat), expected)
        self.assertEqual(clone(models[0]).pca_algorithm.svd_solver, 'full')
        self.assertEqual(clone(models[1]).pls_algorithm.tol, 1e-5)
        self.assertEqual(clone(models[3]).logreg_algorithm.max_iter, 700)

    def test_model_type(self):
        self.assertTrue(is_regressor(ChemometricsPLS()))
        for model in CLASSIFIERS:
            self.assertTrue(is_classifier(model()))
            self.assertFalse(is_regressor(model()))

    def test_grid_search(self):
        grid = {'ncomps': [1, 2, 3], 'xscaler__scale_power': [0, 1]}
        for model in CLASSIFIERS:
            with self.subTest(model=model.__name__):
                search = GridSearchCV(model(), grid, cv=4, error_score='raise').fit(self.xmat, self.y)
                best = model(ncomps=search.best_params_['ncomps'],
                             xscaler=ChemometricsScaler(search.best_params_['xscaler__scale_power']))
                best.fit(self.xmat, self.y)
                assert_array_equal(search.predict(self.xmat), best.predict(self.xmat))
        GridSearchCV(ChemometricsPLS(), grid, cv=4, error_score='raise').fit(self.xmat, self.xmat[:, :2])
        GridSearchCV(ChemometricsPCA(), {'ncomps': [1, 2], 'scaler': [None, ChemometricsScaler(1)]}, cv=4,
                     error_score='raise').fit(self.xmat)


    def pipeline_data(self):
        """ numpy and pandas versions, with class labels as text """
        labels = np.array(list('abcdefgh'))[np.unique(self.y, return_inverse=True)[1]]
        yield self.xmat, self.y, labels
        yield pds.DataFrame(self.xmat).add_prefix('v'), pds.Series(self.y), pds.Series(labels)

    def test_is_fitted(self):
        for model in (ChemometricsPCA, ChemometricsPLS) + CLASSIFIERS:
            new = model(ncomps=2)
            with self.assertRaises(NotFittedError):
                check_is_fitted(new)
            self.assertIs(new.fit(self.xmat, self.y), new)
            check_is_fitted(new)
            with self.assertRaises(NotFittedError):
                check_is_fitted(clone(new))

    def test_pipeline_pls(self):
        scaled = RobustScaler().fit_transform(self.xmat)
        for x, y, labels in self.pipeline_data():
            for model in (ChemometricsPLS,) + CLASSIFIERS:
                with self.subTest(model=model.__name__, data=type(x).__name__):
                    response = y if model is ChemometricsPLS else labels
                    expected = model(ncomps=2).fit(scaled, np.asarray(response))
                    pipeline = make_pipeline(RobustScaler(), model(ncomps=2)).fit(x, response)
                    assert_array_equal(pipeline.predict(x), expected.predict(scaled))
                    assert_allclose(pipeline.transform(x), expected.scores_t, atol=1e-8)
                    self.assertEqual(pipeline.score(x, response), expected.score(scaled, np.asarray(response)))
                    cross_val_score(pipeline, x, response, cv=3, error_score='raise')
                    GridSearchCV(pipeline, {model.__name__.lower() + '__ncomps': [1, 2]}, cv=3,
                                 error_score='raise').fit(x, response).predict(x)

    def test_pipeline_pca(self):
        scaled = RobustScaler().fit_transform(self.xmat)
        expected = ChemometricsPCA(ncomps=2).fit(scaled)
        for x, y, labels in self.pipeline_data():
            # As the last step. A response is accepted, whatever its type, but makes no difference
            for response in (None, y, labels):
                with self.subTest(data=type(x).__name__, response=type(response)):
                    pipeline = make_pipeline(RobustScaler(), ChemometricsPCA(ncomps=2))
                    assert_allclose(pipeline.fit_transform(x, response), expected.scores)
                    assert_allclose(pipeline.fit(x, response).transform(x), expected.scores)
                    assert_allclose(pipeline.score(x, response), expected.score(scaled))
                    assert_allclose(pipeline.inverse_transform(expected.scores),
                                    RobustScaler().fit(self.xmat).inverse_transform(
                                        expected.inverse_transform(expected.scores)))
                    GridSearchCV(pipeline, {'chemometricspca__ncomps': [1, 2]}, cv=3,
                                 error_score='raise').fit(x, response)
            # As a preprocessing step for another model
            pipeline = make_pipeline(ChemometricsPCA(ncomps=2), LogisticRegression()).fit(x, labels)
            scores = ChemometricsPCA(ncomps=2).fit(self.xmat).scores
            assert_array_equal(pipeline.predict(x), LogisticRegression().fit(scores, labels).predict(scores))
            cross_val_score(pipeline, x, labels, cv=3, error_score='raise')


if __name__ == '__main__':
    unittest.main()
