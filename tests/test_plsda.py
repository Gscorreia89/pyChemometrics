import os
import unittest

import numpy as np
import pandas as pds
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.model_selection import KFold

from pyChemometrics import ChemometricsPLSDA


class TestPLSDA(unittest.TestCase):
    """

    Verify the classification specific outputs of the ChemometricsPLSDA object.

    """

    def setUp(self):
        data_dir = os.path.join(os.path.dirname(__file__), 'test_data')
        twoclass = pds.read_csv(os.path.join(data_dir, 'classification_twoclass.csv'))
        multiclass = pds.read_csv(os.path.join(data_dir, 'classification_multiclass.csv'))
        self.y = twoclass['Class'].values
        self.xmat = twoclass.iloc[:, 1::].values
        self.y_multi = multiclass['Class_Vector'].values
        self.y_multi_dummy = multiclass.iloc[:, 1:5].values
        self.xmat_multi = multiclass.iloc[:, 5::].values

    def test_multiclass_label_encoding(self):
        """
        Results must not depend on which values are used to label the classes.
        """
        reference = ChemometricsPLSDA(ncomps=3)
        reference.fit(self.xmat_multi, self.y_multi)
        expected = reference.modelParameters['DA']
        self.assertGreater(expected['Accuracy'], 0.5)

        names = np.array(['a', 'b', 'c', 'd'])
        for labels in (self.y_multi + 1, names[self.y_multi.astype(int)]):
            model = ChemometricsPLSDA(ncomps=3)
            model.fit(self.xmat_multi, labels)
            assert_allclose(model.class_means, reference.class_means)
            self.assertEqual(model.modelParameters['DA']['Accuracy'], expected['Accuracy'])
            assert_allclose(model.modelParameters['DA']['AUC'], expected['AUC'])
            self.assertTrue(np.all(np.isin(model.predict(self.xmat_multi), labels)))
            self.assertEqual(model.score(self.xmat_multi, labels), expected['Accuracy'])

    def test_multiclass_dummy(self):
        """
        Dummy matrix input predicts the column index of each class.
        """
        vector = ChemometricsPLSDA(ncomps=3)
        dummy = ChemometricsPLSDA(ncomps=3)
        vector.fit(self.xmat_multi, self.y_multi)
        dummy.fit(self.xmat_multi, self.y_multi_dummy)
        assert_array_equal(dummy.predict(self.xmat_multi), vector.predict(self.xmat_multi))

    def test_vip_explained_variance(self):
        """
        VIPs weight each component by the Y variance it explains: the drop in residual sum of squares.
        """
        model = ChemometricsPLSDA(ncomps=3)
        model.fit(self.xmat, self.y)
        params = model.modelParameters['PLS']
        explained = -np.diff(np.r_[params['SSY'], params['SSYcomp']])
        expected = np.sqrt(self.xmat.shape[1] * np.dot(model.weights_w ** 2, explained) / explained.sum())
        assert_allclose(model.VIP(), expected)

    def test_cv_scores(self):
        """
        One set of scores per fold, labelled with the samples of that fold.
        """
        cv = KFold(5, shuffle=True, random_state=1)
        model = ChemometricsPLSDA(ncomps=2)
        model.fit(self.xmat, self.y)
        model.cross_validation(self.xmat, self.y, cv_method=cv, outputdist=True)
        params = model.cvParameters['PLS']
        for key in ('CV_TrainScores_t', 'CV_TrainScores_u', 'CV_TestScores_t', 'CV_TestScores_u'):
            self.assertEqual(len(params[key]), 5)
        for fold, (train, test) in enumerate(cv.split(self.xmat)):
            for block in ('t', 'u'):
                assert_array_equal([i for i, _ in params['CV_TrainScores_' + block][fold]], train)
                assert_array_equal([i for i, _ in params['CV_TestScores_' + block][fold]], test)


if __name__ == '__main__':
    unittest.main()
