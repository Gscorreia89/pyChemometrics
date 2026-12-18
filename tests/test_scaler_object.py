import unittest
from fractions import Fraction
from numpy.testing import assert_allclose
import numpy as np
import pandas as pds
import os
from scipy import sparse
from pyChemometrics import ChemometricsScaler

"""

Tests for the ChemometricsScaler object

"""


class TestScalerObject(unittest.TestCase):
    """

    Use a made up dataset

    """

    def setUp(self):
        try:
            regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression.csv'))

        except (IOError, OSError) as ioerr:
            import tests.gen_synthetic_datasets
            regression_problem = pds.read_csv(os.path.join(os.path.dirname(__file__), './test_data/regression.csv'))

        self.mc_scaler = ChemometricsScaler(0)
        self.uv_scaler = ChemometricsScaler(1)
        self.par_scaler = ChemometricsScaler(1 / 2)
        self.y = regression_problem.values[:, 0][np.newaxis].T
        self.xmat = regression_problem.values[:, 1:4]

        self.xmat_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_xmat_mc.csv'),
                                  delimiter=',')
        self.xmat_uv = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_xmat_uv.csv'),
                                  delimiter=',')
        self.xmat_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_xmat_par.csv'),
                                   delimiter=',')

        self.y_mc = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_y_mc.csv'), delimiter=',')
        self.y_uv = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_y_uv.csv'), delimiter=',')
        self.y_par = np.loadtxt(os.path.join(os.path.dirname(__file__), './test_data/scaler_y_par.csv'), delimiter=',')

    def test_scaleVector(self):
        """
        Check that scaling works with arbitrary value between 0 and 1 as expected on a single vector.
        """

        assert_allclose(self.mc_scaler.fit_transform(self.y).squeeze(), self.y_mc)
        assert_allclose(self.uv_scaler.fit_transform(self.y).squeeze(), self.y_uv)
        assert_allclose(self.par_scaler.fit_transform(self.y).squeeze(), self.y_par)

    def test_scaleMatrix(self):
        """
        Check that scaling works with arbitrary value between 0 and 1 as expected on a matrix of m samples by n features.
        """

        assert_allclose(self.mc_scaler.fit_transform(self.xmat), self.xmat_mc)
        assert_allclose(self.uv_scaler.fit_transform(self.xmat), self.xmat_uv)
        assert_allclose(self.par_scaler.fit_transform(self.xmat), self.xmat_par)

    def test_inverseTransformVector(self):
        """
        Test inverse transform of a vector
        """

        self.mc_scaler.fit(self.y)
        self.uv_scaler.fit(self.y)
        self.par_scaler.fit(self.y)

        assert_allclose(self.mc_scaler.inverse_transform(self.y_mc), self.y.squeeze())
        assert_allclose(self.uv_scaler.inverse_transform(self.y_uv), self.y.squeeze())
        assert_allclose(self.par_scaler.inverse_transform(self.y_par), self.y.squeeze())

    def test_inverseTransformMatrix(self):
        """
        Test inverse transform of a matrix
        """

        self.mc_scaler.fit(self.xmat)
        self.uv_scaler.fit(self.xmat)
        self.par_scaler.fit(self.xmat)

        assert_allclose(self.mc_scaler.inverse_transform(self.xmat_mc), self.xmat)
        assert_allclose(self.uv_scaler.inverse_transform(self.xmat_uv), self.xmat)
        assert_allclose(self.par_scaler.inverse_transform(self.xmat_par), self.xmat)

    @staticmethod
    def exact_moments(x):
        """
        Mean and standard deviation of each column, using exact rational arithmetic.
        """
        columns = [[Fraction(float(value)) for value in column] for column in x.T]
        means = [sum(column) / len(column) for column in columns]
        variances = [sum((value - mean) ** 2 for value in column) / len(column) for column, mean in zip(columns, means)]
        return np.array(means, dtype=float), np.sqrt(np.array(variances, dtype=float))

    def test_precision(self):
        """
        Full precision for any input type, including a small variation over a large baseline.
        """
        x = np.random.default_rng(0).normal(size=(300, 5))
        for dtype, data in (('f8', x), ('f8', x + 1e8), ('f8', x * 1e-12), ('f4', x * 1e3 + 1e7), ('f4', x + 100),
                            ('f2', x * 50 + 300)):
            data = data.astype(dtype)
            mean, stdev = self.exact_moments(data)
            for power in (0, 0.5, 1):
                with self.subTest(dtype=dtype, mean=mean[0], power=power):
                    scaler = ChemometricsScaler(power).fit(data)
                    assert_allclose(scaler.mean_, mean, rtol=1e-14)
                    assert_allclose(scaler.scale_, stdev ** power, rtol=1e-13)
                    scaled = scaler.transform(data)
                    self.assertEqual(scaled.dtype, data.dtype)
                    # Rounding of the result is the only error allowed
                    assert_allclose(scaled, (data.astype(float) - mean) / stdev ** power,
                                    rtol=4 * np.finfo(dtype).eps, atol=4 * np.finfo('f8').eps * np.abs(mean).max() / (stdev ** power).min())

    def test_partial_fit(self):
        """
        Same result in batches and at once.
        """
        x = np.random.default_rng(0).normal(size=(300, 5)) * 10 + 50
        for data in (x, x.astype('f4'), sparse.csr_matrix(x), sparse.csr_matrix(x.astype('f4'))):
            kwargs = {'with_mean': not sparse.issparse(data)}
            expected = ChemometricsScaler(0.5, **kwargs).fit(data)
            scaler = ChemometricsScaler(0.5, **kwargs)
            for start, end in ((0, 1), (1, 8), (8, 200), (200, 300)):
                scaler.partial_fit(data[start:end])
            self.assertEqual(scaler.n_samples_seen_, 300)
            assert_allclose(scaler.mean_, expected.mean_, rtol=1e-13)
            assert_allclose(scaler.scale_, expected.scale_, rtol=1e-13)

    def test_constant_features(self):
        """
        Rounding errors in the variance of constant features must not be used for scaling.
        """
        x = np.random.default_rng(0).normal(size=(50, 5))
        constants = [0, 0.1, 1234.567, 1e-9]
        x[:, :4] = constants
        # Real variation, even if small, is not constant
        x[:, 4] = 1000 + x[:, 4] * 1e-6
        for power in (0.5, 1):
            whole = ChemometricsScaler(power).fit(x)
            batches = ChemometricsScaler(power).partial_fit(x[:17]).partial_fit(x[17:])
            positive = ChemometricsScaler(power, with_mean=False).fit(sparse.csr_matrix(x))
            for scaler in (whole, batches, positive):
                assert_allclose(scaler.scale_[:4], 1)
                assert_allclose(scaler.scale_[4], x[:, 4].std() ** power, rtol=1e-6)
            new_sample = x[:1] * 1.01
            assert_allclose(whole.transform(new_sample)[0, :4], np.multiply(constants, 0.01), rtol=1e-6)

    def test_number_of_features(self):
        """
        Data with a different number of variables must be refused, and not broadcasted.
        """
        for fitted, other in ((1, 3), (3, 1), (3, 2)):
            scaler = ChemometricsScaler().fit(self.xmat[:, :fitted])
            for method in (scaler.transform, scaler.inverse_transform, scaler.partial_fit):
                with self.assertRaisesRegex(ValueError, 'features'):
                    method(self.xmat[:, :other])
        # A new fit starts from scratch
        self.assertEqual(scaler.fit(self.xmat[:, :1]).transform(self.xmat[:, :1]).shape, (50, 1))

    def test_input_handling(self):
        """
        The input is only changed with copy=False, and integers are accepted by all methods.
        """
        original = self.xmat.copy()
        scaler = ChemometricsScaler().fit(original)
        scaler.inverse_transform(scaler.transform(original))
        ChemometricsScaler(copy=False).fit(original)
        assert_allclose(original, self.xmat, rtol=0)
        scaled = scaler.transform(original, copy=False)
        self.assertTrue(np.shares_memory(scaled, original))

        integers = np.arange(12).reshape(4, 3)
        assert_allclose(scaler.inverse_transform(integers), scaler.inverse_transform(integers.astype(float)))
        assert_allclose(scaler.inverse_transform(integers[0]), scaler.inverse_transform(integers)[0])

    def test_sparse(self):
        """
        Sparse and dense data give the same results, and any scaler can be fitted again.
        """
        dense = np.where(np.random.default_rng(0).random((50, 4)) > 0.5, np.arange(200).reshape(50, 4), 0.)
        for with_std in (True, False):
            for matrix in (sparse.csr_matrix(dense), sparse.csc_matrix(dense)):
                scaler = ChemometricsScaler(0.5, with_mean=False, with_std=with_std)
                expected = scaler.fit_transform(dense)
                for _ in range(2):
                    scaled = scaler.fit(matrix).transform(matrix)
                    assert_allclose(scaled.toarray(), expected)
                    assert_allclose(scaler.inverse_transform(scaled).toarray(), dense, atol=1e-12)
                assert_allclose(matrix.toarray(), dense)


if __name__ == '__main__':
    unittest.main()
