import numpy as np
from sklearn.cross_decomposition import PLSCanonical

from .ChemometricsPLS import ChemometricsPLS
from .ChemometricsScaler import ChemometricsScaler

__author__ = 'gscorreia89'


class ChemometricsPLSCanonical(ChemometricsPLS, auto_wrap_output_keys=None):
    """

    PLS canonical (PLS mode A, or PLS-W2A), a symmetric model of two data blocks. It wraps the PLSCanonical object of
    scikit-learn, and has the cross-validation, permutation test, diagnostics and plots of ChemometricsPLS.

    The weights are obtained as in PLS regression, but each block is deflated with its own scores, X with T and Y with
    U, so the model is the same if X and Y are exchanged:

        X = TP' + E, with T = XW*, W* = W(P'W)^-1
        Y = UQ' + F, with U = YC*, C* = C(Q'C)^-1

    The T scores are orthogonal to each other, and so are the U scores. Because Y is not deflated with T, the
    weights C and the loadings Q of Y are not the same, as they are in PLS regression.

    Each block is predicted from the other one with the inner relation between the scores, in the same way for both:

        Y = T b_t Q', where U = T b_t
        X = U b_u P', where T = U b_u

    so beta_coeffs is W* b_t Q'. This is not the predict method of scikit-learn's PLSCanonical, which uses W*Q', as if U
    was T. R2Y, Q2Y and R2X, Q2X are for these predictions, and are usually lower than in a PLS regression, which
    is fitted to predict Y: use this model to describe what the two blocks have in common.

    The number of components can't be more than the number of variables of either block, so there is a single one
    with a single Y variable (and the model is then the first component of the PLS regression).

    :param int ncomps: Number of PLS components desired.
    :param xscaler: Scaler object for X data matrix.
    :type xscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param yscaler: Scaler object for the Y data vector/matrix.
    :type yscaler: ChemometricsScaler object, scaling/preprocessing objects from scikit-learn or None.
    :param kwargs pls_type_kwargs: Keyword arguments for scikit-learn's PLSCanonical, such as algorithm='svd'. The defaults
        for NIPALS are tol=1e-12 and max_iter=5000, as in ChemometricsPLS.
    :raise TypeError: If the scaler objects are not Scikit-learn TransformerMixin objects or None.
    """

    _algorithm_type = PLSCanonical

    def __init__(self, ncomps=2, xscaler=ChemometricsScaler(), yscaler=None, **pls_type_kwargs):
        super().__init__(ncomps=ncomps, pls_algorithm=PLSCanonical, xscaler=xscaler, yscaler=yscaler, **pls_type_kwargs)

    def _fit_algorithm(self, x, y, **fit_params):
        super()._fit_algorithm(x, y, **fit_params)
        # Y = Tb_tQ', with T = XW*
        self.beta_coeffs = np.dot(self.rotations_ws, self._scores_to_y())

    def _scores_to_y(self, ncomps=None, b_t=None):
        """

        Matrix M used to predict Y (in the scale of the model) from the T scores of the first components, Y = TM. Here
        Y = UQ' and U = Tb_t, so M is b_tQ'.

        The T scores are orthogonal, so the coefficients of each one in b_t don't depend on the other components, and
        the U scores of the first components are the same whatever their total number: the inner relation of a model
        with less components is the first rows and columns of b_t.
        """
        b_t = self.b_t[:ncomps, :ncomps] if b_t is None else b_t
        return np.dot(b_t, self.loadings_q[:, :ncomps].T)

    def _u_scores(self, scores_t, yscaled):
        """

        U scores of any samples. Y is deflated with its own scores, so these are YC*, and do not depend on T.
        """
        return np.dot(yscaled, self.rotations_cs)
