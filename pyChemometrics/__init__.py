"""
pyChemometrics provides the multivariate models most used in chemometrics and metabolomics, built on the scikit-learn
PCA and PLS algorithms, with the validation statistics, tests and plots of the chemometric literature.

Scaling and transformations:

- ``ChemometricsScaler``: mean centring, Pareto and unit variance scaling (or any power of the standard deviation).
- ``ChemometricsRobustScaler``: mean centring and scaling by the interquartile range, which is less affected by outliers.
- ``ChemometricsGLog``: variance stabilising generalised logarithm transform, with its parameter estimated from the data.

Models:

- ``ChemometricsPCA``: Principal Component Analysis.
- ``ChemometricsPLS``: PLS regression, of one or several Y variables.
- ``ChemometricsPLSCanonical``: PLS canonical, a symmetric model of two data blocks, where each one is deflated with its
  own scores and predicted from the other in the same way.
- ``ChemometricsOrthogonalPLS``: orthogonal PLS regression (O-PLS) of a single Y variable, with one predictive component
  and the variation of X unrelated to Y in separate orthogonal components.

Classifiers:

- ``ChemometricsPLSDA``: PLS discriminant analysis, for 2 or more classes.
- ``ChemometricsPLS_Logistic``: PLS followed by logistic regression on the scores.
- ``ChemometricsPLS_LDA``: PLS followed by quadratic (default) or linear discriminant analysis on the scores.
- ``ChemometricsOrthogonalPLSDA``: orthogonal PLS discriminant analysis, for 2 classes.

Any of the scalers can be used as the ``xscaler`` or ``yscaler`` of any model. All the models follow the scikit-learn
estimator interface (``fit``, ``transform``, ``predict``, ``score``), and add cross-validation, permutation tests,
outlier detection and plots.
"""

from pyChemometrics.objects.ChemometricsPCA import ChemometricsPCA
from pyChemometrics.objects.ChemometricsPLS import ChemometricsPLS
from pyChemometrics.objects.ChemometricsScaler import ChemometricsScaler
from pyChemometrics.objects.ChemometricsRobustScaler import ChemometricsRobustScaler
from pyChemometrics.objects.ChemometricsGLog import ChemometricsGLog
from pyChemometrics.objects.ChemometricsPLS_Logistic import ChemometricsPLS_Logistic
from pyChemometrics.objects.ChemometricsPLSDA import ChemometricsPLSDA
from pyChemometrics.objects.ChemometricsPLS_LDA import ChemometricsPLS_LDA
from pyChemometrics.objects.ChemometricsOrthogonalPLS import ChemometricsOrthogonalPLS
from pyChemometrics.objects.ChemometricsOrthogonalPLSDA import ChemometricsOrthogonalPLSDA
from pyChemometrics.objects.ChemometricsPLSCanonical import ChemometricsPLSCanonical

__version__ = '0.14.0'

__all__ = ['ChemometricsScaler', 'ChemometricsRobustScaler', 'ChemometricsGLog', 'ChemometricsPCA', 'ChemometricsPLS',
           'ChemometricsPLSCanonical',
           'ChemometricsPLS_Logistic', 'ChemometricsPLSDA', 'ChemometricsPLS_LDA', 'ChemometricsOrthogonalPLS',
           'ChemometricsOrthogonalPLSDA']
