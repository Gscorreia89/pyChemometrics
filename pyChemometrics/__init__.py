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

"""
The pyChemometrics provides objects which wrap pre-existing scikit-learn PCA and PLS algorithms and adds 
model assessment metrics and functions common in the Chemometrics literature.

ChemometricsScaler - Scaler object used in all objects, capable of performing a wide data scaling options seen in the
chemometric and metabonomic literature (mean centering, pareto and unit variance scaling).

ChemometricsRobustScaler - Mean centering, and scaling by the interquartile range instead of the standard deviation.

ChemometricsGLog - Variance stabilising generalised logarithm transform, with parameters estimated from the data. Can be
used as the scaler of any of the models.

ChemometricsPCA - PCA analysis object.

ChemometricsPLS - Object for Partial Least Squares regression analysis and regression quality metrics.

ChemometricsPLSCanonical - PLS canonical, a symmetric model of two data blocks, where each one is deflated with its own
scores and predicted from the other in the same way.

Chemometrics PLSDA - Object for Partial Least Squares Discriminant analysis (PLS followed by transformation of the 
Y prediction into class membership). Supports both 1vs1 and Multinomial classification schemes (although ROC curves
and quality control metrics for Multinomial are still work in progress).

ChemometricsPLS_Logistic - Object for Partial Least Squares followed by logistic regression on the scores. Alternative 
for PLS-DA, where PLS is used as a pre-processing method and Logistic regression to obtain a more formal class 
prediction method.

ChemometricsPLS_LDA - Partial Least Squares followed by Quadratic discriminant analysis on the scores. Similar to
ChemometricsPLS_Logistic.

ChemometricsOrthogonalPLS - Orthogonal PLS regression (O-PLS) of a single Y variable, with one predictive component and
the variation of X unrelated to Y in separate orthogonal components.

ChemometricsOrthogonalPLSDA - Orthogonal PLS discriminant analysis, for 2 classes.
"""
