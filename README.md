# pyChemometrics

[![DOI](https://zenodo.org/badge/61749327.svg)](https://zenodo.org/badge/latestdoi/61749327) ![build](https://github.com/Gscorreia89/pyChemometrics/workflows/pyChemometrics/badge.svg?branch=master) ![Python 3.12 to 3.15](https://img.shields.io/badge/python-3.12--3.15-blue.svg) [![codecov](https://codecov.io/gh/gscorreia89/pyChemometrics/branch/master/graph/badge.svg)](https://codecov.io/gh/gscorreia89/pyChemometrics)

### Description
The pyChemometrics package provides implementations of PCA, PLS regression and PLS discriminant 
analysis (PLS-DA) tailored for the analysis of spectroscopy and metabonomic datasets
(especially from Nuclear magnetic resonance spectroscopy and mass spectrometry). 
Some of the common validation metrics and procedures seen in the chemometric and metabonomic literature 
are provided, including different matrix scaling options (mean centring, Pareto and Unit-Variance), 
Leave-one-out-cross-validation (LOOCV), K-Fold cross validation and Monte Carlo CV, calculation of the 
Q2Y and Q2X measures from LOOCV and K-Fold CV, permutation tests and the variable importance for prediction 
(VIP) metric. 

### Documentation and Tutorials
Documentation and information on running the tutorials (Still in progress) can be found in [readthedocs](http://pychemometrics.readthedocs.io/en/stable/).

### Table of contents
The main objects in the package are:

 - ChemometricsScaler: Handles the scaling of the data matrices
 - ChemometricsRobustScaler: Mean centring, with scaling by the interquartile range (not affected by a few outliers)
 - ChemometricsGLog: Variance stabilising generalised logarithm (glog) transform, trained from replicate samples
 - ChemometricsPCA: Principal Component analysis
 - ChemometricsPLS: Partial Least Squares regression
 - ChemometricsPLSDA: Partial Least Squares - Discriminant Analysis
 - ChemometricsPLS_Logistic: Partial Least Squares - Logistic regression using the PLS scores as predictors
 - ChemometricsPLS_LDA: Partial Least Squares - Quadratic discriminant analysis, using the PLS scores as predictors
 - ChemometricsOrthogonalPLS: Orthogonal PLS regression (O-PLS, Trygg and Wold) of a single Y variable
 - ChemometricsOrthogonalPLSDA: Orthogonal PLS - Discriminant Analysis, for 2 classes
 - ChemometricsPLSCanonical: PLS canonical, a symmetric model of two data blocks
 
The data can be numpy arrays or pandas DataFrames and Series. Results are always numpy arrays, with samples and variables in the same
order as the input.

The main objects in this package wrap pre-existing scikit-learn [Principal Component Analysis 
(PCA)](http://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) 
and [Partial Least Squares (PLS) algorithms](http://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html), 
and make use of the [cross-validation and model selection functionality from scikit-learn](http://scikit-learn.org/stable/modules/cross_validation.html#cross-validation).

### Instalation
Python 3.12 or later is required. To install from source, using pip:

    pip install /pyChemometricsDirectory/

Or from Pypi:

    pip install pyChemometrics

The interactive version of the plots requires plotly:

    pip install "pyChemometrics[interactive]"


Installation with pip allows the usage of the uninstall command

    pip uninstall pyChemometrics

### Development
To create a conda environment with the latest supported Python and run the tests:

    conda env create -f environment.yml
    conda activate pychemometrics
    python -m unittest discover
    
### License
All code is provided under a BSD 3-clause license. See LICENSE file for more information.
