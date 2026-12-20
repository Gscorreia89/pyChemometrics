# pyChemometrics

<img src="https://raw.githubusercontent.com/Gscorreia89/pyChemometrics/master/docs/_static/pychemometrics_logo.svg" alt="pyChemometrics logo" width="120" align="right">

[![DOI](https://zenodo.org/badge/github/61749327.svg)](https://doi.org/10.5281/zenodo.1076433) [![build](https://github.com/Gscorreia89/pyChemometrics/actions/workflows/pyChemometrics-test-ci.yml/badge.svg?branch=master)](https://github.com/Gscorreia89/pyChemometrics/actions/workflows/pyChemometrics-test-ci.yml) ![Python 3.12 to 3.15](https://img.shields.io/badge/python-3.12--3.15-blue.svg) [![codecov](https://codecov.io/gh/gscorreia89/pyChemometrics/branch/master/graph/badge.svg)](https://codecov.io/gh/gscorreia89/pyChemometrics) [![Documentation Status](https://readthedocs.org/projects/pychemometrics/badge/?version=latest)](https://pychemometrics.readthedocs.io/en/latest/) [![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://github.com/Gscorreia89/pyChemometrics/blob/master/LICENSE)

### Description
pyChemometrics provides the multivariate models most used in chemometrics and metabolomics, with the scaling options,
validation statistics, tests and plots of the chemometric literature. It is designed for spectroscopy and metabolomics
data, such as those from Nuclear Magnetic Resonance spectroscopy and mass spectrometry.

| | |
|---|---|
| **Scaling** | Mean centring, Pareto and unit variance scaling, robust scaling and the generalised logarithm transform |
| **Models** | PCA, PLS regression, orthogonal PLS (O-PLS) and PLS canonical |
| **Classifiers** | PLS-DA, O-PLS-DA, and PLS followed by logistic regression or discriminant analysis |
| **Validation** | K-Fold, leave-one-out, Monte Carlo and grouped cross-validation, repeated and double cross-validation, Q2X and Q2Y, permutation tests, jackknife confidence intervals |
| **Diagnostics** | VIP (with the predictive and orthogonal parts for O-PLS), regression coefficients, Hotelling T2 and DmodX outlier detection, ROC curves |
| **Plots** | Scores, loadings, explained variance, cross-validation, permutation tests, ROC curves and S-plot, with matplotlib or (optionally) plotly |

The models are built on the [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) and
[PLS](https://scikit-learn.org/stable/modules/cross_decomposition.html) algorithms of scikit-learn and follow its
estimator interface, so they can be used in scikit-learn pipelines and
[model selection tools](https://scikit-learn.org/stable/modules/cross_validation.html).

### Installation
Python 3.12 or later is required.

    pip install pyChemometrics

The interactive version of the plots requires plotly:

    pip install "pyChemometrics[interactive]"

To install from a copy of the source code, run `pip install .` in its directory.

### Quick start

```python
import numpy as np
from pyChemometrics import ChemometricsPLS, ChemometricsScaler

# Example data: 50 samples and 100 variables, the first 20 of them related to y
rng = np.random.default_rng(0)
y = rng.normal(size=50)
x = rng.normal(size=(50, 100))
x[:, :20] += y[:, None]

# PLS regression with 2 components and Pareto scaling of X
pls = ChemometricsPLS(ncomps=2, xscaler=ChemometricsScaler(0.5))
pls.fit(x, y)
pls.modelParameters['R2Y']

# 7-fold cross-validation and permutation test
pls.cross_validation(x, y)
pls.cvParameters['Q2Y']
null, pvalues = pls.permutation_test(x, y, nperms=100)

# Most important variables, new predictions and plots
pls.VIP()
pls.predict(x[:5])
pls.plot_scores()
```

The data can be numpy arrays or pandas DataFrames and Series. Results are always numpy arrays, with samples and
variables in the same order as the input.

### Documentation
The [documentation](https://pychemometrics.readthedocs.io/en/stable/) has a tutorial with examples for every model, and
the reference of all classes and methods.

### Main classes

 - `ChemometricsScaler`: mean centring, Pareto and unit variance scaling
 - `ChemometricsRobustScaler`: mean centring and scaling by the interquartile range (not affected by a few outliers)
 - `ChemometricsGLog`: variance stabilising generalised logarithm (glog) transform
 - `ChemometricsPCA`: Principal Component Analysis
 - `ChemometricsPLS`: Partial Least Squares regression
 - `ChemometricsPLSCanonical`: PLS canonical, a symmetric model of two data blocks
 - `ChemometricsPLSDA`: PLS discriminant analysis
 - `ChemometricsPLS_Logistic`: logistic regression with the PLS scores as predictors
 - `ChemometricsPLS_LDA`: quadratic or linear discriminant analysis with the PLS scores as predictors
 - `ChemometricsOrthogonalPLS`: orthogonal PLS regression (O-PLS, Trygg and Wold) of a single Y variable
 - `ChemometricsOrthogonalPLSDA`: orthogonal PLS discriminant analysis, for 2 classes


### Development
To create a conda environment with the latest supported Python and run the tests:

    conda env create -f environment.yml
    conda activate pychemometrics
    python -m unittest discover
    
### License
All code is provided under a BSD 3-clause license. See LICENSE file for more information.
