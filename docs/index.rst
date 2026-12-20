pyChemometrics
--------------

pyChemometrics provides the multivariate models most used in chemometrics and metabolomics (PCA, PLS regression, PLS-DA,
orthogonal PLS and PLS canonical), with the scaling options, validation statistics, tests and plots of the chemometric
literature. It is designed for spectroscopy and metabolomics data, such as those from Nuclear Magnetic Resonance
spectroscopy and mass spectrometry.

The models are built on the PCA and PLS algorithms of `scikit-learn <https://scikit-learn.org>`_ and follow its estimator
interface, so they can be used in scikit-learn pipelines and model selection tools.

.. code-block:: python

    from pyChemometrics import ChemometricsPLS, ChemometricsScaler

    # x: data matrix [samples, variables], y: the variable to predict
    pls = ChemometricsPLS(ncomps=2, xscaler=ChemometricsScaler(0.5))
    pls.fit(x, y)
    pls.cross_validation(x, y)

    pls.modelParameters['R2Y'], pls.cvParameters['Q2Y']
    pls.plot_scores()

.. toctree::
  :maxdepth: 2
  :caption: Contents

  tutorial
  objects

- The :doc:`tutorial <tutorial>` goes through each model with examples that can be run as they are: scaling, fitting,
  choosing the number of components, validation, outlier detection and plots.
- The :doc:`reference <objects>` describes every class, with all its parameters and methods.

Installation
============

Python 3.12 or later is required.

.. code-block:: bash

    pip install pyChemometrics

    # With plotly, for the interactive version of the plots
    pip install "pyChemometrics[interactive]"

The source code and issue tracker are on `GitHub <https://github.com/Gscorreia89/pyChemometrics>`_. The code is provided
under a BSD 3-clause license.

Indices
=======

* :ref:`genindex`
* :ref:`search`
