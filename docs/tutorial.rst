Using the pyChemometrics objects
--------------------------------

pyChemometrics provides Principal Component Analysis (PCA), Partial Least Squares (PLS) regression, PLS discriminant
analysis and orthogonal PLS models for spectroscopy and metabolomics data (NMR, mass spectrometry, infrared...), with the
validation methods and diagnostics used in chemometrics: scaling options, cross-validation with Q2, permutation tests,
variable importance in projection (VIP), Hotelling T2 and DmodX.

The models wrap the PCA and PLS algorithms of `scikit-learn <https://scikit-learn.org>`_ [Pedregosa2011]_ and follow its conventions
(``fit``, ``transform``, ``predict``, ``score``), so they can be combined with its cross-validation methods.

.. contents:: On this page
   :local:
   :depth: 1

Installation
============

Python 3.12 or later is required.

.. code-block:: bash

    pip install pyChemometrics
    # With plotly, for the interactive version of the plots
    pip install "pyChemometrics[interactive]"

Example data
============

The examples on this page use a small simulated dataset, so that they can be run as they are: 60 spectra with three
signals, one which changes with a treatment, one which changes with the age of the subject, and one which varies without
relation to either.

.. code-block:: python

    import numpy as np
    from pyChemometrics import (ChemometricsScaler, ChemometricsRobustScaler, ChemometricsGLog, ChemometricsPCA,
                                ChemometricsPLS, ChemometricsPLSDA, ChemometricsPLS_Logistic, ChemometricsPLS_LDA,
                                ChemometricsOrthogonalPLS, ChemometricsOrthogonalPLSDA, ChemometricsPLSCanonical)

    rng = np.random.default_rng(0)
    n_samples, n_variables = 60, 200
    ppm = np.linspace(10, 0, n_variables)
    classes = np.repeat(['control', 'treated'], n_samples // 2)
    treated = (classes == 'treated').astype(float)
    age = rng.uniform(20, 70, n_samples)

    def signal(centre):
        return np.exp(-0.5 * ((ppm - centre) / 0.15) ** 2)

    x = (100 * np.outer(1 + 0.3 * treated + rng.normal(0, 0.15, n_samples), signal(3))
         + 80 * np.outer(age / 45 + rng.normal(0, 0.1, n_samples), signal(7))
         + 60 * np.outer(1 + rng.normal(0, 0.3, n_samples), signal(5))
         + rng.normal(0, 1, (n_samples, n_variables)))

Data
====

``x`` is a matrix with one row per sample and one column per variable. ``y`` is a vector or a matrix with one row per
sample: a response for the regression models, and the class of each sample for the classifiers.

Both can be numpy arrays or pandas DataFrames and Series. The results are always numpy arrays, with samples and variables
in the same order as the input. To recover the names:

.. code-block:: python

    import pandas as pd

    frame = pd.DataFrame(x, columns=ppm, index=['sample {0}'.format(i) for i in range(n_samples)])
    model = ChemometricsPCA(ncomps=2).fit(frame)
    scores = pd.DataFrame(model.scores, index=frame.index)
    loadings = pd.DataFrame(model.loadings, columns=model.feature_names_in_)

The index is not used to match the rows of ``x`` and ``y``, which must be in the same order. A model fitted with a
DataFrame only accepts other DataFrames with the same columns, in the same order.

Missing values are not accepted. Impute or remove them before fitting a model.

Scaling and transformations
===========================

Every model scales the data with its own scaler object, given in the ``scaler`` argument of PCA and in ``xscaler``
(and ``yscaler``) of the PLS models. The scaler is trained with the data used to fit the model, and during
cross-validation only with the training set of each round, so the held-out samples never influence it.

:py:class:`~pyChemometrics.ChemometricsScaler` centres each variable on its mean and divides it by its standard
deviation raised to ``scale_power``. The effect of each option on metabolomics data is discussed in [vandenBerg2006]_.

==============  ==========================  ===============================================================
scale_power     Scaling                     When
==============  ==========================  ===============================================================
0               Mean centring only          Variables in the same units, where large signals matter most
0.5             Pareto                      Spectra: reduces the dominance of large signals, without giving
                                            noise the same weight as signals
1 (default)     Unit variance               Variables in different units, or of equal importance
==============  ==========================  ===============================================================

.. code-block:: python

    pca_pareto = ChemometricsPCA(ncomps=2, scaler=ChemometricsScaler(0.5))
    # None is the same as mean centring only. The models always centre the data
    pca_centred = ChemometricsPCA(ncomps=2, scaler=None)

The standard deviation is the population one (dividing by n, as in scikit-learn and numpy). Software which divides by
n - 1 gives scores which differ by a constant factor (sqrt(n / (n - 1)) with unit variance scaling, and its square root
with Pareto scaling); loadings, weights, predictions, R2 and Q2 are the same.

In the PLS models the default for Y is mean centring only (``yscaler=None``). With several Y variables in different
units, use ``yscaler=ChemometricsScaler(1)`` so that they have the same weight.

Robust scaling
~~~~~~~~~~~~~~

:py:class:`~pyChemometrics.ChemometricsRobustScaler` divides by the interquartile range instead, which a few extreme
samples hardly change. The data are still centred on the mean, as PCA and PLS are models of the variation around it.
This only makes the scaling robust: outliers still influence the components of the model.

.. code-block:: python

    pca_robust = ChemometricsPCA(ncomps=2, scaler=ChemometricsRobustScaler())

Generalised logarithm
~~~~~~~~~~~~~~~~~~~~~

:py:class:`~pyChemometrics.ChemometricsGLog` applies a variance stabilising generalised logarithm (glog), for data
where the noise increases with the intensity of the signal. It behaves as a logarithm for large intensities and is
linear for small ones, so it is also defined for zeros and negative values.

The transform is z = ln(x + sqrt(x\ :sup:`2` + lambda)). Lambda is the maximum likelihood estimate of [Durbin2003]_,
calculated from replicate measurements as proposed for NMR metabolomics data in [Parsons2007]_: the value which gives
the smallest variation between replicates after the transform, once this is corrected by its Jacobian so that
different values of lambda can be compared. The estimate is the same as the one obtained by minimising the criterion
of [Parsons2007]_ directly. An offset (the signal measured when there is nothing to detect) is 0 by default, and can be
estimated together with lambda with ``offset=None``.

Its parameter lambda should describe the technical noise, so it is best estimated from replicates, such as quality
control (QC) samples, and then given to the scaler of the model:

.. code-block:: python

    # For illustration only: here the control samples are used as if they were QC samples
    x_qc = x[classes == 'control']
    qc = ChemometricsGLog().fit(x_qc)
    glog = ChemometricsGLog(lam=qc.lambda_, offset=qc.offset_)
    pca_glog = ChemometricsPCA(ncomps=2, scaler=glog)

If the samples were measured in duplicate or triplicate, pass the sample of each measurement as ``groups``, and the
replicates of each sample are used: ``ChemometricsGLog().fit(x, groups=sample_ids)``.

The values have to be passed on as above, because each model trains its own copy of the scaler. With
``ChemometricsPCA(scaler=ChemometricsGLog())`` the parameters are estimated from all the samples given to the model, as
if these were replicates of each other. Biological differences are then taken as noise, and lambda is normally too small.

Principal Component Analysis
============================

:py:class:`~pyChemometrics.ChemometricsPCA` describes the main patterns of variation in ``x``, without using any
information about the samples.

.. code-block:: python

    pca = ChemometricsPCA(ncomps=3, scaler=ChemometricsScaler(0.5))
    pca.fit(x)

    # Scores of the samples used to fit the model, one column per component
    pca.scores
    # Loadings, one row per component
    pca.loadings
    # Scores of other samples, and the data reconstructed from the scores
    new_scores = pca.transform(x[:5])
    reconstructed = pca.inverse_transform(new_scores)

After fitting, the ``modelParameters`` dictionary has:

- ``R2X``: proportion of the variance of ``x`` explained by the model.
- ``R2VX``: the same for each variable.
- ``VarExp`` and ``VarExpRatio``: variance explained by each component, and as a proportion of the total.
- ``SSVX``: sum of squares of each variable, after scaling.
- ``S0``: residual standard deviation of the model, the denominator of the normalised DmodX.

Choosing the number of components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

R2X always increases with the number of components. Q2X, the proportion of the variance predicted in cross-validation,
stops increasing when the new components only describe noise.

.. code-block:: python

    # R2X and Q2X of the models with 1 to 6 components
    pca.scree_plot(x, total_comps=6)
    # The same, repeated with different random splits, to see how much Q2X changes between them
    q2x = pca.repeated_cv(x, total_comps=6, repeats=5)

``scree_plot`` prints the number of components after which Q2X stabilises: the next component increases it by less than
5%, or decreases it.

Cross-validation
~~~~~~~~~~~~~~~~

.. code-block:: python

    pca.cross_validation(x)
    pca.cvParameters['Q2X']

``cross_validation`` fills in the ``cvParameters`` dictionary:

- ``Q2X``: proportion of the variance of the held-out samples which is predicted, 1 - PRESS/SS. PRESS is the sum of the
  squared prediction errors of all the samples when they are held out, and SS the sum of their squared differences to
  the mean of the whole dataset, both in the scale of the training set of each round. It is 0 if the model predicts no
  better than the mean, and negative if it does worse. Each value is predicted from the other
  variables of the same sample, so that it is not used to predict itself (the eigenvector method of [Bro2008]_,
  calculated as in [Camacho2012]_).
- ``Q2VX``: the same for each variable. If negative, the variable can't be predicted from the others.
- ``Mean_Loadings`` and ``Stdev_Loadings``: average of the loadings in the cross-validation rounds, and their jackknife
  standard errors (see `Validation`_).
- ``Mean_VarExpRatio_Training`` and ``Stdev_VarExpRatio_Training``: variance explained by each component in the training
  sets.
- ``Rounds``: R2X of the training and of the held-out samples in each round, used by ``plot_cv_metrics``.

With ``outputdist=True`` the values of every round are also kept, under keys starting with ``CV_``. ``bicv=True`` adds
``Q2X_BCV``, from a bi-cross-validation where both samples and variables are held out [Owen2009]_.

Each call replaces the results of the previous one, and fitting the model again removes them.

PLS regression
==============

:py:class:`~pyChemometrics.ChemometricsPLS` relates ``x`` to one or more response variables in ``y``.

.. code-block:: python

    pls = ChemometricsPLS(ncomps=2, xscaler=ChemometricsScaler(0.5))
    pls.fit(x, age)

    predicted_age = pls.predict(x[:5])
    # R2Y of any set of samples
    pls.score(x, age)

The parameters of the model are attributes of the object, with one column per component:

=================  ==========================================================================================
Attribute          Content
=================  ==========================================================================================
``scores_t``       Scores of X, T = XW*
``scores_u``       Scores of Y
``weights_w``      Weights of X, the directions with the largest covariance with Y
``weights_c``      Weights of Y
``loadings_p``     Loadings of X, in X = TP' + E
``loadings_q``     Loadings of Y, in Y = TQ' + F
``rotations_ws``   W* = W(P'W)\ :sup:`-1`, which gives the scores from the (scaled) X variables
``rotations_cs``   C* = C(Q'C)\ :sup:`-1`, the same for Y
``beta_coeffs``    Regression coefficients, for the scaled data: Y = XB
``b_t``, ``b_u``   Relation between the scores of the two blocks
=================  ==========================================================================================

The weights and loadings of a component after the first describe what is left of the data after removing the previous
ones. ``rotations_ws`` and ``beta_coeffs`` refer to the original (scaled) variables.

The scores of other samples are obtained with ``transform``:

.. code-block:: python

    t_scores = pls.transform(x[:5])
    # The U scores need both blocks, as they are calculated after removing from Y what the previous components explain
    t_scores, u_scores = pls.transform(x[:5], age[:5])

``modelParameters`` has:

- ``R2Y``: proportion of the variance of Y explained by the model.
- ``R2X``: proportion of the variance of X **which can be predicted from Y**. This is not the variance of X described
  by the components, see below.
- ``R2VY``, ``R2VX``: the same for each variable.
- ``SSY``, ``SSX``: total sum of squares of each block, after scaling. ``SSVX``: of each X variable.
- ``SSYcomp``, ``SSXcomp``: residual sum of squares of the models with 1, 2, ... components.
- ``S0X``: residual standard deviation of X, the denominator of the normalised DmodX.

Prediction in both directions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The model predicts each block from the other. Y is predicted from X with the regression coefficients, and X from Y
through the scores of Y, X = U b\ :sub:`u` P':

.. code-block:: python

    predicted_x = pls.predict(y=age[:5])
    # R2X: how well X is predicted from Y
    pls.score(x, age, block_to_score='x')

``R2X`` and ``Q2X`` measure this prediction. With a single Y variable only one direction of X can be predicted, so they
are usually low even for a good model. The proportion of X described by the components, which is what other software
calls R2X, is shown by ``plot_explained_variance``.

``transform(y=...)`` returns the projection of Y used for this prediction (YC*), which is not the same as the U scores.

Variable importance
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    vip = pls.VIP()

``VIP`` is the variable importance in projection [Wold1993]_: the squared weights of each variable, with each component weighted by
the variance of Y that it explains. It is scaled to a mean square of 1, so variables above 1 are more important than the
average. With several Y variables it is for the whole Y block. Its jackknife standard errors are in
``cvParameters['Stdev_VIP']`` after cross-validation.

Choosing the number of components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # R2Y and Q2Y of the models with 1 to 5 components
    result = pls.scree_plot(x, age, total_comps=5)
    # Repeated double cross-validation
    result = pls.double_cross_validation(x, age, total_comps=5, repeats=3)
    result['Suggested_ncomps']

``double_cross_validation`` is the repeated double cross-validation of [Filzmoser2009]_. ``scree_plot`` is faster, but the Q2Y of the chosen model can be optimistic, because the same samples were used to choose
it. In the double cross-validation the samples used to calculate Q2Y are never used to choose the number of components,
so its Q2Y is the one to report. To use the suggestion, set ``pls.ncomps`` and fit the model again.

Cross-validation and permutation test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    pls.cross_validation(x, age)
    pls.cvParameters['Q2Y']

    null, pvalues = pls.permutation_test(x, age, nperms=50)
    pvalues['Q2Y']

``cvParameters`` has:

- ``Q2Y``: proportion of the variance of Y predicted in the held-out samples, 1 - PRESS/SS. PRESS is the sum of the
  squared prediction errors of all the samples when they are held out, and SS the sum of their squared differences to
  the mean of the whole dataset, both in the scale of the training set of each round. It is 0 if the model predicts no
  better than the mean, and negative if it does worse.
- ``Q2X``: the same for X predicted from Y.
- ``Q2VY``, ``Q2VX``: the same for each variable.
- ``Mean_`` and ``Stdev_`` of each model parameter (``Loadings_p``, ``Loadings_q``, ``Weights_w``, ``Weights_c``,
  ``Rotations_ws``, ``Rotations_cs``, ``Beta``, ``VIP``): average in the cross-validation rounds, and jackknife standard
  error.
- ``MeanR2Y_Training``, ``MeanR2Y_Test`` and the same for X: average R2 of the training and of the held-out samples in
  each round, with their standard deviations (``StdevR2Y_Training``...). The R2 of the held-out samples of a round is
  1 - PRESS/SS for those samples only, with SS around the mean of the training samples of that round, so that nothing
  from the held-out samples is used. Unlike Q2Y, it is one value per round, and their average is not equal to Q2Y.
- ``Rounds``: the values of each round, used by ``plot_cv_metrics``.
- ``Held_Out_Scores_t``: T scores of each sample when it was held out, averaged if this happened more than once.

The permutation test fits and cross-validates the model with Y in a random order, many times. The p-value is the
proportion of those models with a Q2Y at least as high as the real one, (number + 1) / (nperms + 1), which is never 0
[Phipson2010]_. Use 1000
permutations or more for a result to report; 50 are used here to keep the example fast. ``null`` has the values of all
the permuted models, and those of the real model under ``null['Observed']``.

Classification
==============

The classifiers take the class of each sample as ``y``: a vector of labels (numbers or text), or a dummy matrix with one
column per class and a single 1 per row.

.. code-block:: python

    plsda = ChemometricsPLSDA(ncomps=2, xscaler=ChemometricsScaler(0.5))
    plsda.fit(x, classes)

    plsda.classes_
    predicted_class = plsda.predict(x[:5])
    # Accuracy of any set of samples
    plsda.score(x, classes)

Three classifiers share the same PLS model and differ in how the class is decided. PLS discriminant analysis is
described in [Barker2003]_ and [Brereton2014]_, and its validation with cross-validation and permutation tests in
[Westerhuis2008]_ and [Szymanska2012]_.

- :py:class:`~pyChemometrics.ChemometricsPLSDA`: with 2 classes, these are coded as 0 and 1 (in sorted order), and a
  sample is assigned to the second one if its predicted value is above 0.5. With more classes, Y is a dummy matrix and
  each sample gets the class with the closest mean in the scores.
- :py:class:`~pyChemometrics.ChemometricsPLS_Logistic`: logistic regression on the T scores.
- :py:class:`~pyChemometrics.ChemometricsPLS_LDA`: discriminant analysis on the T scores. The default is quadratic
  discriminant analysis; pass ``da_algorithm=LinearDiscriminantAnalysis`` (from scikit-learn) for the linear one.

They have the attributes of ``ChemometricsPLS``, plus ``classes_`` and ``n_classes``. ``modelParameters`` has two parts:

- ``modelParameters['PLS']``: ``R2Y``, ``R2X``, ``SSY``, ``SSX``, ``SSVX``, ``SSYcomp``, ``SSXcomp`` and ``S0X``, as in
  ``ChemometricsPLS``, for the numeric coding of the classes.
- ``modelParameters['DA']`` (``'Logistic'`` for the logistic classifier): ``Accuracy``, ``Precision``, ``Recall``,
  ``F1``, ``MatthewsMCC``, ``0-1Loss``, ``AUC``, ``ROC``, ``ConfusionMatrix``, ``ClassPredictions`` and
  ``MisclassifiedSamples``.

These are for the samples used to fit the model, and are always better than what can be expected for new samples. The
values to report are those of the cross-validation:

.. code-block:: python

    from sklearn.model_selection import StratifiedKFold

    plsda.cross_validation(x, classes, cv_method=StratifiedKFold(7, shuffle=True, random_state=0))
    plsda.cvParameters['DA']['Mean_Accuracy']
    plsda.cvParameters['PLS']['Q2Y']

    null, pvalues = plsda.permutation_test(x, classes, nperms=50)
    pvalues['AUC']

``cvParameters['PLS']`` has the same content as for ``ChemometricsPLS``, and ``cvParameters['DA']`` the mean and standard
deviation between rounds, for the held-out samples, of ``Accuracy``, ``Precision``, ``Recall``, ``f1``, ``MCC``,
``0-1Loss``, ``AUC`` and the ROC curve (``Mean_ROC``, ``Stdev_ROC``). The permutation test gives p-values for ``Q2Y``,
``AUC``, ``f1`` and ``Accuracy``.

The default is a random 7-fold cross-validation. Every training set must have samples of all the classes; with small or
unbalanced classes use a stratified method, as above.

With more than 2 classes the precision, recall and F1 are averages of those of each class, weighted by its number of
samples, and there is one AUC and one ROC curve per class (against all the others). The Matthews correlation is
calculated from the whole confusion matrix, which gives a single value for any number of classes [Gorodkin2004]_.

``scree_plot`` and ``double_cross_validation`` are not available for these three classifiers. To choose the number of
components, compare the cross-validation results of models with different values of ``ncomps``, using the same
``cv_method`` (with a ``random_state``) for all of them.

Orthogonal PLS
==============

:py:class:`~pyChemometrics.ChemometricsOrthogonalPLS` fits an orthogonal PLS model (O-PLS), with the
NIPALS algorithm of [Trygg2002]_ for a single Y variable, and :py:class:`~pyChemometrics.ChemometricsOrthogonalPLSDA`
is its version for 2 classes. With ``ncomps`` components, the model has one predictive component, with the variation of
X which is related to Y, and ``ncomps - 1`` orthogonal components, with systematic variation of X which is not.

.. code-block:: python

    opls = ChemometricsOrthogonalPLSDA(ncomps=3, xscaler=ChemometricsScaler(0.5))
    opls.fit(x, classes)
    opls.cross_validation(x, classes)

The predictions of Y are exactly the same as those of a PLS model with the same number of components, and so are R2Y,
Q2Y and the classification metrics. What changes is the interpretation: everything related to Y is in a single
component, and the orthogonal components can be compared with other known sources of variation (age, batch...).

- ``scores_t``, ``loadings_p``, ``weights_w``, ``rotations_ws``: one column per component, the predictive one first.
- ``t_pred``, ``p_pred``, ``w_pred``: the predictive component.
- ``t_ortho``, ``p_ortho``, ``w_ortho``: the orthogonal components.
- ``beta_coeffs``: regression coefficients.
- ``scores_u``, ``weights_c``, ``b_u``, ``b_t``: Y scores, Y weight and the relation between the predictive scores of X
  and Y.

The scores of the predictive component always increase with Y (from the first to the second class, in sorted order), so
its sign is not arbitrary. ``remove_orthogonal(x)`` returns the data without the orthogonal variation.

``scree_plot`` helps to choose the number of orthogonal components, from the R2Y and Q2Y of the models with 0, 1, ... of
them. It also returns how much of X is described by the predictive and by the orthogonal components in each model:

.. code-block:: python

    result = opls.scree_plot(x, classes, total_comps=4)
    result['Suggested_ncomps']

Variable importance
~~~~~~~~~~~~~~~~~~~

``VIP()`` is the variable influence on projection for orthogonal PLS models (the VIP4 of
[GalindoPrieto2014]_), calculated with the normalised loadings and the variation of both X and Y explained by
each component.

.. code-block:: python

    vip_total = opls.VIP()
    vip_predictive = opls.VIP('predictive')
    vip_orthogonal = opls.VIP('orthogonal')

``VIP('predictive')`` shows the variables related to Y, and ``VIP('orthogonal')`` those with systematic variation which is
not. Each of the three has a mean square of 1, so values above 1 are more important than the average for that part of the
model. A model without orthogonal components has no orthogonal VIP (it is 0 for all the variables).

Plots and tests
~~~~~~~~~~~~~~~

.. code-block:: python

    # Predictive scores against the first orthogonal component
    opls.plot_scores(color=classes, orthogonal_component=1)
    # Loadings of the predictive component, and of the second orthogonal one
    opls.plot_model_parameters('p_pred', xaxis=ppm)
    opls.plot_model_parameters('p_ortho', orthogonal_component=2, xaxis=ppm)
    # VIP of the predictive component, with 2 jackknife standard errors
    opls.plot_model_parameters('VIP_pred', cross_val=True, xaxis=ppm)
    # S-plot of the predictive component
    opls.plot_splot()

    result = opls.permutation_test(x, classes, nperms=50)
    opls.plot_permutation_test(result, metric='AUC')

In ``plot_loadings`` and ``plot_explained_variance``, component 0 is the predictive one and 1, 2, ... the orthogonal ones.

The S-plot [Wiklund2008]_ shows, for each variable, its covariance with the predictive scores (the size of its contribution) against its
correlation with them (its reliability). It is meant for mean centred or Pareto scaled data: with unit variance scaling
the covariance is proportional to the correlation, and the points are in a straight line.

R2X and Q2X are for the prediction of X from Y, as in the PLS objects, and only the predictive component contributes to
it. The proportion of X described by each component is in ``modelParameters['R2Xcomp']`` (under ``'PLS'`` for the
classifier).

PLS canonical
=============

:py:class:`~pyChemometrics.ChemometricsPLSCanonical` fits a PLS canonical model (scikit-learn's ``PLSCanonical``,
the PLS mode A with symmetric deflation described in [Wegelin2000]_), which treats the two data blocks in the same way. Each block is deflated with its own scores, X with T and Y with U, so
the same model is obtained if X and Y are exchanged.

.. code-block:: python

    # A second block with 3 variables, for the example
    y_block = np.column_stack([age, treated, x[:, 100]]) + rng.normal(0, 0.1, (n_samples, 3))

    canonical = ChemometricsPLSCanonical(ncomps=2, xscaler=ChemometricsScaler(0.5), yscaler=ChemometricsScaler(1))
    canonical.fit(x, y_block)
    canonical.cross_validation(x, y_block)

    y_predicted = canonical.predict(x)
    x_predicted = canonical.predict(y=y_block)

Each block is predicted from the other through the relation between the scores, Y = T b\ :sub:`t` Q' and
X = U b\ :sub:`u` P'. R2Y, Q2Y, R2X and Q2X are for these predictions. They are usually lower than those of a PLS
regression, which is fitted to predict Y: use the canonical model to describe what the two blocks have in common, and
the regression to predict one of them. The ``predict`` method of scikit-learn's ``PLSCanonical`` is a different
calculation, and its results should not be compared with these.

It has all the methods of ``ChemometricsPLS`` (cross-validation, permutation test, ``scree_plot``, VIP, DmodX and the
plots). There can't be more components than variables in the smaller block, so with a single Y variable there is only
one, and the model is then the first component of the PLS regression. ``algorithm='svd'`` can be given to obtain exactly
the same model whatever the order of the blocks; the default (NIPALS) agrees up to the tolerance of its iterations.

Plots
=====

All the models have these plots, in a static version (matplotlib) and an interactive one (plotly), where it is possible
to zoom and to see the name and values of each point.

.. code-block:: python

    ax = pca.plot_scores(color=classes)
    ax.figure.savefig('scores.pdf')

    figure = pca.plot_scores(color=classes, labels=frame.index, interactive=True)
    figure.write_html('scores.html')

The static plots return the matplotlib axes and the interactive ones a plotly figure. Components start from 0, as in the
arrays with the scores and loadings. To combine several static plots in the same figure, use the ``ax`` argument.

Scores
~~~~~~

.. code-block:: python

    # With the Hotelling T2 limit: about 5% of the samples are expected outside of it
    pca.plot_scores([0, 1], color=age, color_label='Age', alpha=0.05)
    # Only for PLS: scores of Y, and the relation between the scores of X and Y in the first component
    pls.plot_scores(scores='u')
    pls.plot_scores(0, scores='tu')
    # Only for PLS: each sample as seen by the models which didn't use it
    plsda.plot_scores(color=classes, held_out=True)

With many variables, the T scores of a PLS model can separate the classes even in random data. The held-out scores don't
have this problem, and need ``cross_validation`` to be run first. The U scores of each component are from the part of Y
which was not explained by the previous ones, so with a single Y variable u1 is proportional to Y, and the others to its
residuals.

Loadings and other parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``plot_loadings`` draws the loadings according to the type of data:

.. code-block:: python

    # NMR, colored by the correlation with the component. back_scale recovers the shape of the spectra after scaling
    pca.plot_loadings(0, kind='nmr', xaxis=ppm, back_scale=True)
    # Other spectra
    pca.plot_loadings(0, kind='spectrum', xaxis=ppm)
    # Variables with the largest loadings, with 2 jackknife standard errors
    pca.plot_loadings(0, kind='bar', top=20, cross_val=True)
    # One component against the other
    pca.plot_loadings([0, 1], kind='scatter')
    # Only for PLS: other parameters ('w', 'ws', 'beta', 'VIP')
    pls.plot_loadings(kind='nmr', parameter='VIP', xaxis=ppm)

For LC-MS features, ``kind='lcms'`` draws a map with the retention time (``xaxis``) and m/z (``yaxis``) of each variable.

Variance explained and cross-validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    from sklearn.model_selection import RepeatedKFold

    pls.plot_explained_variance()
    pls.cross_validation(x, age, cv_method=RepeatedKFold(n_splits=7, n_repeats=3, random_state=0))
    pls.plot_cv_metrics()
    pls.plot_cv_metrics(['R2Y'])

``plot_explained_variance`` shows how much of X (and Y) is described by each component in the samples used to fit the
model. To choose the number of components use ``scree_plot`` instead. ``plot_cv_metrics`` has one point per round, for
the training and for the held-out samples: if they are very different the model is overfitted.

Permutation test and ROC curves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    result = plsda.permutation_test(x, classes, nperms=50)
    plsda.plot_permutation_test(result, 'Q2Y')
    # Only for classifiers
    plsda.plot_permutation_test(result, 'AUC')
    plsda.plot_roc()

The ROC curves are from the held-out samples: the mean of the cross-validation rounds and its standard deviation. With
more than 2 classes, there is one curve for each class against all the others.

The other plots, only static, are ``plot_model_parameters``, ``plot_dmodx`` and ``plot_leverages``.

Validation
==========

Cross-validation methods
~~~~~~~~~~~~~~~~~~~~~~~~

The default is a 7-fold cross-validation with the samples in a random order, so the results change slightly each time.
Any scikit-learn cross-validation object can be given as ``cv_method``, and one with a ``random_state`` makes the results
reproducible:

.. code-block:: python

    from sklearn.model_selection import KFold, LeaveOneOut, ShuffleSplit

    pls.cross_validation(x, age, cv_method=KFold(7, shuffle=True, random_state=0))
    pls.cross_validation(x, age, cv_method=LeaveOneOut())
    # Monte Carlo cross-validation
    pls.cross_validation(x, age, cv_method=ShuffleSplit(n_splits=20, test_size=0.2, random_state=0))

The permutation tests use the global random generator of numpy, so call ``np.random.seed`` before them to repeat a
result.

Replicates and repeated measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the data have replicates, or several samples from the same subject, use the ``groups`` argument to keep them together.
Otherwise each sample is predicted by a model which already has its replicates, Q2 and the accuracy are too optimistic,
and the p-values of the permutation test are too small.

.. code-block:: python

    from sklearn.model_selection import StratifiedGroupKFold

    # As if each subject had been measured twice
    subject = np.repeat(np.arange(n_samples // 2), 2)

    # 7-fold by default
    plsda.cross_validation(x, classes, groups=subject)
    # or any other method which keeps the groups together
    plsda.cross_validation(x, classes, cv_method=StratifiedGroupKFold(5), groups=subject)
    null, pvalues = plsda.permutation_test(x, classes, nperms=50, groups=subject)

``groups`` is accepted by ``cross_validation``, ``scree_plot``, ``repeated_cv``, ``double_cross_validation`` and
``permutation_test``. In the permutation test whole groups exchange their Y values, so all the samples of a group must
have the same Y.

Uncertainty of the model parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``Stdev_`` values of the loadings, weights, coefficients and VIP in ``cvParameters`` are jackknife standard errors
[Martens2000]_, calculated from the differences between the models of
the cross-validation rounds and the model of all the samples. Use them as the uncertainty of each value: a loading
smaller than about twice its standard error is not distinguishable from 0. The ``Stdev`` values of the performance
metrics (R2, accuracy, AUC...) are standard deviations between rounds.

Outlier detection
=================

.. code-block:: python

    # Samples outside of the Hotelling T2 limit, in the plane of the components
    pca.outlier(x, measure='T2', alpha=0.05)
    # Samples too far from that plane
    pca.outlier(x, measure='DmodX', alpha=0.05)

    radii = pca.hotelling_T2(comps=[0, 1], alpha=0.05)
    distance = pca.dmodx(x)
    leverage = pca.leverages()
    pca.plot_dmodx(x)

``outlier`` returns the position of the samples beyond the limit, and can be used with the samples of the model or with
new ones. The two measures are complementary:

- **Hotelling T2** finds samples with extreme scores: they follow the patterns of the model, but more strongly than the
  others. ``hotelling_T2`` returns the radii of the ellipse drawn in ``plot_scores``.
- **DmodX** is the distance of a sample to the model, from its residuals: it finds samples with variation which the
  components don't describe. It is normalised by the residual standard deviation of the model, so values around 1 are
  typical. The definition and its critical value are those of [Eriksson2013]_.

With the default ``alpha=0.05``, about 5% of the samples are beyond each limit even when there is nothing wrong with
them. A sample is not an outlier to remove because it is flagged: look at why it is different first.

.. warning::

    The DmodX limit is too strict for new samples when the model was fitted with few samples. In simulations with normal
    data, about 5% of new samples are flagged with 200 training samples, 10% with 40, and more than 20% with 15. The
    Hotelling T2 limit doesn't have this problem.

``leverages`` is the influence of each sample on the model, and ``x_residuals`` returns the part of the data which the
model doesn't describe.

Using the models with scikit-learn
==================================

The objects are scikit-learn estimators: they can be cloned, searched over with ``GridSearchCV`` and scored with
``cross_val_score``. ``score`` is R2Y for the regression models and the accuracy for the classifiers.

.. code-block:: python

    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

    accuracy = cross_val_score(ChemometricsPLSDA(ncomps=2), x, classes, cv=StratifiedKFold(5))
    search = GridSearchCV(ChemometricsPLS(), {'ncomps': [1, 2, 3]}, cv=5).fit(x, age)
    search.best_params_

The scaler is part of the model, so it is trained again in each training set and no pipeline is needed for it.

References
==========

.. [Barker2003] Barker, M. and Rayens, W. "Partial least squares for discrimination." Journal of Chemometrics 17 (2003):
   166-173
.. [Brereton2014] Brereton, R.G. and Lloyd, G.R. "Partial least squares discriminant analysis: taking the magic away."
   Journal of Chemometrics 28 (2014): 213-225
.. [Bro2008] Bro, R., Kjeldahl, K., Smilde, A.K. and Kiers, H.A.L. "Cross-validation of component models: a critical look
   at current methods." Analytical and Bioanalytical Chemistry 390 (2008): 1241-1251
.. [Camacho2012] Camacho, J. and Ferrer, A. "Cross-validation in PCA models with the element-wise k-fold (ekf)
   algorithm: theoretical aspects." Journal of Chemometrics 26 (2012): 361-373
.. [Durbin2003] Durbin, B.P. and Rocke, D.M. "Estimation of transformation parameters for microarray data."
   Bioinformatics 19 (2003): 1360-1367
.. [Eriksson2013] Eriksson, L., Byrne, T., Johansson, E., Trygg, J. and Vikström, C. "Multi- and Megavariate Data
   Analysis: Basic Principles and Applications." 3rd edition, MKS Umetrics AB, Malmö (2013)
.. [Filzmoser2009] Filzmoser, P., Liebmann, B. and Varmuza, K. "Repeated double cross validation." Journal of
   Chemometrics 23 (2009): 160-171
.. [GalindoPrieto2014] Galindo-Prieto, B., Eriksson, L. and Trygg, J. "Variable influence on projection (VIP) for
   orthogonal projections to latent structures (OPLS)." Journal of Chemometrics 28 (2014): 623-632
.. [Gorodkin2004] Gorodkin, J. "Comparing two K-category assignments by a K-category correlation coefficient."
   Computational Biology and Chemistry 28 (2004): 367-374
.. [Martens2000] Martens, H. and Martens, M. "Modified Jack-knife estimation of parameter uncertainty in bilinear
   modelling by partial least squares regression (PLSR)." Food Quality and Preference 11 (2000): 5-16
.. [Owen2009] Owen, A.B. and Perry, P.O. "Bi-cross-validation of the SVD and the nonnegative matrix factorization."
   Annals of Applied Statistics 3 (2009): 564-594
.. [Parsons2007] Parsons, H.M., Ludwig, C., Günther, U.L. and Viant, M.R. "Improved classification accuracy in 1- and
   2-dimensional NMR metabolomics data using the variance stabilising generalised logarithm transformation." BMC
   Bioinformatics 8 (2007): 234
.. [Pedregosa2011] Pedregosa, F. et al. "Scikit-learn: machine learning in Python." Journal of Machine Learning Research
   12 (2011): 2825-2830
.. [Phipson2010] Phipson, B. and Smyth, G.K. "Permutation p-values should never be zero: calculating exact p-values when
   permutations are randomly drawn." Statistical Applications in Genetics and Molecular Biology 9 (2010): Article 39
.. [Szymanska2012] Szymańska, E., Saccenti, E., Smilde, A.K. and Westerhuis, J.A. "Double-check: validation of
   diagnostic statistics for PLS-DA models in metabolomics studies." Metabolomics 8 (2012): 3-16
.. [Trygg2002] Trygg, J. and Wold, S. "Orthogonal projections to latent structures (O-PLS)." Journal of Chemometrics 16
   (2002): 119-128
.. [vandenBerg2006] van den Berg, R.A., Hoefsloot, H.C.J., Westerhuis, J.A., Smilde, A.K. and van der Werf, M.J.
   "Centering, scaling, and transformations: improving the biological information content of metabolomics data." BMC
   Genomics 7 (2006): 142
.. [Wegelin2000] Wegelin, J.A. "A survey of Partial Least Squares (PLS) methods, with emphasis on the two-block case."
   Technical Report 371, Department of Statistics, University of Washington (2000)
.. [Westerhuis2008] Westerhuis, J.A. et al. "Assessment of PLSDA cross validation." Metabolomics 4 (2008): 81-89
.. [Wiklund2008] Wiklund, S. et al. "Visualization of GC/TOF-MS-based metabolomics data for identification of
   biochemically interesting compounds using OPLS class models." Analytical Chemistry 80 (2008): 115-122
.. [Wold1993] Wold, S., Johansson, E. and Cocchi, M. "PLS: partial least-squares projections to latent structures." In
   Kubinyi, H. (ed.), 3D QSAR in Drug Design: Theory, Methods and Applications, ESCOM, Leiden (1993): 523-550
