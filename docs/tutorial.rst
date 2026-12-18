Using the pyChemometrics objects
--------------------------------
pyChemometrics is a python 3.5 library for multivariate chemometric data analysis.

The main objects ChemometricsPCA, ChemometricsPLS and ChemometricsPLSDA consist of wrappers for scikit-learn
Principal Component Analysis and Partial Least Squares Regression objects. They have been made to mimic as much as possible
scikit-learn classifiers, from their internal properties, and therefore can be interfaced with other
components of scikit-learn, such as the sklearn::`Pipeline`.

These wrappers contain implementations of various routines and metrics commonly seen in the Chemometric and metabonomic literature.
PRESS and Q2Y estimation, permutation testing, Hotelling T2 for outlier detection of scores, VIP scores for variable importance.
Pareto and Unit-Variance scaling.

Each of these objects uses ChemometricsScaler objects to automatically handle the scaling of the X and Y data matrices.

The data can be numpy arrays or pandas DataFrames and Series. The results are numpy arrays, in the same order as the input.
To recover the names, use for example ``pandas.DataFrame(model.scores_t, index=X.index)`` for the samples, or
``pandas.Series(model.VIP(), index=model.feature_names_in_)`` for the variables. The index is not used to match the rows of X and Y,
which must be in the same order. Models fitted with a DataFrame only accept others with the same columns, in the same order.

Scaling
=======

The :py:class:`~pyChemometrics.ChemometricsScaler` object handles the scaling of the data matrices. The main s
The data is always. The choice of the power determines the type of scaling. For example, scaling_power = 0 performs column centering
only, scaling_power = 1/2 Pareto scaling and scaling_power = 1 UV (Unit Variance scaling or standardisation).

:py:class:`~pyChemometrics.ChemometricsPCA` object. The scaler parameter expects a :py:class:`~pyChemometrics.ChemometricsScaler`
with the default options and Unit-Variance scaling

    pca_model = pyChemometrics.ChemometricsPCA(...)

The pyChemometrics objects contain methods similar to the ones defined in the scikit-learn Transformer, Classifier
and Regressor Mixins, for example, .fit, .transform , .predict and .score.


    pca_model.fit(X)
    # Obtain the scores (T), the lower dimensional representation of data.
    t_scores  = pca_model.transform(X)
    # Obtain the reconstructed dataset from the T scores.
    pca_model.inverse_transform(scores)


With outliers, the :py:class:`~pyChemometrics.ChemometricsRobustScaler` can be used instead. It scales by the interquartile range,
which a few extreme samples hardly change. The data are still centered on the mean, as PCA and PLS are models of the
variation around it. This only makes the scaling robust: outliers still influence the components of the model::

    pca_model = pyChemometrics.ChemometricsPCA(scaler=pyChemometrics.ChemometricsRobustScaler())

Variance stabilising transformation
===================================

The :py:class:`~pyChemometrics.ChemometricsGLog` object applies a generalised logarithm (glog), for data where the noise
increases with the intensity of the signal. Its parameters are estimated from the data, ideally from replicates
such as quality control (QC) samples::

    qc = pyChemometrics.ChemometricsGLog().fit(X_qc)
    glog = pyChemometrics.ChemometricsGLog(lam=qc.lambda_, offset=qc.offset_)
    pca_model = pyChemometrics.ChemometricsPCA(scaler=glog)

If the samples were measured in duplicate or triplicate, these can be used instead of the QC samples::

    qc = pyChemometrics.ChemometricsGLog().fit(X, groups=sample_ids)

The values have to be passed on as above, because the models train their own copy of the scaler. With
``ChemometricsPCA(scaler=ChemometricsGLog())`` the parameters are estimated from all the samples given to the model,
as if these were replicates. Biological differences are then taken as noise, and lambda is normally too small.


Principal Component Analysis
============================
Principal Component Analysis is provided by the :py:class:`~pyChemometrics.ChemometricsPCA` object.

:py:class:`~pyChemometrics.ChemometricsPCA` object. The scaler parameter expects a :py:class:`~pyChemometrics.ChemometricsScaler`
with the default options and Unit-Variance scaling

    pca_model = pyChemometrics.ChemometricsPCA(...)

    pca_model.fit(X)

    t_scores pca_model.transform(X)

    pca_model.inverse_transform(scores)

The scores and loadings obtained for each component upon calling the .fit method are set as atributes of the model.

The modelParameters dictionary contains the following keys:
    - VarExp: Total variance explained by the model, per component
    - VarExpRatio: % of variance explained, per component
    - R2X: The variance explained by the model in the fitting/training set. Calculated using the model residuals.
    - R2VX: The same as R2X, but for each variable.
    - S0: The denominator for calculation of the Normalised DmodX score.

If the data have replicates, or repeated samples from the same subject, use the groups argument to keep them together. Otherwise
Q2X is too optimistic, because each sample is predicted by a model which already has its replicates::

    from sklearn.model_selection import GroupKFold

    # 7-fold by default
    model.cross_validation(x, groups=subject)
    # or any other method which keeps the groups together
    model.cross_validation(x, cv_method=GroupKFold(5), groups=subject)

The groups argument is also available in scree_plot and repeated_cv.

Performing model cross_validation using the :py:class:`~pyChemometrics.ChemometricsPCA.cross_validation()` method
generates another dictionary atribute, cvParameters. These contain the mean and standard deviation values obtained
from the multiple folds or sampling repeats performed the cross-validation, and if cross_validation method was called
with outputdist = True, also the whole distribution obtained by CV for each parameter.
Each call replaces the results of the previous one, and fitting the model again removes them.

The cvParameters dictionary contains these keys:
    - Q2X: The variance predicted by the model in the test sets.
    - Q2VX: The same as Q2X, but for each variable. If negative, the variable can't be predicted from the others.
    - Mean_Loadings: Average loading vectors during cross-validation
    - Stdev_Loadings: Martens jackknife standard error of the loading vectors
    - Rounds: R2X of the training and held-out samples in each round, used by plot_cv_metrics. For the held-out
      samples it is 1 - PRESS/SS, with the SS around the mean of the training samples.

If the outputdist option is set to True when performing cross validation, cvParameters will contain extra keys with
numpy.ndarrays containing all the model parameters (scores, loadings, goodness of fit metrics, etc) obtained for each model fitted
during CV.

The main
The methods provided by these objects
The pyChemometrics objects follow a similar logic Similarly to scikit-learn:

Partial Least Squares Regression
================================
The standard Partial Least Squares object

The scores and loadings obtained for each component upon calling the .fit method are set as atributes of the model.

    - scores_t:
    - scores_u:
    - weights_w:
    - weights_c:
    - loadings_p:
    - loadings_q:
    - rotations_ws:
    - rotations_cs:
    - b_u:
    - b_t:
    - beta_coeffs:

The scores of other samples are obtained with transform::

    t_scores = model.transform(x_new)
    # The U scores need both blocks, as they are calculated after removing from Y what the previous components explain
    t_scores, u_scores = model.transform(x_new, y_new)

For the samples used to fit the model, these are the same as scores_t and scores_u. transform(y=y_new) returns a different
projection of Y (YC*), the one used to predict X from Y in predict(y=y_new), and not the U scores.

The modelParameters dictionary contains the following keys:
    - R2Y: The variance of Y explained by the model. Y can have one or more variables.
    - R2X: The variance of X which can be predicted from Y, and not the variance of X modelled by the components.
    - R2VY, R2VX: The same as R2Y and R2X, but for each variable.
    - SSY, SSX: Total sum of squares.
    - SSVX: Total sum of squares of each X variable, after scaling.
    - SSYcomp, SSXcomp: Residual sum of squares of the models with 1, 2, ... components.
    - S0X: The denominator for calculation of the Normalised DmodX score.

If the data have replicates, or repeated samples from the same subject, use the groups argument of cross_validation to keep
them together, as in PCA.

Two methods help to choose the number of components::

    # R2Y and Q2Y for 1 to 10 components
    result = model.scree_plot(x, y, total_comps=10)
    # Repeated double cross-validation
    result = model.double_cross_validation(x, y, total_comps=10)
    model.ncomps = result['Suggested_ncomps']
    model.fit(x, y)

scree_plot is faster, but the Q2Y of the best model can be optimistic, because the same samples were used to choose it. In the
double cross-validation, the samples used to calculate Q2Y are never used to choose the number of components. Both accept
groups.

A permutation test gives a p-value for Q2Y. With groups, whole groups exchange their Y values, so all the samples of a group must
have the same Y::

    null, pvalues = model.permutation_test(x, y, nperms=1000, groups=subject)

See `Plots`_ for the plots of the model.

Performing model cross_validation using the :py:class:`~pyChemometrics.ChemometricsPLS.cross_validation()` method
generates another dictionary atribute, cvParameters. These contain the mean and standard deviation values obtained
from the multiple folds or sampling repeats performed the cross-validation, and if cross_validation method was called
with outputdist = True, also the whole distribution obtained by CV for each parameter.

The cvParameters dictionary contains these keys:
    - Q2Y: The variance of Y predicted by the model in the test sets.
    - Q2X: The variance of X predicted from Y in the test sets.
    - Q2VY, Q2VX: The same as Q2Y and Q2X, but for each variable.
    - ``Mean_`` and ``Stdev_`` of each model parameter: Average during cross-validation and Martens jackknife standard error.
    - Rounds: R2Y and R2X of the training and held-out samples in each round, used by plot_cv_metrics. For the held-out
      samples these are 1 - PRESS/SS with the SS around the mean of the training samples, so that nothing from the
      held-out samples is used. MeanR2Y_Test and MeanR2X_Test are their averages.
    - Held_Out_Scores_t: T scores of each sample when it was held out, averaged if this happened more than once

If the outputdist option is set to True when performing cross validation, cvParameters will contain extra keys with
numpy.ndarrays containing all the model parameters (scores, loadings, goodness of fit metrics, etc) obtained for each model fitted
during CV.


:py:class:`ChemometricsPLS`

Plots
=====
All the models have these plots, in a static version (matplotlib) and an interactive one (plotly), where it's possible to zoom
and to see the name and values of each point. The interactive version requires ``pip install "pyChemometrics[interactive]"``::

    ax = model.plot_scores(color=classes)
    ax.figure.savefig('scores.pdf')

    figure = model.plot_scores(color=classes, labels=sample_names, interactive=True)
    figure.write_html('scores.html')

Components start from 0, as in the arrays with the scores and loadings. To combine several static plots in the same figure,
use the ax argument.

Scores, with the Hotelling T2 limit::

    model.plot_scores([0, 1], color=classes, alpha=0.05)
    # Only for PLS: scores of Y, and the relation between the scores of X and Y in the first component
    model.plot_scores(scores='u')
    model.plot_scores(0, scores='tu')
    # Only for PLS: each sample as seen by the models which didn't use it
    model.cross_validation(x, y)
    model.plot_scores(color=classes, held_out=True)

With many variables, the T scores of a PLS model can separate the classes even in random data. The held-out scores don't have
this problem. The U scores of each component are from the part of Y which was not explained by the previous ones, so with a single Y
variable u1 is proportional to Y, and the others to its residuals.

Loadings, according to the type of data::

    # NMR, colored by the correlation with the component. back_scale recovers the shape of the spectra after scaling
    model.plot_loadings(0, kind='nmr', xaxis=ppm, back_scale=True)
    # Other spectra
    model.plot_loadings(0, kind='spectrum', xaxis=wavenumber)
    # LC-MS features
    model.plot_loadings(0, kind='lcms', xaxis=retention_time, yaxis=mz)
    # Variables with the largest loadings, with 2 jackknife standard errors
    model.plot_loadings(0, kind='bar', names=metabolites, top=20, cross_val=True)
    # One component against the other
    model.plot_loadings([0, 1], kind='scatter', names=metabolites)
    # Only for PLS: other parameters
    model.plot_loadings(kind='lcms', parameter='VIP', xaxis=retention_time, yaxis=mz)

Variance explained by each component, and performance in each round of cross-validation::

    from sklearn.model_selection import RepeatedKFold

    model.plot_explained_variance()
    model.cross_validation(x, y, cv_method=RepeatedKFold(n_splits=7, n_repeats=10))
    model.plot_cv_metrics()
    model.plot_cv_metrics(['R2Y'])

plot_explained_variance shows how much of X (and Y) is described by each component in the samples used to fit the model. For PLS,
the values for X are not the same as R2X, which is the part of X predicted from Y. To choose the number of components use
scree_plot instead. plot_cv_metrics has one point per round, for the training and for the held-out samples: if they are very
different the model is overfitted.

Permutation test, and ROC curves of the classifiers::

    result = model.permutation_test(x, y, nperms=1000)
    model.plot_permutation_test(result, 'Q2Y')
    # Only for classifiers
    model.plot_permutation_test(result, 'AUC')
    model.plot_roc()

The ROC curves are from the held-out samples: the mean of the cross-validation rounds and its standard deviation. With more than 2
classes, there is one curve for each class against all the others.

The other plots, only static, are plot_model_parameters, plot_dmodx and plot_leverages.

Partial Least Squares - Discriminant Analysis
=============================================

The :py:class:`~pyChemometrics.ChemometricsPLSDA` object shares many features with the :py:class:`ChemometricsPLS` object.

Calling the fit method will fill in these

    - scores_t:
    - scores_u:
    - weights_w:
    - weights_c:
    - loadings_p:
    - loadings_q:
    - rotations_ws:
    - rotations_cs:
    - b_u:
    - b_t:
    - beta_coeffs:
    - logistic_coefs:
    - n_classes:

However, this object expects either a singly Y vector containing, or a dummy matrix. The singly Y vector encoding class membership
is re-coded as a dummy matrix of dimensions [n observations x m classes] as part of the algorithm.

The scores and loadings obtained for each component upon calling the .fit method are set as atributes of the model.

The modelParameters dictionary attributes are contains the following keys:
    The 'PLS' subdictionary contains all the values pertaining to the PLS regression algorithm.
    - R2Y: Total variance explained by the model, per component
    - R2X: % of variance explained, per component
    - SSX:
    - SSY:
    - SSXcomp: The variance explained by the model in the fitting/training set. Calculated using the model residuals.
    - SSYcomp: The denominator for calculation of the Normalised DmodX score.
    The 'DA' subdictionary contains the classification metrics obtained by scoring the class predictions with the known truth.
    - Balanced accuracy:
    - F1 measure:
    - Precision:
    - Recall:
    - ROC curve:
    - AUC:
    - 01-Loss:
    - MCC:

If the data have replicates, or repeated samples from the same subject, use the groups argument to keep them together in the
cross-validation and in the permutation test. Without it, the accuracy is too optimistic and the p-values are too small. This is
the same for ChemometricsPLS_Logistic and ChemometricsPLS_LDA::

    model.cross_validation(x, y, groups=subject)
    null, pvalues = model.permutation_test(x, y, nperms=1000, groups=subject)

In the permutation test, all the samples of a subject must have the same class.

Performing model cross_validation using the :py:class:`~pyChemometrics.ChemometricsPLS.cross_validation()` method
generates another dictionary atribute, cvParameters. These contain the mean and standard deviation values obtained
from the multiple folds or sampling repeats performed the cross-validation, and if cross_validation method was called
with outputdist = True, also the whole distribution obtained by CV for each parameter.

The cvParameters dictionary contains these keys:
    - Mean_Loadings: Average loading vectors during cross-validation
    - Stdev_Loadings: Martens jackknife standard error of the loading vectors

Additionaly, the discriminant analysis also contains the mean and standard deviation parameters for the DA component.
    - Mean_Accuracy:
    - Stdev_Accuracy:

If the outputdist option is set to True when performing cross validation, cvParameters will contain extra keys with
numpy.ndarrays containing all the model parameters (scores, loadings, goodness of fit metrics, etc) obtained for each model fitted
during CV.

Partial Least Squares - Logistic Regression
===========================================

The :py:class:`~pyChemometrics.ChemometricsPLS_Logistic` object shares many features with the :py:class:`ChemometricsPLS` object.

    - scores_t:
    - scores_u:
    - weights_w:
    - weights_c:
    - loadings_p:
    - loadings_q:
    - rotations_ws:
    - rotations_cs:
    - b_u:
    - b_t:
    - beta_coeffs:
    - logistic_coefs:
    - n_classes:

Calling the fit method will fill in these

Partial Least Squares - Linear Discriminant Analysis
====================================================

The :py:class:`~pyChemometrics.ChemometricsPLS_LDA` object shares many features with the :py:class:`ChemometricsPLS_LDA` object.

    - scores_t:
    - scores_u:
    - weights_w:
    - weights_c:
    - loadings_p:
    - loadings_q:
    - rotations_ws:
    - rotations_cs:
    - b_u:
    - b_t:
    - beta_coeffs:
    - logistic_coefs:
    - n_classes:

Calling the fit method will fill in these

Orthogonal Partial Least Squares
================================

The :py:class:`~pyChemometrics.ChemometricsOrthogonalPLS` object fits an orthogonal PLS model (O-PLS, Trygg and Wold,
J. Chemometrics 2002; 16: 119-128) of a single Y variable, and :py:class:`~pyChemometrics.ChemometricsOrthogonalPLSDA`
is its version for 2 classes. With ``ncomps`` components, the model has one predictive component, with the variation of X
which is related to Y, and ``ncomps - 1`` orthogonal components, with systematic variation of X which is not::

    model = ChemometricsOrthogonalPLSDA(ncomps=5, xscaler=ChemometricsScaler(1))
    model.fit(x, classes)
    model.cross_validation(x, classes)

    # Predictive scores against the first orthogonal component
    model.plot_scores(color=classes, orthogonal_component=1)
    # Loadings of the predictive component, and of the second orthogonal one
    model.plot_model_parameters('p_pred', xaxis=ppm)
    model.plot_model_parameters('p_ortho', orthogonal_component=2, xaxis=ppm)
    # S-plot of the predictive component: covariance (size) against correlation (reliability) of each variable
    model.plot_splot()

The S-plot is meant for mean centred or Pareto scaled data. With unit variance scaling, as in this example, the covariance
is proportional to the correlation and the points are in a straight line.

The predictions of Y are exactly the same as those of a PLS model with the same number of components, and so are R2Y,
Q2Y and the classification metrics. What
changes is the interpretation: everything related to Y is in a single component, and the orthogonal components can be
compared with other known sources of variation (age, batch, ...).

    - scores_t, loadings_p, weights_w, rotations_ws: one column per component, the predictive one first
    - t_pred, p_pred, w_pred: the predictive component
    - t_ortho, p_ortho, w_ortho: the orthogonal components
    - beta_coeffs: regression coefficients
    - scores_u, weights_c, b_u, b_t: Y scores, Y weight and the relation between the predictive scores of X and Y

``scree_plot`` helps to choose the number of orthogonal components, from the R2Y and Q2Y of the models with 0, 1, ...
of them. It also returns how much of X is described by the predictive and by the orthogonal components in each model::

    result = model.scree_plot(x, classes, total_comps=6)
    model.ncomps = result['Suggested_ncomps']

The scores of the predictive component always increase with Y (from the first to the second class in sorted order), so
its sign is not arbitrary. ``remove_orthogonal(x)`` returns the data without the orthogonal variation. In ``plot_loadings``
and ``plot_explained_variance``, component 0 is the predictive one.

``VIP()`` is the variable influence on projection for orthogonal PLS models (Galindo-Prieto, Eriksson and Trygg,
J. Chemometrics 2014; 28: 623-632), calculated with the normalised loadings and the variation of both X and Y explained by
each component. ``VIP('predictive')`` shows the variables related to Y, ``VIP('orthogonal')`` those with systematic
variation which is not, and the default is the total. Each of the three has a mean square of 1, so values above 1 are more
important than the average for that part of the model.
They are drawn with ``plot_model_parameters`` or ``plot_loadings``, with the parameters 'VIP', 'VIP_pred' and 'VIP_ortho',
and with their jackknife standard errors if ``cross_val=True``.

``permutation_test`` works as in the PLS objects, and its result can be drawn with ``plot_permutation_test``::

    result = model.permutation_test(x, classes, nperms=1000)
    model.plot_permutation_test(result, metric='AUC')

R2X and Q2X are for the prediction of X from Y, as in the PLS objects, and only the predictive component contributes to it.
The proportion of X described by each component is in ``modelParameters['R2Xcomp']``.

PLS canonical
=============

The :py:class:`~pyChemometrics.ChemometricsPLSCanonical` object fits a PLS canonical model (scikit-learn's
``PLSCanonical``), which treats the two data blocks in the same way. Each block is deflated with its own scores, X with T
and Y with U, so the same model is obtained if X and Y are exchanged::

    model = ChemometricsPLSCanonical(ncomps=3, xscaler=ChemometricsScaler(1), yscaler=ChemometricsScaler(1))
    model.fit(x, y)
    model.cross_validation(x, y)

    y_predicted = model.predict(x)
    x_predicted = model.predict(y=y)

Each block is predicted from the other through the relation between the scores, ``Y = T b_t Q'`` and ``X = U b_u P'``.
R2Y, Q2Y, R2X and Q2X are for these predictions. They are usually lower than those of a PLS regression, which is fitted
to predict Y: use the canonical model to describe what the two blocks have in common, and the regression to predict one
of them. The ``predict`` method of scikit-learn's ``PLSCanonical`` is not the same, and should not be compared with it.

It has all the methods of ``ChemometricsPLS`` (cross-validation, permutation test, scree_plot, VIP, DmodX and the
plots). There can't be more components than variables in the smaller block, so with a single Y variable there is only
one, and the model is then the first component of the PLS regression. ``algorithm='svd'`` can be given to obtain exactly
the same model whatever the order of the blocks; the default (NIPALS) agrees up to the tolerance of its iterations.
