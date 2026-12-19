import numpy as np
from scipy.spatial import cKDTree
from sklearn import metrics


def sample_position(scores, resids_ssx):
    """
    Position of each sample in relation to the model: its scores and its distance to the model plane.

    :param scores: Scores of the samples, shape [n_samples, n_comps]
    :param resids_ssx: Residual Sum of Squares of the samples, shape [n_samples]
    :rtype: numpy.ndarray, shape [n_samples, n_comps + 1]
    """
    return np.column_stack([scores, np.sqrt(resids_ssx)])


def in_training(position, training_position):
    """
    Find the samples which were used to fit the model, from the positions given by sample_position.

    :return: Boolean vector, True for the samples in the same position as one of the training samples.
    :rtype: numpy.ndarray, shape [n_samples]
    """
    # Not exactly equal due to rounding errors
    tolerance = 1e-8 * np.sqrt(np.mean(np.sum(training_position ** 2, axis=1)))
    return cKDTree(training_position).query(position)[0] < tolerance


def explained_per_variable(data, residual_ss, total_ss):
    """
    Proportion of the variation of each variable which is explained or predicted by the model.

    :param data: Data matrix, to find the constant variables. These have no variation to explain, so they are NaN.
    :param residual_ss: Residual sum of squares (or PRESS) of each variable.
    :param total_ss: Total sum of squares of each variable.
    :rtype: numpy.ndarray, shape [n_features]
    """
    # Their sum of squares might not be exactly 0, due to rounding errors
    varies = np.any(data != data[0], axis=0)
    explained = np.full(data.shape[1], np.nan)
    explained[varies] = 1 - residual_ss[varies] / total_ss[varies]
    return explained


def suggested_ncomps(q2):
    """
    Number of components after which Q2 stabilizes: the next one increases it by less than 5% of its value, or decreases it.

    :param q2: Q2 of the models with 1, 2, ... components.
    :return: Number of components, or None if Q2 is still increasing with the last one.
    """
    q2 = np.asarray(q2)
    plateau = np.where(np.diff(q2) / np.abs(q2[:-1]) < 0.05)[0]
    return int(plateau[0]) + 1 if plateau.size > 0 else None


def classification_metrics(classes, y, y_pred, class_score):
    """
    Classification metrics. In binary classification the second class (in sorted order) is the positive one,
    for more classes precision, recall and f1 are weighted averages, and there is one ROC curve per class. The Matthews
    correlation coefficient is calculated from the whole confusion matrix (the multiclass form of Gorodkin, 2004), which
    is the usual one when there are 2 classes.

    :param numpy.ndarray classes: Sorted class labels known by the model.
    :param numpy.ndarray y: Vector with the true class labels.
    :param numpy.ndarray y_pred: Vector with the predicted class labels.
    :param numpy.ndarray class_score: Continuous score for the second class, or one column per class if there are more than 2.
    :return: Dictionary with the classification metrics. ROC and AUC are NaN where a class, or all the others,
        are missing from y, as these are not defined in that case.
    :rtype: dict
    """
    # Grid of False positive ratios to standardize the ROC curves
    # All ROC curves will be interpolated to a constant grid
    # This will make it easier to average and compare multiple models, especially during cross-validation
    fpr_grid = np.linspace(0, 1, num=101)

    def class_roc(is_class, score):
        if is_class.all() or not is_class.any():
            return [fpr_grid, np.full_like(fpr_grid, np.nan), np.array([])], np.nan
        fpr, tpr, thresholds = metrics.roc_curve(is_class, score)
        # The area is from the original curve, as the one in the grid is not exact
        return [fpr_grid, np.interp(fpr_grid, fpr, tpr), thresholds], metrics.auc(fpr, tpr)

    if len(classes) == 2:
        averaging = {'pos_label': classes[1]}
        roc_curve, auc_area = class_roc(y == classes[1], class_score.ravel())
    else:
        averaging = {'average': 'weighted'}
        roc_curve, auc_area = map(list, zip(*[class_roc(y == label, class_score[:, idx])
                                              for idx, label in enumerate(classes)]))

    return {'Accuracy': metrics.accuracy_score(y, y_pred), 'AUC': auc_area,
            'ConfusionMatrix': metrics.confusion_matrix(y, y_pred, labels=classes), 'ROC': roc_curve,
            'MisclassifiedSamples': np.where(y != y_pred)[0],
            'Precision': metrics.precision_score(y, y_pred, **averaging),
            'Recall': metrics.recall_score(y, y_pred, **averaging),
            'F1': metrics.f1_score(y, y_pred, **averaging),
            '0-1Loss': metrics.zero_one_loss(y, y_pred), 'MatthewsMCC': metrics.matthews_corrcoef(y, y_pred),
            'ClassPredictions': y_pred}
