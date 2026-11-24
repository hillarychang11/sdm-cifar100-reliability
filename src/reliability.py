"""Pure NumPy reliability diagnostics; higher scores always mean more reliable.

AURC is mean prefix risk with expected ordering within exact score ties.
Threshold policies never split ties. OOD ROC treats ID as positive.
"""
import numpy as np
from scipy.stats import rankdata


def checked(scores, correct):
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct)
    if scores.ndim != 1 or correct.shape != scores.shape or not len(scores):
        raise ValueError('Expected nonempty aligned 1D scores and correctness')
    if not np.isfinite(scores).all() or not np.isin(correct, [0, 1]).all():
        raise ValueError('Scores must be finite and correctness binary')
    return scores, correct.astype(bool)

def calibration_bins(confidence, correct, n_bins=15):
    """Bin probability confidences for calibration diagnostics."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct)

    if (
        confidence.ndim != 1
        or correct.shape != confidence.shape
        or not len(confidence)
    ):
        raise ValueError(
            'Expected nonempty aligned 1D confidence and correctness'
        )

    if not np.isfinite(confidence).all():
        raise ValueError('Confidence must be finite')

    if np.any(confidence < 0) or np.any(confidence > 1):
        raise ValueError('Confidence must be between 0 and 1')

    if not np.isin(correct, [0, 1]).all():
        raise ValueError('Correctness must be binary')

    if n_bins < 1:
        raise ValueError('n_bins must be positive')

    correct = correct.astype(bool)

    # confidence == 1.0 belongs in the final bin.
    bin_ids = np.minimum(
        (confidence * n_bins).astype(int),
        n_bins - 1
    )

    rows = []

    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())

        lower = bin_id / n_bins
        upper = (bin_id + 1) / n_bins

        if count:
            mean_confidence = float(confidence[mask].mean())
            accuracy = float(correct[mask].mean())
        else:
            mean_confidence = float('nan')
            accuracy = float('nan')

        rows.append({
            'bin': bin_id,
            'lower': lower,
            'upper': upper,
            'count': count,
            'mean_confidence': mean_confidence,
            'accuracy': accuracy,
        })

    return rows


def expected_calibration_error(confidence, correct, n_bins=15):
    """Expected calibration error using equal-width confidence bins."""
    rows = calibration_bins(confidence, correct, n_bins)

    total = sum(row['count'] for row in rows)

    ece = 0.0

    for row in rows:
        if row['count']:
            weight = row['count'] / total
            gap = abs(row['accuracy'] - row['mean_confidence'])
            ece += weight * gap

    return float(ece)

def risk_curve(scores, correct):
    scores, correct = checked(scores, correct)
    order = np.argsort(-scores, kind='stable')
    values, errors = scores[order], (~correct[order]).astype(float)
    starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
    sizes = np.diff(np.r_[starts, len(values)])
    group_errors = np.add.reduceat(errors, starts)
    before = np.r_[0., np.cumsum(group_errors)[:-1]]
    within = np.arange(len(values)) - np.repeat(starts, sizes) + 1
    cumulative = np.repeat(before, sizes) + within * np.repeat(group_errors / sizes, sizes)
    counts = np.arange(1, len(values) + 1)
    return counts / len(values), cumulative / counts


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return (float('nan'), float('nan'))
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    half = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return max(0., center-half), min(1., center+half)


def choose_threshold(scores, correct, target=.95, min_accepted=100):
    """Largest empirical calibration coverage meeting target; reject all if absent."""
    scores, correct = checked(scores, correct)
    if not 0 < target <= 1 or min_accepted < 1:
        raise ValueError('Invalid target or minimum accepted count')
    order = np.argsort(-scores, kind='stable')
    sorted_scores, successes = scores[order], np.cumsum(correct[order])
    # Only consider complete tied groups, exactly matching score >= threshold.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores)-1]
    n = ends+1
    valid = (n >= min_accepted) & (successes[ends]/n >= target)
    if not valid.any():
        return dict(threshold=None, target=target, status='unattainable_on_calibration',
                    calibration_accepted=0, calibration_coverage=0., calibration_accuracy=None)
    end = ends[valid][-1]
    return dict(threshold=float(sorted_scores[end]), target=target, status='empirical_target_met',
                calibration_accepted=int(end+1), calibration_coverage=float((end+1)/len(scores)),
                calibration_accuracy=float(successes[end]/(end+1)))


def accepted_mask(scores, policy):
    return np.zeros(len(scores), dtype=bool) if policy['threshold'] is None else np.asarray(scores) >= policy['threshold']


def classification_report(labels, predictions, accepted, num_classes):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    accepted = np.asarray(accepted, dtype=bool)
    if labels.ndim != 1 or not len(labels) or labels.shape != predictions.shape or labels.shape != accepted.shape:
        raise ValueError('Expected aligned nonempty labels, predictions, acceptance')
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError('Class labels must be integers')
    if np.any(labels < 0) or np.any(labels >= num_classes) or np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError('Classification labels must belong to the ID label space')
    matrix = np.zeros((num_classes, num_classes+1), dtype=np.int64)
    np.add.at(matrix, (labels, np.where(accepted, predictions, num_classes)), 1)
    support = matrix.sum(1)
    tp = np.diag(matrix[:, :num_classes])
    predicted = matrix[:, :num_classes].sum(0)
    precision = np.divide(tp, predicted, out=np.full(num_classes, np.nan), where=predicted>0)
    recall = np.divide(tp, support, out=np.full(num_classes, np.nan), where=support>0)
    class_coverage = np.divide(matrix[:, :num_classes].sum(1), support, out=np.full(num_classes, np.nan), where=support>0)
    correct = predictions == labels
    count = int(accepted.sum())
    successes = int((correct & accepted).sum())
    low, high = wilson_interval(successes, count)
    summary = dict(n=len(labels), overall_accuracy=float(correct.mean()), accepted=count,
                   accepted_correct=successes, accepted_errors=count-successes,
                   rejected_correct=int((correct & ~accepted).sum()), rejected_errors=int((~correct & ~accepted).sum()),
                   coverage=float(accepted.mean()), accepted_accuracy=successes/count if count else float('nan'),
                   accuracy_ci_low=low, accuracy_ci_high=high,
                   micro_recall=successes/len(labels), macro_recall=float(np.nanmean(recall)))
    rows = [dict(class_id=i, support=int(support[i]), true_positive=int(tp[i]),
                 false_positive=int(predicted[i]-tp[i]), false_negative=int(support[i]-tp[i]),
                 rejected=int(matrix[i,-1]), precision=float(precision[i]), recall=float(recall[i]),
                 class_coverage=float(class_coverage[i])) for i in range(num_classes)]
    return summary, rows, matrix


def ood_metrics(id_scores, ood_scores):
    """ID positive; FPR95 = OOD acceptance at first ROC point reaching >=95% ID TPR.

    This is a descriptive test ROC operating point, not a calibration policy.
    """
    a, _ = checked(id_scores, np.ones(len(id_scores)))
    b, _ = checked(ood_scores, np.ones(len(ood_scores)))
    scores = np.r_[a, b]
    ranks = rankdata(scores, method='average')
    auroc = (ranks[:len(a)].sum() - len(a)*(len(a)+1)/2) / (len(a)*len(b))
    threshold = np.sort(a)[::-1][int(np.ceil(.95*len(a)))-1]
    return dict(auroc_id_positive=float(auroc), fpr95_ood_acceptance=float(np.mean(b>=threshold)),
                achieved_id_tpr=float(np.mean(a>=threshold)), roc_threshold=float(threshold))


def centroid_fit(features, labels, num_classes):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes)
    if len(counts) != num_classes or np.any(counts == 0):
        raise ValueError('Training reference must contain every class')
    centroids = np.zeros((num_classes, features.shape[1]), dtype=np.float64)
    # Avoid a second full training-feature allocation.
    for start in range(0, len(labels), 4096):
        np.add.at(centroids, labels[start:start+4096], features[start:start+4096])
    return centroids / counts[:, None]


def centroid_score(features, centroids):
    """Negative nearest-class-centroid Euclidean distance in raw feature space."""
    x = np.asarray(features, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    distances = (x*x).sum(1)[:,None] + (c*c).sum(1)[None,:] - 2*x@c.T
    return -np.sqrt(np.maximum(distances.min(1), 0))
