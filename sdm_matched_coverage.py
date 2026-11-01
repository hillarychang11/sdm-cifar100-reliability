"""Utilities for matched-coverage SDM reliability comparisons."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def restrict_logits(logits, labels, selected_classes):
    """Restrict a multiclass classifier to a fixed subset of classes."""
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    selected = np.asarray(selected_classes, dtype=int)

    if logits.ndim != 2 or labels.shape != (len(logits),):
        raise ValueError("Expected aligned logits and labels")
    if len(np.unique(selected)) != len(selected):
        raise ValueError("selected_classes must be unique")
    if np.any(selected < 0) or np.any(selected >= logits.shape[1]):
        raise ValueError("Selected class outside logit range")

    mask = np.isin(labels, selected)
    subset_logits = logits[mask][:, selected]

    label_map = {int(c): i for i, c in enumerate(selected)}
    subset_labels = np.asarray(
        [label_map[int(y)] for y in labels[mask]],
        dtype=np.int64,
    )

    return mask, subset_logits, subset_labels


def _nll(logits, labels, temperature=1.0):
    logits = np.asarray(logits, dtype=float) / float(temperature)
    labels = np.asarray(labels, dtype=int)

    return float(
        np.mean(
            logsumexp(logits, axis=1)
            - logits[np.arange(len(labels)), labels]
        )
    )


def fit_temperature(logits, labels):
    """Fit one positive scalar temperature by calibration NLL."""
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if logits.ndim != 2 or labels.shape != (len(logits),):
        raise ValueError("Expected aligned logits and labels")

    result = minimize_scalar(
        lambda log_t: _nll(logits, labels, np.exp(log_t)),
        bounds=(-4.0, 4.0),
        method="bounded",
    )

    if not result.success:
        raise RuntimeError("Temperature optimization failed")

    temperature = float(np.exp(result.x))

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid fitted temperature")

    return temperature


def confidence_from_logits(logits, temperature=1.0):
    """Return predictions and maximum softmax probabilities."""
    logits = np.asarray(logits, dtype=float) / float(temperature)

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    return predictions.astype(np.int64), confidence


def threshold_for_count(scores, target_count):
    """Choose a tie-safe threshold whose accepted count is closest to target."""
    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1 or not len(scores):
        raise ValueError("Expected nonempty 1D scores")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    n = len(scores)
    target_count = int(target_count)

    if target_count < 0 or target_count > n:
        raise ValueError("Invalid target count")
    if target_count == 0:
        return np.inf, 0
    if target_count == n:
        return -np.inf, n

    thresholds = np.unique(scores)[::-1]
    counts = np.asarray([
        np.count_nonzero(scores >= threshold)
        for threshold in thresholds
    ])

    distance = np.abs(counts - target_count)

    candidates = np.flatnonzero(distance == distance.min())

    # Prefer the smaller accepted set if ties make exact matching impossible.
    chosen = candidates[np.argmin(counts[candidates])]

    return float(thresholds[chosen]), int(counts[chosen])


def selective_metrics(labels, predictions, accepted):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    accepted = np.asarray(accepted, dtype=bool)

    if not (
        labels.shape == predictions.shape == accepted.shape
        and labels.ndim == 1
    ):
        raise ValueError("Expected aligned 1D arrays")

    correct = labels == predictions
    count = int(accepted.sum())

    return {
        "n": len(labels),
        "accepted": count,
        "coverage": float(accepted.mean()),
        "overall_accuracy": float(correct.mean()),
        "accepted_accuracy": (
            float(correct[accepted].mean())
            if count
            else np.nan
        ),
        "accepted_errors": int((~correct & accepted).sum()),
    }


def evaluate_threshold(labels, predictions, scores, threshold):
    accepted = np.asarray(scores) >= threshold
    result = selective_metrics(labels, predictions, accepted)
    result["threshold"] = float(threshold)
    return result
