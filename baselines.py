"""
The four baseline reliability methods from your Slide 5 comparison table,
implemented directly from saved logits/features (see extract_features.py).

Each function returns a per-example "confidence" score where HIGHER always
means "more reliable / more trustworthy" -- this shared convention is what
lets evaluate.py build one risk-coverage curve per method without special
casing any of them.
"""

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits, axis=-1):
    z = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def max_softmax_probability(logits):
    """MSP: the simplest, cheapest baseline. Just the top softmax probability."""
    probs = softmax(logits)
    return probs.max(axis=1)


def negative_entropy(logits):
    """
    Higher = lower entropy = more confident. We negate entropy so that,
    consistent with every other method here, higher score = more reliable.
    """
    probs = softmax(logits)
    eps = 1e-12
    entropy = -(probs * np.log(probs + eps)).sum(axis=1)
    return -entropy


def fit_temperature(cal_logits, cal_labels):
    """
    Fits a single scalar temperature T (Guo et al., 2017) by minimizing
    negative log-likelihood on the calibration set. This is the exact
    method from "On Calibration of Modern Neural Networks."
    """
    def nll(T):
        scaled = cal_logits / T
        probs = softmax(scaled)
        eps = 1e-12
        true_probs = probs[np.arange(len(cal_labels)), cal_labels]
        return -np.log(true_probs + eps).mean()

    # T must be positive; search in a wide but reasonable range.
    result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return result.x


def temperature_scaled_confidence(logits, temperature):
    probs = softmax(logits / temperature)
    return probs.max(axis=1)


def feature_distance_score(test_features, train_features, k=10):
    """
    A simple, honest version of the "feature distance / energy" baseline
    from Slide 5: average L2 distance to the k nearest training features,
    negated so that higher score = closer = more reliable.

    NOTE: this brute-force nearest-neighbor search is O(n_test * n_train).
    For 10,000 test images against 45,000 training images x 512-dim
    features, this is feasible on a GPU but may be slow on CPU -- reduce
    k or subsample train_features if it's too slow on your machine.
    """
    # Compute pairwise squared L2 distances in batches to control memory.
    scores = np.zeros(len(test_features), dtype=np.float32)
    train_sq = (train_features ** 2).sum(axis=1)  # (n_train,)

    batch_size = 500
    for start in range(0, len(test_features), batch_size):
        end = start + batch_size
        batch = test_features[start:end]  # (b, d)
        batch_sq = (batch ** 2).sum(axis=1, keepdims=True)  # (b, 1)
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        cross = batch @ train_features.T  # (b, n_train)
        dist_sq = batch_sq + train_sq[None, :] - 2 * cross
        dist_sq = np.maximum(dist_sq, 0)  # numerical safety
        dist = np.sqrt(dist_sq)
        k_nearest = np.sort(dist, axis=1)[:, :k]
        avg_dist = k_nearest.mean(axis=1)
        scores[start:end] = -avg_dist  # negate: smaller distance = more reliable

    return scores


if __name__ == "__main__":
    # Quick smoke test with random data, to confirm shapes/behavior before
    # running on real extracted features.
    rng = np.random.RandomState(0)
    logits = rng.randn(20, 100).astype(np.float32)
    labels = rng.randint(0, 100, size=20)

    print("MSP:", max_softmax_probability(logits)[:5])
    print("Neg entropy:", negative_entropy(logits)[:5])

    T = fit_temperature(logits, labels)
    print("Fitted temperature:", T)
    print("Temp-scaled confidence:", temperature_scaled_confidence(logits, T)[:5])

    train_feats = rng.randn(200, 512).astype(np.float32)
    test_feats = rng.randn(20, 512).astype(np.float32)
    print("Feature distance score:", feature_distance_score(test_feats, train_feats)[:5])
