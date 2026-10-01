import numpy as np


def softmax(logits, axis=1):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def maximum_softmax_probability(logits):
    probs = softmax(logits)
    return probs.max(axis=1)


def predictive_entropy(logits):
    probs = softmax(logits)
    eps = np.finfo(np.float64).eps
    return -(probs * np.log(probs + eps)).sum(axis=1)