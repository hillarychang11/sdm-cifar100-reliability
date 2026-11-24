import numpy as np


def risk_coverage_curve(scores, correct):
    scores = np.asarray(scores)
    correct = np.asarray(correct, dtype=bool)

    order = np.argsort(-scores)
    correct_sorted = correct[order]

    coverage = np.arange(1, len(scores) + 1) / len(scores)
    accuracy = np.cumsum(correct_sorted) / np.arange(1, len(scores) + 1)
    risk = 1.0 - accuracy

    return coverage, risk


def aurc(scores, correct):
    coverage, risk = risk_coverage_curve(scores, correct)
    # Preserve the existing trapezoidal definition across NumPy versions.
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:  # NumPy < 2.0
        integrate = np.trapz
    return integrate(risk, coverage)
