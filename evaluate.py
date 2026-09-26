"""
The evaluation metrics from Slide 7 of your deck:
  - Risk at matched coverage
  - Area under the risk-coverage curve
  - Accuracy among accepted predictions
  - OOD AUROC and FPR95

Every function takes a "reliability score" (higher = more trustworthy) and
correctness labels -- this is the same convention used by every function
in baselines.py and sdm.py, so you can drop in any method's scores here
without changing this file.
"""

import numpy as np

# numpy >= 2.0 renamed trapz -> trapezoid; support both installed versions.
_trapz = getattr(np, "trapezoid", None) or np.trapz


def risk_coverage_curve(scores, correct, n_points=100):
    """
    scores  : (n,) reliability scores, higher = more confident/reliable
    correct : (n,) bool array, whether the prediction was actually correct

    Returns (coverages, risks): sorted arrays tracing out the curve.
    At each coverage level c, we accept the top-c fraction of scores and
    compute the error rate (risk) among those accepted predictions.
    """
    order = np.argsort(-scores)  # highest confidence first
    sorted_correct = correct[order]

    n = len(scores)
    coverages = np.arange(1, n + 1) / n
    cum_correct = np.cumsum(sorted_correct)
    cum_total = np.arange(1, n + 1)
    risks = 1.0 - (cum_correct / cum_total)

    if n_points is not None and n > n_points:
        idx = np.linspace(0, n - 1, n_points).astype(int)
        coverages = coverages[idx]
        risks = risks[idx]

    return coverages, risks


def area_under_risk_coverage(scores, correct):
    """
    AURC: area under the risk-coverage curve. LOWER is better (less risk
    across the whole range of coverage levels).
    """
    coverages, risks = risk_coverage_curve(scores, correct, n_points=None)
    # Trapezoidal integration over coverage in [1/n, 1].
    return _trapz(risks, coverages)


def risk_at_coverage(scores, correct, target_coverage):
    """Risk (error rate) when accepting exactly the top target_coverage fraction."""
    coverages, risks = risk_coverage_curve(scores, correct, n_points=None)
    idx = np.searchsorted(coverages, target_coverage)
    idx = min(idx, len(risks) - 1)
    return risks[idx]


def accuracy_at_coverage(scores, correct, target_coverage):
    return 1.0 - risk_at_coverage(scores, correct, target_coverage)


def compute_auroc(id_scores, ood_scores):
    """
    Standard AUROC for OOD detection: treats in-distribution (ID) points
    as the "positive" class we want to rank above OOD points, using their
    reliability scores directly (higher score = more likely ID).

    This is a simple O(n log n) rank-based computation, equivalent to
    sklearn.metrics.roc_auc_score but with no extra dependency.
    """
    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])

    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)

    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    sum_ranks_pos = ranks[labels == 1].sum()

    auroc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auroc


def compute_fpr95(id_scores, ood_scores):
    """
    FPR95: the false positive rate (fraction of OOD points incorrectly
    accepted as in-distribution) when the threshold is set so that 95% of
    in-distribution points are correctly accepted. LOWER is better.
    """
    threshold = np.percentile(id_scores, 5)  # 95% of ID scores are above this
    fpr = (ood_scores >= threshold).mean()
    return fpr


def summarize_method(name, scores, correct, ood_scores=None,
                      coverage_targets=(0.8, 0.9)):
    """Prints a one-line summary for a single reliability method."""
    aurc = area_under_risk_coverage(scores, correct)
    line = f"{name:25s} AURC={aurc:.4f}"
    for cov in coverage_targets:
        risk = risk_at_coverage(scores, correct, cov)
        line += f" | risk@{int(cov*100)}%cov={risk:.4f}"

    if ood_scores is not None:
        auroc = compute_auroc(scores, ood_scores)
        fpr95 = compute_fpr95(scores, ood_scores)
        line += f" | OOD AUROC={auroc:.4f} | FPR95={fpr95:.4f}"

    print(line)
    return {
        "aurc": aurc,
        "risks": {cov: risk_at_coverage(scores, correct, cov) for cov in coverage_targets},
        "ood_auroc": compute_auroc(scores, ood_scores) if ood_scores is not None else None,
        "fpr95": compute_fpr95(scores, ood_scores) if ood_scores is not None else None,
    }


if __name__ == "__main__":
    # Smoke test
    rng = np.random.RandomState(0)
    n = 1000
    correct = rng.rand(n) > 0.2
    # Make scores correlated with correctness, so the curve looks sensible.
    scores = correct.astype(float) + rng.randn(n) * 0.3

    summarize_method("Random-ish baseline", scores, correct)

    ood_scores = rng.randn(200) * 0.3 - 0.5  # lower scores, simulating OOD
    summarize_method("With OOD", scores, correct, ood_scores)
