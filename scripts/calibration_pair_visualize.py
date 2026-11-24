from pathlib import Path
import argparse
import json
import zipfile
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot the saved calibration model pair.")
parser.add_argument('--archive', type=Path, default=ROOT / 'artifacts' / 'calibration_pair.zip')
parser.add_argument('--out', type=Path, default=ROOT / 'results/week12/calibration_pair/figures')
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "Failed: with class 10": Path("failed_A_with10"),
    "Successful: replaces class 10 with 55": Path("successful_B_without10"),
}

def load_rows(path):
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        for line in archive.read(path.as_posix()).decode().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows

def true_probs(rows):
    vals = []
    for r in rows:
        p = np.asarray(r["sdm"], dtype=float)
        y = int(r["label"])
        vals.append(float(p[y]))
    return np.asarray(vals)

def distances(rows):
    return np.asarray([float(r["d"]) for r in rows])

# ---------------------------------------------------------
# 1. TRUE-CLASS PROBABILITY DISTRIBUTION
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.2))

for label, folder in CONFIGS.items():
    rows = load_rows(folder / "calibration_rows.jsonl")
    probs = true_probs(rows)

    xs = np.sort(probs)
    ys = np.arange(1, len(xs)+1) / len(xs)

    ax.plot(xs, ys, linewidth=2, label=label)

ax.axvline(0.51, linestyle="--", linewidth=1.5, label="0.51 threshold")
ax.set_title("Calibration Probability Structure Differs Between Configurations")
ax.set_xlabel("True-class SDM probability")
ax.set_ylabel("Empirical CDF")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()
fig.savefig(
    OUT / "true_class_probability_cdf.png",
    dpi=220,
    bbox_inches="tight"
)
plt.close(fig)

# ---------------------------------------------------------
# 2. DISTANCE CDF
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.2))

for label, folder in CONFIGS.items():
    rows = load_rows(folder / "calibration_rows.jsonl")
    d = distances(rows)

    xs = np.sort(d)
    ys = np.arange(1, len(xs)+1) / len(xs)

    ax.plot(xs, ys, linewidth=2, label=label)

ax.set_title("Failed and Successful Models Have Different Distance Profiles")
ax.set_xlabel("SDM distance (d)")
ax.set_ylabel("Empirical CDF")
ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()
fig.savefig(
    OUT / "distance_cdf_failed_vs_successful.png",
    dpi=220,
    bbox_inches="tight"
)
plt.close(fig)

# ---------------------------------------------------------
# 3. FITTED REGIONS / ALPHA LEVELS
# ---------------------------------------------------------
region_data = {}

for label, folder in CONFIGS.items():
    with zipfile.ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read((folder / "model_artifact" / "manifest.json").as_posix()))

    regions = manifest.get("regions", [])
    alphas = []

    for r in regions:
        if isinstance(r, dict) and "alpha" in r:
            try:
                alphas.append(float(r["alpha"]))
            except Exception:
                pass

    region_data[label] = alphas

fig, ax = plt.subplots(figsize=(8, 5))

labels = list(region_data.keys())
counts = [len(region_data[x]) for x in labels]

bars = ax.bar(labels, counts)

for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        count + 0.1,
        str(count),
        ha="center",
        va="bottom"
    )

ax.set_title("Successful Calibration Produces Fitted Reliability Regions")
ax.set_ylabel("Number of fitted regions")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUT / "fitted_region_counts.png",
    dpi=220,
    bbox_inches="tight"
)
plt.close(fig)

print("\nGenerated:")
for p in sorted(OUT.glob("*.png")):
    print(p)

print("\nRegion alpha values:")
for label, alphas in region_data.items():
    print(label, ":", alphas)
