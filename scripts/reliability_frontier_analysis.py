from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / Path("results/convnext_reliability_two_seed/matched_coverage.csv")
OUT = ROOT / Path("results/week12")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC)

required = {
    "seed",
    "split",
    "method",
    "requested_coverage",
    "risk",
}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

# Keep only corruption evaluations.
d = df[df["split"].str.contains("test_c_", na=False)].copy()

if d.empty:
    raise ValueError("No corruption rows found in matched_coverage.csv")

def corruption_family(split):
    split = str(split).lower()

    if "gaussian_noise" in split:
        return "Gaussian noise"
    if "jpeg_compression" in split:
        return "JPEG compression"
    if "motion_blur" in split:
        return "Motion blur"

    return "Other"

d["corruption_family"] = d["split"].map(corruption_family)

# For every:
#   seed × corruption condition × requested coverage
# find the lowest observed risk.
group_cols = [
    "seed",
    "split",
    "requested_coverage",
]

d["min_risk"] = d.groupby(group_cols)["risk"].transform("min")

# Preserve exact ties.
d["winner"] = (d["risk"] - d["min_risk"]).abs() < 1e-12

winners = d[d["winner"]].copy()

# -------------------------
# 1. Detailed winner rows
# -------------------------
winner_cols = [
    "seed",
    "split",
    "corruption_family",
    "requested_coverage",
    "method",
    "risk",
]

winners[winner_cols].to_csv(
    OUT / "risk_coverage_winners.csv",
    index=False,
)

# -------------------------
# 2. Overall winner counts
# -------------------------
overall = (
    winners.groupby("method")
    .size()
    .rename("wins_including_ties")
    .sort_values(ascending=False)
    .reset_index()
)

overall.to_csv(
    OUT / "risk_coverage_winner_counts.csv",
    index=False,
)

# -------------------------
# 3. Winner counts by corruption family
# -------------------------
by_corruption = (
    winners.groupby(["method", "corruption_family"])
    .size()
    .rename("wins_including_ties")
    .reset_index()
)

pivot = (
    by_corruption.pivot(
        index="method",
        columns="corruption_family",
        values="wins_including_ties",
    )
    .fillna(0)
    .astype(int)
)

pivot.to_csv(
    OUT / "risk_coverage_winners_by_corruption.csv"
)

# -------------------------
# Console summary
# -------------------------
print("\n" + "=" * 70)
print("RISK-COVERAGE WINNER ANALYSIS")
print("=" * 70)

print("\nRows analyzed:", len(d))
print("Unique corruption conditions:", d["split"].nunique())
print(
    "Requested coverage levels:",
    sorted(d["requested_coverage"].dropna().unique().tolist()),
)

print("\nOVERALL WIN COUNTS")
print("-" * 70)
print(overall.to_string(index=False))

print("\nWINS BY CORRUPTION FAMILY")
print("-" * 70)
print(pivot.to_string())

print("\nOUTPUT FILES")
print("-" * 70)

for p in [
    OUT / "risk_coverage_winners.csv",
    OUT / "risk_coverage_winner_counts.csv",
    OUT / "risk_coverage_winners_by_corruption.csv",
]:
    print(p)

print("\nDone.")
