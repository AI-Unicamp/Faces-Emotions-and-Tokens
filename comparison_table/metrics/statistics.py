"""
Paired t-tests between all pairs of models for each objective metric.

Reads the per-chunk CSV produced by evaluate_fine.py, aggregates the metrics per
full test sequence (weighted by number of frames) and prints the model pairs
whose difference is NOT statistically significant (p >= 0.05).

Usage:
    python statistics.py --results_csv results.csv
"""
import argparse
import itertools
import re

import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser(description="Paired t-tests between models")
parser.add_argument("--results_csv", type=str, default="results_final_v2.csv",
                    help="Per-chunk results CSV produced by evaluate_fine.py")
args = parser.parse_args()

# 1. Load the data
df = pd.read_csv(args.results_csv)

# Normalize sample IDs across all models
def normalize_sample_id(s):
    s = re.sub(r"^test_", "", str(s))
    s = re.sub(r"_chunk_\d+$", "", s)
    parts = s.split("_")
    if len(parts) == 6 and parts[-1].isdigit() and len(parts[-1]) <= 4:
        s = "_".join(parts[:-1])
    return s

df["base_sample_id"] = df["sample_id"].apply(normalize_sample_id)

# Metrics analysed
metrics = ["lve", "fdd", "jitter_ratio", "mve", "mav_ratio", "hf_ratio", "tc_ratio"]
metrics = [m for m in metrics if m in df.columns]

# 2. Aggregate metrics per full sequence (weighted by number of frames)
def weighted_avg(group):
    weights = group["num_frames"]
    total_w = weights.sum()
    res = {}
    for m in metrics:
        res[m] = (group[m] * weights).sum() / total_w
    return pd.Series(res)

df_agg = (
    df.groupby(["model_name", "base_sample_id"])[metrics + ["num_frames"]]
    .apply(weighted_avg, include_groups=False)
    .reset_index()
)

models = sorted(df_agg["model_name"].unique())

# Stores the non-significant pairs
non_significant_results = []
all_results = []

# 3. Paired tests
for m in metrics:
    for m1, m2 in itertools.combinations(models, 2):
        df_m1 = df_agg[df_agg["model_name"] == m1].set_index("base_sample_id")[m]
        df_m2 = df_agg[df_agg["model_name"] == m2].set_index("base_sample_id")[m]
        
        paired = pd.concat([df_m1, df_m2], axis=1, keys=[m1, m2]).dropna()
        n_pairs = len(paired)
        
        if n_pairs >= 2:
            diff = paired[m1].mean() - paired[m2].mean()
            t_stat, p_val = stats.ttest_rel(paired[m1], paired[m2])
            
            record = {
                "Metric": m.upper(),
                "Model 1": m1,
                "Model 2": m2,
                "N_pairs": n_pairs,
                "Diff (M1 - M2)": round(diff, 4),
                "p-value": p_val,
                "Significant": p_val < 0.05
            }
            all_results.append(record)
            
            if p_val >= 0.05:
                non_significant_results.append(record)

# 4. Summary of the NON-significant pairs
print("\n" + "=" * 80)
print("📌 SUMMARY: STATISTICALLY NON-SIGNIFICANT PAIRS (p >= 0.05)")
print("   (No statistical evidence of a performance difference between these pairs)")
print("=" * 80)

if non_significant_results:
    df_non_sig = pd.DataFrame(non_significant_results)
    
    # Format the p-value for display
    df_non_sig["p-value"] = df_non_sig["p-value"].apply(lambda p: f"{p:.4f}" if p >= 0.0001 else f"{p:.4e}")
    
    # Drop the boolean column and print
    df_non_sig = df_non_sig.drop(columns=["Significant"])
    print(df_non_sig.to_string(index=False))
else:
    print("No non-significant pair found. All comparisons were statistically significant (p < 0.05).")

print("=" * 80)