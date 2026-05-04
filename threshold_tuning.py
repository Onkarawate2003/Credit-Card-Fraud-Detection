import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

# ============================================================
# STEP 6: Threshold Tuning for Fraud Detection
# ============================================================

print("=" * 60)
print("STEP 6: Threshold Tuning")
print("=" * 60)

# ------------------------------------------------------------
# Load saved predictions & probabilities from Step 4
# ------------------------------------------------------------
print("\n[1] Loading saved predictions...")
df = pd.read_csv("model_predictions.csv")

y_true        = df['y_true'].values
rf_proba      = df['rf_pred_proba'].values
xgb_proba     = df['xgb_pred_proba'].values

print(f"    Total test samples : {len(y_true)}")
print(f"    Actual fraud cases : {y_true.sum()}")

# ------------------------------------------------------------
# Define threshold range to evaluate
# ------------------------------------------------------------
thresholds = np.arange(0.1, 1.0, 0.05)  # 0.10, 0.15, ..., 0.95

# ------------------------------------------------------------
# Function: Compute metrics at each threshold
# ------------------------------------------------------------
def compute_threshold_metrics(y_true, y_proba, thresholds):
    """
    For each threshold value, convert probabilities to binary labels
    and compute Precision, Recall, and F1 Score.
    """
    results = []
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)  # Apply threshold
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall    = recall_score(y_true, y_pred, zero_division=0)
        f1        = f1_score(y_true, y_pred, zero_division=0)
        results.append({
            'Threshold': round(thresh, 2),
            'Precision': round(precision, 4),
            'Recall'   : round(recall, 4),
            'F1'       : round(f1, 4)
        })
    return pd.DataFrame(results)

# ------------------------------------------------------------
# Compute metrics for both models
# ------------------------------------------------------------
print("\n[2] Computing metrics across thresholds...")
rf_thresh_df  = compute_threshold_metrics(y_true, rf_proba,  thresholds)
xgb_thresh_df = compute_threshold_metrics(y_true, xgb_proba, thresholds)

# ------------------------------------------------------------
# Print threshold tables
# ------------------------------------------------------------
print("\n--- Random Forest: Metrics at Different Thresholds ---")
print(rf_thresh_df.to_string(index=False))

print("\n--- XGBoost: Metrics at Different Thresholds ---")
print(xgb_thresh_df.to_string(index=False))

# ------------------------------------------------------------
# Find Optimal Threshold (maximize F1 Score)
# Rationale: F1 balances precision and recall, ideal for fraud detection.
# We also enforce Recall >= 0.80 to ensure most frauds are caught.
# ------------------------------------------------------------
def find_optimal_threshold(thresh_df, min_recall=0.80):
    """
    Find the threshold that maximizes F1 Score
    while maintaining a minimum recall of min_recall.
    """
    filtered = thresh_df[thresh_df['Recall'] >= min_recall]
    if filtered.empty:
        # Fallback: just pick max F1 if no row meets recall constraint
        best = thresh_df.loc[thresh_df['F1'].idxmax()]
    else:
        best = filtered.loc[filtered['F1'].idxmax()]
    return best

print("\n[3] Identifying optimal thresholds...")
rf_best  = find_optimal_threshold(rf_thresh_df)
xgb_best = find_optimal_threshold(xgb_thresh_df)

print(f"\n  Random Forest  — Optimal Threshold: {rf_best['Threshold']} | "
      f"Precision: {rf_best['Precision']} | Recall: {rf_best['Recall']} | F1: {rf_best['F1']}")
print(f"  XGBoost        — Optimal Threshold: {xgb_best['Threshold']} | "
      f"Precision: {xgb_best['Precision']} | Recall: {xgb_best['Recall']} | F1: {xgb_best['F1']}")

# ============================================================
# PLOT 1: Precision, Recall, F1 vs Threshold — Random Forest
# ============================================================
print("\n[4] Generating threshold tuning plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, name, thresh_df, best, color in zip(
    axes,
    ['Random Forest', 'XGBoost'],
    [rf_thresh_df, xgb_thresh_df],
    [rf_best, xgb_best],
    ['steelblue', 'darkorange']
):
    ax.plot(thresh_df['Threshold'], thresh_df['Precision'], marker='o',
            label='Precision', color='green', linewidth=2)
    ax.plot(thresh_df['Threshold'], thresh_df['Recall'],    marker='s',
            label='Recall',    color='red',   linewidth=2)
    ax.plot(thresh_df['Threshold'], thresh_df['F1'],        marker='^',
            label='F1 Score',  color=color,   linewidth=2)

    # Mark optimal threshold
    ax.axvline(x=best['Threshold'], color='black', linestyle='--', linewidth=1.5,
               label=f"Optimal Threshold = {best['Threshold']}")
    ax.set_title(f'{name}: Precision / Recall / F1 vs Threshold',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Threshold', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

plt.suptitle('Threshold Tuning — Random Forest vs XGBoost', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("threshold_tuning.png", dpi=150)
plt.close()
print("    Saved: threshold_tuning.png")

# ============================================================
# PLOT 2: Precision vs Recall Tradeoff Curve
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, name, thresh_df, best, color in zip(
    axes,
    ['Random Forest', 'XGBoost'],
    [rf_thresh_df, xgb_thresh_df],
    [rf_best, xgb_best],
    ['steelblue', 'darkorange']
):
    ax.plot(thresh_df['Recall'], thresh_df['Precision'],
            color=color, linewidth=2.5, marker='o', markersize=5)

    # Mark optimal point
    ax.scatter(best['Recall'], best['Precision'],
               color='black', s=150, zorder=5,
               label=f"Optimal (thresh={best['Threshold']})")

    # Annotate threshold values on the curve
    for _, row in thresh_df.iterrows():
        ax.annotate(f"{row['Threshold']:.2f}",
                    (row['Recall'], row['Precision']),
                    textcoords="offset points", xytext=(5, 5), fontsize=7, alpha=0.7)

    ax.set_title(f'{name}: Precision vs Recall Tradeoff', fontsize=12, fontweight='bold')
    ax.set_xlabel('Recall (Fraud Detection Rate)', fontsize=11)
    ax.set_ylabel('Precision', fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

plt.suptitle('Precision vs Recall Tradeoff Curve', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("precision_recall_tradeoff.png", dpi=150)
plt.close()
print("    Saved: precision_recall_tradeoff.png")

# ============================================================
# Explanation: How Threshold Impacts Fraud Detection
# ============================================================
print("\n--- How Threshold Impacts Fraud Detection ---")
print("""
  Default Threshold = 0.5:
    The model only flags a transaction as fraud if it is more than
    50% confident. This often misses borderline fraud cases (low Recall).

  Lower Threshold (e.g., 0.2–0.3):
    Flags more transactions as fraud => Higher Recall (catches more fraud).
    But also raises more false alarms => Lower Precision.
    Best when: missing a fraud case is costly (e.g., credit card companies).

  Higher Threshold (e.g., 0.7–0.9):
    Only flags very high-confidence fraud => Higher Precision.
    But misses more real fraud => Lower Recall.
    Best when: false alarms are very disruptive (e.g., blocking legitimate users).

  Optimal Strategy for Fraud Detection:
    Maximize Recall (catch all fraud) while keeping Precision reasonable
    to avoid overwhelming fraud investigation teams with false positives.
""")

print("Threshold tuning complete!")
