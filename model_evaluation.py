import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ============================================================
# STEP 5: Model Evaluation
# ============================================================

print("=" * 60)
print("STEP 5: Model Evaluation")
print("=" * 60)

# ------------------------------------------------------------
# Load Predictions (saved from Step 4)
# ------------------------------------------------------------
print("\n[1] Loading saved predictions from model_predictions.csv...")
df = pd.read_csv("model_predictions.csv")

y_true         = df['y_true'].values
rf_pred_labels = df['rf_pred_labels'].values
rf_pred_proba  = df['rf_pred_proba'].values
xgb_pred_labels= df['xgb_pred_labels'].values
xgb_pred_proba = df['xgb_pred_proba'].values

print(f"    Total test samples : {len(y_true)}")
print(f"    Actual fraud cases : {y_true.sum()}")

# ============================================================
# METRIC CALCULATION FUNCTION
# ============================================================
def evaluate_model(name, y_true, y_pred, y_proba):
    """Compute and print all key evaluation metrics for a model."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    roc_auc  = roc_auc_score(y_true, y_proba)
    pr_auc   = average_precision_score(y_true, y_proba)
    precision= precision_score(y_true, y_pred, zero_division=0)
    recall   = recall_score(y_true, y_pred, zero_division=0)
    f1       = f1_score(y_true, y_pred, zero_division=0)

    print(f"  ROC-AUC Score         : {roc_auc:.4f}")
    print(f"  PR-AUC Score          : {pr_auc:.4f}")
    print(f"  Precision             : {precision:.4f}")
    print(f"  Recall                : {recall:.4f}")
    print(f"  F1 Score              : {f1:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Non-Fraud', 'Fraud']))

    return {
        'ROC-AUC': roc_auc,
        'PR-AUC' : pr_auc,
        'Precision': precision,
        'Recall'  : recall,
        'F1'      : f1
    }

# ============================================================
# Evaluate Both Models
# ============================================================
print("\n[2] Evaluating models...")
rf_metrics  = evaluate_model("Random Forest", y_true, rf_pred_labels,  rf_pred_proba)
xgb_metrics = evaluate_model("XGBoost",       y_true, xgb_pred_labels, xgb_pred_proba)

# ============================================================
# PLOT 1: Confusion Matrices (side by side)
# ============================================================
print("\n[3] Generating Confusion Matrix plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, name, y_pred in zip(
    axes,
    ['Random Forest', 'XGBoost'],
    [rf_pred_labels, xgb_pred_labels]
):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['Non-Fraud', 'Fraud'],
        yticklabels=['Non-Fraud', 'Fraud'],
        linewidths=1, linecolor='gray'
    )
    ax.set_title(f'Confusion Matrix — {name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)

plt.suptitle('Confusion Matrices: Random Forest vs XGBoost', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: confusion_matrices.png")

# ============================================================
# PLOT 2: ROC Curves (both models on same graph)
# ============================================================
print("[4] Generating ROC Curve plot...")

rf_fpr,  rf_tpr,  _ = roc_curve(y_true, rf_pred_proba)
xgb_fpr, xgb_tpr, _ = roc_curve(y_true, xgb_pred_proba)

plt.figure(figsize=(9, 7))
plt.plot(rf_fpr,  rf_tpr,  color='steelblue', lw=2,
         label=f'Random Forest (AUC = {rf_metrics["ROC-AUC"]:.4f})')
plt.plot(xgb_fpr, xgb_tpr, color='darkorange', lw=2,
         label=f'XGBoost       (AUC = {xgb_metrics["ROC-AUC"]:.4f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier (AUC = 0.50)')
plt.fill_between(rf_fpr,  rf_tpr,  alpha=0.05, color='steelblue')
plt.fill_between(xgb_fpr, xgb_tpr, alpha=0.05, color='darkorange')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate (Recall)', fontsize=12)
plt.title('ROC Curve — Random Forest vs XGBoost', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.close()
print("    Saved: roc_curves.png")

# ============================================================
# PLOT 3: Precision-Recall Curves (both models on same graph)
# ============================================================
print("[5] Generating Precision-Recall Curve plot...")

rf_precision,  rf_recall,  _ = precision_recall_curve(y_true, rf_pred_proba)
xgb_precision, xgb_recall, _ = precision_recall_curve(y_true, xgb_pred_proba)

# Baseline = fraction of positive class
baseline = y_true.sum() / len(y_true)

plt.figure(figsize=(9, 7))
plt.plot(rf_recall,  rf_precision,  color='steelblue', lw=2,
         label=f'Random Forest (PR-AUC = {rf_metrics["PR-AUC"]:.4f})')
plt.plot(xgb_recall, xgb_precision, color='darkorange', lw=2,
         label=f'XGBoost       (PR-AUC = {xgb_metrics["PR-AUC"]:.4f})')
plt.axhline(y=baseline, color='gray', linestyle='--', lw=1.5,
            label=f'Baseline (no skill) = {baseline:.4f}')
plt.fill_between(rf_recall,  rf_precision,  alpha=0.05, color='steelblue')
plt.fill_between(xgb_recall, xgb_precision, alpha=0.05, color='darkorange')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve — Random Forest vs XGBoost', fontsize=14, fontweight='bold')
plt.legend(loc='upper right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("pr_curves.png", dpi=150)
plt.close()
print("    Saved: pr_curves.png")

# ============================================================
# FINAL COMPARISON TABLE
# ============================================================
print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)
metrics_df = pd.DataFrame({
    'Metric'        : ['ROC-AUC', 'PR-AUC', 'Precision', 'Recall', 'F1 Score'],
    'Random Forest' : [rf_metrics['ROC-AUC'],  rf_metrics['PR-AUC'],
                       rf_metrics['Precision'], rf_metrics['Recall'], rf_metrics['F1']],
    'XGBoost'       : [xgb_metrics['ROC-AUC'],  xgb_metrics['PR-AUC'],
                       xgb_metrics['Precision'], xgb_metrics['Recall'], xgb_metrics['F1']]
})
metrics_df['Winner'] = metrics_df.apply(
    lambda r: 'Random Forest' if r['Random Forest'] > r['XGBoost'] else 'XGBoost', axis=1
)
print(metrics_df.to_string(index=False))

# Determine overall winner (by most metrics won)
rf_wins  = (metrics_df['Winner'] == 'Random Forest').sum()
xgb_wins = (metrics_df['Winner'] == 'XGBoost').sum()
winner   = 'Random Forest' if rf_wins >= xgb_wins else 'XGBoost'

print(f"\n  Random Forest wins: {rf_wins}/5 metrics")
print(f"  XGBoost wins      : {xgb_wins}/5 metrics")
print(f"\n  >> BEST MODEL FOR FRAUD DETECTION: {winner}")
print("\nEvaluation complete! All plots saved.")
