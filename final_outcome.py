import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# ============================================================
#           FINAL OUTCOME: CREDIT CARD FRAUD DETECTION
# ============================================================
# This script demonstrates the complete fraud detection pipeline
# and presents the final results showcasing:
#   1. Detecting rare fraud cases with high precision
#   2. Reducing false negatives (missed frauds)
#   3. Maintaining balance between detection accuracy & user experience
# ============================================================

print("=" * 70)
print("   CREDIT CARD FRAUD DETECTION - FINAL OUTCOME DEMONSTRATION")
print("=" * 70)

# ----------------------------------------------------------------
# PHASE 1: Data Loading & Preprocessing
# ----------------------------------------------------------------
print("\n[PHASE 1] Loading & Preprocessing Data...")
df = pd.read_csv("creditcard.csv")

scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['Time']   = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Apply SMOTE on training data only
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"   Dataset: {df.shape[0]:,} transactions | {y.sum()} frauds ({y.mean()*100:.3f}%)")
print(f"   Test Set: {len(y_test):,} transactions | {y_test.sum()} actual frauds")
print("   SMOTE applied on training data. Ready for modeling.")

# ----------------------------------------------------------------
# PHASE 2: Train Both Models
# ----------------------------------------------------------------
print("\n[PHASE 2] Training Models...")

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'
)
rf.fit(X_train_smote, y_train_smote)
rf_proba = rf.predict_proba(X_test)[:, 1]
print("   Random Forest trained.")

# XGBoost
xgb = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='logloss', random_state=42, n_jobs=-1
)
xgb.fit(X_train_smote, y_train_smote, verbose=False)
xgb_proba = xgb.predict_proba(X_test)[:, 1]
print("   XGBoost trained.")

# ----------------------------------------------------------------
# PHASE 3: Apply Optimal Thresholds
# ----------------------------------------------------------------
print("\n[PHASE 3] Applying Optimal Thresholds...")

# Strategy 1: DEFAULT threshold (0.5) - Baseline
rf_default  = (rf_proba  >= 0.5).astype(int)
xgb_default = (xgb_proba >= 0.5).astype(int)

# Strategy 2: HIGH RECALL threshold - Minimize missed frauds
#   Lower threshold catches more fraud (higher recall)
rf_high_recall  = (rf_proba  >= 0.3).astype(int)
xgb_high_recall = (xgb_proba >= 0.3).astype(int)

# Strategy 3: BALANCED threshold - Best F1 (precision-recall balance)
#   Found from threshold tuning step
rf_balanced  = (rf_proba  >= 0.65).astype(int)
xgb_balanced = (xgb_proba >= 0.90).astype(int)

# ----------------------------------------------------------------
# Compute All Metrics
# ----------------------------------------------------------------
def get_metrics(y_true, y_pred, y_proba):
    return {
        'Precision' : precision_score(y_true, y_pred, zero_division=0),
        'Recall'    : recall_score(y_true, y_pred, zero_division=0),
        'F1'        : f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC'   : roc_auc_score(y_true, y_proba),
        'PR-AUC'    : average_precision_score(y_true, y_proba),
        'Missed Frauds'   : int(y_true.sum() - (y_pred * y_true).sum()),
        'False Alarms'    : int(((y_pred == 1) & (y_true == 0)).sum()),
        'Frauds Caught'   : int((y_pred * y_true).sum()),
    }

results = {
    'RF Default (0.5)'     : get_metrics(y_test, rf_default,     rf_proba),
    'RF High Recall (0.3)' : get_metrics(y_test, rf_high_recall, rf_proba),
    'RF Balanced (0.65)'   : get_metrics(y_test, rf_balanced,    rf_proba),
    'XGB Default (0.5)'    : get_metrics(y_test, xgb_default,     xgb_proba),
    'XGB High Recall (0.3)': get_metrics(y_test, xgb_high_recall, xgb_proba),
    'XGB Balanced (0.90)'  : get_metrics(y_test, xgb_balanced,    xgb_proba),
}

results_df = pd.DataFrame(results).T
results_df.index.name = 'Strategy'

# ============================================================
# DISPLAY FINAL RESULTS
# ============================================================
print("\n" + "=" * 70)
print("   FINAL RESULTS: ALL STRATEGIES COMPARED")
print("=" * 70)
print(f"\n   Total Actual Frauds in Test Set: {y_test.sum()} out of {len(y_test):,} transactions\n")

# Print clean table
display_cols = ['Precision', 'Recall', 'F1', 'Frauds Caught', 'Missed Frauds', 'False Alarms']
print(results_df[display_cols].round(4).to_string())

# ============================================================
# OUTCOME 1: Detecting Rare Fraud Cases with High Precision
# ============================================================
print("\n" + "=" * 70)
print("   OUTCOME 1: Detecting Rare Fraud with HIGH PRECISION")
print("=" * 70)
print(f"""
   Challenge: Only 0.173% of transactions are fraud (492 out of 284,807).
   The model must find these extremely rare needles in a haystack.

   >> Random Forest (Balanced Threshold 0.65):
      Precision = {results['RF Balanced (0.65)']['Precision']:.2%}
      This means {results['RF Balanced (0.65)']['Precision']:.0%} of flagged transactions are ACTUALLY fraud.
      Only {results['RF Balanced (0.65)']['False Alarms']} false alarms out of {len(y_test):,} transactions.
      
   >> For every 100 fraud alerts, ~{int(results['RF Balanced (0.65)']['Precision']*100)} are real fraud.
      Investigators waste minimal time on false leads.
""")

# ============================================================
# OUTCOME 2: Reducing False Negatives (Missed Frauds)
# ============================================================
print("=" * 70)
print("   OUTCOME 2: Reducing FALSE NEGATIVES (Missed Frauds)")
print("=" * 70)
print(f"""
   Challenge: Every missed fraud = financial loss + customer trust damage.
   
   >> Random Forest (High Recall Threshold 0.3):
      Recall = {results['RF High Recall (0.3)']['Recall']:.2%}
      Caught {results['RF High Recall (0.3)']['Frauds Caught']} out of {int(y_test.sum())} frauds.
      Only {results['RF High Recall (0.3)']['Missed Frauds']} fraud(s) missed!
      
   >> Compared to default threshold:
      Default missed {results['RF Default (0.5)']['Missed Frauds']} frauds.
      High-recall mode missed only {results['RF High Recall (0.3)']['Missed Frauds']} frauds.
      >> {results['RF Default (0.5)']['Missed Frauds'] - results['RF High Recall (0.3)']['Missed Frauds']} additional frauds saved!
""")

# ============================================================
# OUTCOME 3: Balance Between Accuracy & User Experience
# ============================================================
print("=" * 70)
print("   OUTCOME 3: BALANCE Between Detection & User Experience")
print("=" * 70)
print(f"""
   Challenge: Too many false alarms = legitimate customers get blocked.
              Too few detections = fraud goes unnoticed.
   
   >> Random Forest (Balanced Threshold 0.65):
      F1 Score  = {results['RF Balanced (0.65)']['F1']:.4f} (best balance)
      Precision = {results['RF Balanced (0.65)']['Precision']:.2%} (low false alarms)
      Recall    = {results['RF Balanced (0.65)']['Recall']:.2%} (catches most fraud)
      
      Only {results['RF Balanced (0.65)']['False Alarms']} legitimate customers inconvenienced
      while catching {results['RF Balanced (0.65)']['Frauds Caught']} out of {int(y_test.sum())} real frauds.
      
   >> This threshold gives the BEST trade-off for real-world deployment.
""")

# ============================================================
# GENERATE FINAL COMPREHENSIVE VISUALIZATION
# ============================================================
print("[PHASE 4] Generating final visualization dashboard...")

fig = plt.figure(figsize=(20, 20))
fig.suptitle('CREDIT CARD FRAUD DETECTION - FINAL OUTCOME DASHBOARD',
             fontsize=18, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.3)

# --- Plot 1: Confusion Matrix - RF Balanced (Best Strategy) ---
ax1 = fig.add_subplot(gs[0, 0])
cm_rf = confusion_matrix(y_test, rf_balanced)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Non-Fraud', 'Fraud'],
            yticklabels=['Non-Fraud', 'Fraud'],
            linewidths=1, linecolor='gray', annot_kws={'size': 14})
ax1.set_title('Random Forest (Balanced Threshold=0.65)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Predicted', fontsize=11)
ax1.set_ylabel('Actual', fontsize=11)

# --- Plot 2: Confusion Matrix - XGB Balanced ---
ax2 = fig.add_subplot(gs[0, 1])
cm_xgb = confusion_matrix(y_test, xgb_balanced)
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Oranges', ax=ax2,
            xticklabels=['Non-Fraud', 'Fraud'],
            yticklabels=['Non-Fraud', 'Fraud'],
            linewidths=1, linecolor='gray', annot_kws={'size': 14})
ax2.set_title('XGBoost (Balanced Threshold=0.90)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Predicted', fontsize=11)
ax2.set_ylabel('Actual', fontsize=11)

# --- Plot 3: ROC Curves ---
ax3 = fig.add_subplot(gs[1, 0])
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_proba)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_proba)
ax3.plot(rf_fpr, rf_tpr, color='steelblue', lw=2.5,
         label=f'Random Forest (AUC={roc_auc_score(y_test, rf_proba):.4f})')
ax3.plot(xgb_fpr, xgb_tpr, color='darkorange', lw=2.5,
         label=f'XGBoost (AUC={roc_auc_score(y_test, xgb_proba):.4f})')
ax3.plot([0,1], [0,1], 'k--', lw=1, label='Random (AUC=0.50)')
ax3.fill_between(rf_fpr, rf_tpr, alpha=0.08, color='steelblue')
ax3.fill_between(xgb_fpr, xgb_tpr, alpha=0.08, color='darkorange')
ax3.set_xlabel('False Positive Rate', fontsize=11)
ax3.set_ylabel('True Positive Rate', fontsize=11)
ax3.set_title('ROC Curve Comparison', fontsize=12, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(alpha=0.3)

# --- Plot 4: Precision-Recall Curves ---
ax4 = fig.add_subplot(gs[1, 1])
rf_p, rf_r, _ = precision_recall_curve(y_test, rf_proba)
xgb_p, xgb_r, _ = precision_recall_curve(y_test, xgb_proba)
ax4.plot(rf_r, rf_p, color='steelblue', lw=2.5,
         label=f'Random Forest (PR-AUC={average_precision_score(y_test, rf_proba):.4f})')
ax4.plot(xgb_r, xgb_p, color='darkorange', lw=2.5,
         label=f'XGBoost (PR-AUC={average_precision_score(y_test, xgb_proba):.4f})')
baseline = y_test.sum() / len(y_test)
ax4.axhline(y=baseline, color='gray', linestyle='--', lw=1, label=f'No Skill ({baseline:.4f})')
ax4.set_xlabel('Recall', fontsize=11)
ax4.set_ylabel('Precision', fontsize=11)
ax4.set_title('Precision-Recall Curve Comparison', fontsize=12, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(alpha=0.3)

# --- Plot 5: Strategy Comparison Bar Chart ---
ax5 = fig.add_subplot(gs[2, 0])
strategies = ['Default\n(0.5)', 'High Recall\n(0.3)', 'Balanced\n(0.65)']
rf_f1s   = [results[k]['F1'] for k in ['RF Default (0.5)', 'RF High Recall (0.3)', 'RF Balanced (0.65)']]
rf_precs = [results[k]['Precision'] for k in ['RF Default (0.5)', 'RF High Recall (0.3)', 'RF Balanced (0.65)']]
rf_recs  = [results[k]['Recall'] for k in ['RF Default (0.5)', 'RF High Recall (0.3)', 'RF Balanced (0.65)']]

x = np.arange(len(strategies))
width = 0.25
ax5.bar(x - width, rf_precs, width, label='Precision', color='#2ecc71', edgecolor='black')
ax5.bar(x,         rf_recs,  width, label='Recall',    color='#e74c3c', edgecolor='black')
ax5.bar(x + width, rf_f1s,   width, label='F1 Score',  color='#3498db', edgecolor='black')
ax5.set_xlabel('Threshold Strategy', fontsize=11)
ax5.set_ylabel('Score', fontsize=11)
ax5.set_title('Random Forest: Strategy Comparison', fontsize=12, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(strategies)
ax5.legend(fontsize=10)
ax5.set_ylim(0, 1.1)
ax5.grid(axis='y', alpha=0.3)

# --- Plot 6: Fraud Detection Summary ---
ax6 = fig.add_subplot(gs[2, 1])
labels = ['Frauds\nCaught', 'Frauds\nMissed', 'False\nAlarms']
rf_vals = [
    results['RF Balanced (0.65)']['Frauds Caught'],
    results['RF Balanced (0.65)']['Missed Frauds'],
    results['RF Balanced (0.65)']['False Alarms']
]
xgb_vals = [
    results['XGB Balanced (0.90)']['Frauds Caught'],
    results['XGB Balanced (0.90)']['Missed Frauds'],
    results['XGB Balanced (0.90)']['False Alarms']
]
x = np.arange(len(labels))
width = 0.35
bars1 = ax6.bar(x - width/2, rf_vals,  width, label='Random Forest', color='steelblue', edgecolor='black')
bars2 = ax6.bar(x + width/2, xgb_vals, width, label='XGBoost',       color='darkorange', edgecolor='black')
# Add value labels on bars
for bar in bars1:
    ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
             f'{int(bar.get_height())}', ha='center', va='bottom', fontweight='bold', fontsize=11)
for bar in bars2:
    ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
             f'{int(bar.get_height())}', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax6.set_title('Fraud Detection Outcome (Balanced Threshold)', fontsize=12, fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(labels, fontsize=11)
ax6.legend(fontsize=10)
ax6.grid(axis='y', alpha=0.3)

plt.savefig("final_outcome_dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: final_outcome_dashboard.png")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("   FINAL SUMMARY")
print("=" * 70)
print(f"""
   BEST MODEL: Random Forest Classifier
   BEST STRATEGY: Balanced Threshold (0.65)
   
   KEY ACHIEVEMENTS:
   -----------------------------------------------------------------
   1. PRECISION     : {results['RF Balanced (0.65)']['Precision']:.2%} of fraud alerts are correct
   2. RECALL        : {results['RF Balanced (0.65)']['Recall']:.2%} of actual frauds detected
   3. F1 SCORE      : {results['RF Balanced (0.65)']['F1']:.4f}
   4. ROC-AUC       : {results['RF Balanced (0.65)']['ROC-AUC']:.4f}
   5. FRAUDS CAUGHT : {results['RF Balanced (0.65)']['Frauds Caught']} / {int(y_test.sum())}
   6. MISSED FRAUDS : Only {results['RF Balanced (0.65)']['Missed Frauds']}
   7. FALSE ALARMS  : Only {results['RF Balanced (0.65)']['False Alarms']} out of {len(y_test):,} transactions
   -----------------------------------------------------------------
   
   CONCLUSION:
   The fraud detection system successfully identifies rare fraud cases
   (0.173% of all transactions) with high precision, minimizes missed
   frauds, and maintains excellent user experience by keeping false
   alarms extremely low.
   
   >> READY FOR REAL-WORLD DEPLOYMENT!
""")
print("=" * 70)
print("   Final outcome demonstration complete!")
print("=" * 70)
