import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os

# ============================================================
# STEP 4: Model Training — Random Forest & XGBoost
# ============================================================

print("=" * 60)
print("STEP 4: Model Training")
print("=" * 60)

# ------------------------------------------------------------
# Load and Preprocess Dataset
# ------------------------------------------------------------
print("\n[1] Loading and preprocessing dataset...")
df = pd.read_csv("creditcard.csv")

# Scale Amount and Time
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['Time']   = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# ------------------------------------------------------------
# Train-Test Split (80-20, stratified to preserve class ratio)
# ------------------------------------------------------------
print("[2] Splitting dataset (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"    Training set : {X_train.shape[0]} samples")
print(f"    Testing set  : {X_test.shape[0]} samples")

# ------------------------------------------------------------
# Apply SMOTE on Training Data Only (No Data Leakage)
# ------------------------------------------------------------
print("\n[3] Applying SMOTE to balance training data...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"    Before SMOTE — Fraud: {y_train.sum()}, Non-Fraud: {(y_train == 0).sum()}")
print(f"    After  SMOTE — Fraud: {y_train_smote.sum()}, Non-Fraud: {(y_train_smote == 0).sum()}")

# ============================================================
# MODEL 1: Random Forest Classifier
# ============================================================
print("\n" + "=" * 60)
print("MODEL 1: Random Forest Classifier")
print("=" * 60)

# --- Training ---
print("\n[4] Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,       # 100 decision trees in the forest
    max_depth=None,         # Trees grow until all leaves are pure
    random_state=42,        # Reproducibility
    n_jobs=-1,              # Use all CPU cores for speed
    class_weight='balanced' # Extra safeguard for any residual imbalance
)
rf_model.fit(X_train_smote, y_train_smote)
print("    Random Forest training complete!")

# --- Prediction ---
print("[5] Making predictions with Random Forest...")
rf_pred_labels = rf_model.predict(X_test)              # Predicted class labels (0 or 1)
rf_pred_proba  = rf_model.predict_proba(X_test)[:, 1]  # Predicted probability of fraud (class=1)

print(f"    Predicted Fraud cases  : {rf_pred_labels.sum()}")
print(f"    Predicted Non-Fraud    : {(rf_pred_labels == 0).sum()}")
print(f"    Sample probabilities   : {rf_pred_proba[:5].round(4)}")

# ============================================================
# MODEL 2: XGBoost Classifier
# ============================================================
print("\n" + "=" * 60)
print("MODEL 2: XGBoost Classifier")
print("=" * 60)

# Calculate scale_pos_weight for XGBoost (handles imbalance internally)
# NOTE: We use SMOTE data, so the ratio is already 1:1, but we keep it as a safeguard.
neg_count = (y_train == 0).sum()
pos_count  = y_train.sum()
scale_pos_weight = neg_count / pos_count
print(f"\n    scale_pos_weight (original ratio): {scale_pos_weight:.2f}")

# --- Training ---
print("[6] Training XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=200,              # Number of boosting rounds
    max_depth=6,                   # Maximum depth of each tree
    learning_rate=0.1,             # Step size shrinkage (eta)
    subsample=0.8,                 # Fraction of samples used per tree
    colsample_bytree=0.8,          # Fraction of features used per tree
    use_label_encoder=False,
    eval_metric='logloss',         # Evaluation metric (suppress warning)
    random_state=42,               # Reproducibility
    n_jobs=-1                      # Use all CPU cores
)
xgb_model.fit(
    X_train_smote, y_train_smote,
    eval_set=[(X_test, y_test)],   # Monitor test performance during training
    verbose=False                   # Suppress per-round output
)
print("    XGBoost training complete!")

# --- Prediction ---
print("[7] Making predictions with XGBoost...")
xgb_pred_labels = xgb_model.predict(X_test)              # Predicted class labels (0 or 1)
xgb_pred_proba  = xgb_model.predict_proba(X_test)[:, 1]  # Predicted probability of fraud (class=1)

print(f"    Predicted Fraud cases  : {xgb_pred_labels.sum()}")
print(f"    Predicted Non-Fraud    : {(xgb_pred_labels == 0).sum()}")
print(f"    Sample probabilities   : {xgb_pred_proba[:5].round(4)}")

# ============================================================
# Save Models and Predictions
# ============================================================
print("\n[8] Saving trained models and predictions...")

# Save models
os.makedirs("models", exist_ok=True)
joblib.dump(rf_model,  "models/random_forest_model.pkl")
xgb_model.save_model("models/xgboost_model.json")
print("    Saved: models/random_forest_model.pkl")
print("    Saved: models/xgboost_model.json")

# Save predictions to CSV for use in evaluation step
predictions_df = pd.DataFrame({
    'y_true'          : y_test.values,
    'rf_pred_labels'  : rf_pred_labels,
    'rf_pred_proba'   : rf_pred_proba,
    'xgb_pred_labels' : xgb_pred_labels,
    'xgb_pred_proba'  : xgb_pred_proba
})
predictions_df.to_csv("model_predictions.csv", index=False)
print("    Saved: model_predictions.csv")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)
print(f"  {'Model':<25} {'Predicted Fraud':<20} {'Predicted Non-Fraud'}")
print(f"  {'-'*65}")
print(f"  {'Random Forest':<25} {rf_pred_labels.sum():<20} {(rf_pred_labels==0).sum()}")
print(f"  {'XGBoost':<25} {xgb_pred_labels.sum():<20} {(xgb_pred_labels==0).sum()}")
print(f"\n  Actual Fraud in Test Set: {y_test.sum()}")
print("\nAll models trained and predictions saved!")
print("Next step: Evaluate models using metrics and visualizations.")
