import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Pre-compute all dashboard data for instant loading
# ============================================================

print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

# Scale
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['Time']   = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

X = df.drop('Class', axis=1)
y = df['Class']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Train RF
print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
rf.fit(X_train_smote, y_train_smote)
rf_proba = rf.predict_proba(X_test)[:, 1]

# Train XGBoost
print("Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='logloss', random_state=42, n_jobs=-1
)
xgb.fit(X_train_smote, y_train_smote, verbose=False)
xgb_proba = xgb.predict_proba(X_test)[:, 1]

# Feature importance
feature_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
top_features = feature_importances[feature_importances >= feature_importances.mean()].index.tolist()

# ROC curves
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_proba)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_proba)

# PR curves
rf_precision_curve, rf_recall_curve, _ = precision_recall_curve(y_test, rf_proba)
xgb_precision_curve, xgb_recall_curve, _ = precision_recall_curve(y_test, xgb_proba)

# Threshold metrics
thresholds = np.arange(0.05, 1.0, 0.05)
thresh_data = []
for t in thresholds:
    rf_pred  = (rf_proba >= t).astype(int)
    xgb_pred = (xgb_proba >= t).astype(int)
    thresh_data.append({
        'Threshold': round(t, 2),
        'RF_Precision': precision_score(y_test, rf_pred, zero_division=0),
        'RF_Recall': recall_score(y_test, rf_pred, zero_division=0),
        'RF_F1': f1_score(y_test, rf_pred, zero_division=0),
        'RF_Caught': int((rf_pred * y_test).sum()),
        'RF_Missed': int(y_test.sum() - (rf_pred * y_test).sum()),
        'RF_FalseAlarms': int(((rf_pred == 1) & (y_test == 0)).sum()),
        'XGB_Precision': precision_score(y_test, xgb_pred, zero_division=0),
        'XGB_Recall': recall_score(y_test, xgb_pred, zero_division=0),
        'XGB_F1': f1_score(y_test, xgb_pred, zero_division=0),
        'XGB_Caught': int((xgb_pred * y_test).sum()),
        'XGB_Missed': int(y_test.sum() - (xgb_pred * y_test).sum()),
        'XGB_FalseAlarms': int(((xgb_pred == 1) & (y_test == 0)).sum()),
    })
thresh_df = pd.DataFrame(thresh_data)

# Confusion matrices at default threshold
rf_cm  = confusion_matrix(y_test, (rf_proba >= 0.5).astype(int))
xgb_cm = confusion_matrix(y_test, (xgb_proba >= 0.5).astype(int))

# Correlation matrix
corr_matrix = X.corr()

# Save everything
dashboard_data = {
    'rf_model': rf,
    'xgb_model': xgb,
    'scaler': scaler,
    'feature_importances': feature_importances,
    'top_features': top_features,
    'all_features': X.columns.tolist(),
    'y_test': y_test.values,
    'rf_proba': rf_proba,
    'xgb_proba': xgb_proba,
    'rf_fpr': rf_fpr, 'rf_tpr': rf_tpr,
    'xgb_fpr': xgb_fpr, 'xgb_tpr': xgb_tpr,
    'rf_precision_curve': rf_precision_curve, 'rf_recall_curve': rf_recall_curve,
    'xgb_precision_curve': xgb_precision_curve, 'xgb_recall_curve': xgb_recall_curve,
    'rf_roc_auc': roc_auc_score(y_test, rf_proba),
    'xgb_roc_auc': roc_auc_score(y_test, xgb_proba),
    'rf_pr_auc': average_precision_score(y_test, rf_proba),
    'xgb_pr_auc': average_precision_score(y_test, xgb_proba),
    'rf_cm': rf_cm,
    'xgb_cm': xgb_cm,
    'thresh_df': thresh_df,
    'corr_matrix': corr_matrix,
    'total_test': len(y_test),
    'total_fraud': int(y_test.sum()),
    'dataset_shape': df.shape,
    'fraud_pct': y.mean() * 100,
}

joblib.dump(dashboard_data, 'models/dashboard_data.pkl')
print("\nAll dashboard data saved to models/dashboard_data.pkl")
print("Ready to run the dashboard!")
