import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 3: Feature Engineering & Feature Selection
# ============================================================

print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

# Scale Amount and Time (same as preprocessing step)
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['Time']   = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

print(f"\nDataset shape BEFORE feature selection: {X.shape}")

# ------------------------------------------------------------
# 1. Correlation Heatmap
# ------------------------------------------------------------
print("\nGenerating correlation heatmap...")

plt.figure(figsize=(20, 16))
corr_matrix = X.corr()
sns.heatmap(
    corr_matrix,
    cmap='coolwarm',
    annot=False,          # Too many features for individual annotations
    linewidths=0.5,
    center=0
)
plt.title('Feature Correlation Heatmap', fontsize=16)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: correlation_heatmap.png")

# ------------------------------------------------------------
# 2. Identify Highly Correlated Feature Pairs (threshold = 0.9)
# ------------------------------------------------------------
print("\n--- Highly Correlated Feature Pairs (|correlation| > 0.9) ---")
threshold = 0.9
upper_tri = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
high_corr_pairs = [
    (col, row, upper_tri.loc[row, col])
    for col in upper_tri.columns
    for row in upper_tri.index
    if abs(upper_tri.loc[row, col]) > threshold
]
if high_corr_pairs:
    for pair in high_corr_pairs:
        print(f"  {pair[0]} <-> {pair[1]}: {pair[2]:.4f}")
else:
    print("  No highly correlated pairs found (threshold = 0.9).")
    print("  This is expected as V1-V28 are already PCA-transformed (orthogonal) features.")

# ------------------------------------------------------------
# 3. Feature Importance Using Random Forest
# ------------------------------------------------------------
print("\nTraining Random Forest to compute feature importance...")
print("(Using a subset of data for speed — 50,000 samples)")

# Use a representative stratified sample for speed
X_sample, _, y_sample, _ = train_test_split(
    X, y, train_size=50000, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,             # Use all CPU cores
    class_weight='balanced'  # Handle imbalance
)
rf.fit(X_sample, y_sample)

# ------------------------------------------------------------
# 4. Rank Features Based on Importance
# ------------------------------------------------------------
feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
feature_importances = feature_importances.sort_values(ascending=False)

print("\n--- Feature Importance Ranking (Top 15) ---")
print(feature_importances.head(15).to_string())

# Plot feature importances
plt.figure(figsize=(12, 8))
feature_importances.head(20).plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Top 20 Feature Importances (Random Forest)', fontsize=14)
plt.xlabel('Features')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("\nSaved: feature_importance.png")

# ------------------------------------------------------------
# 5. Select Most Relevant Features
# ------------------------------------------------------------
# Keep features with importance above the mean importance score
importance_threshold = feature_importances.mean()
selected_features = feature_importances[feature_importances >= importance_threshold].index.tolist()

print(f"\n--- Feature Selection ---")
print(f"Mean importance score (threshold): {importance_threshold:.6f}")
print(f"Selected {len(selected_features)} features out of {X.shape[1]}")
print(f"Selected Features: {selected_features}")

# Apply selection to the full dataset
X_selected = X[selected_features]

# ------------------------------------------------------------
# 6. Compare Dataset Shape Before and After
# ------------------------------------------------------------
print(f"\n--- Dataset Shape Comparison ---")
print(f"Before feature selection: {X.shape}  ({X.shape[1]} features)")
print(f"After feature selection:  {X_selected.shape}  ({X_selected.shape[1]} features)")
print(f"Features removed: {X.shape[1] - X_selected.shape[1]}")

# ------------------------------------------------------------
# 7. Brief Explanation of Top Features
# ------------------------------------------------------------
print("\n--- Explanation of Top 5 Important Features ---")
top5 = feature_importances.head(5).index.tolist()
for i, feat in enumerate(top5, 1):
    score = feature_importances[feat]
    print(f"{i}. {feat} (importance: {score:.4f})")
    if feat.startswith('V'):
        print(f"   -> A PCA-transformed component capturing anonymized transactional patterns.")
        print(f"      High importance means this component strongly separates fraud from non-fraud.\n")
    elif feat == 'Amount':
        print(f"   -> Transaction amount. Fraudulent transactions may cluster at specific amounts.\n")
    elif feat == 'Time':
        print(f"   -> Time elapsed since first transaction. Fraud may have temporal patterns.\n")

print("Feature engineering and selection complete!")
