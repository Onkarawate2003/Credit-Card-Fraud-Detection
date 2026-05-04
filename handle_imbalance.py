import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

def main():
    file_path = "creditcard.csv"
    
    print("Loading dataset...")
    df = pd.read_csv(file_path)

    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']

    # 1. Train-test split (CRITICAL: Do this BEFORE SMOTE to prevent data leakage)
    # We only apply SMOTE on the training set. The test set must reflect real-world distributions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 2. Show class distribution before applying any technique
    print("\n--- Class Distribution Before SMOTE (Training Data) ---")
    dist_before = y_train.value_counts()
    print(dist_before)

    # 3. Apply SMOTE only on the training dataset
    print("\nApplying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # 4. Show class distribution after applying SMOTE
    print("\n--- Class Distribution After SMOTE (Training Data) ---")
    dist_after = y_train_smote.value_counts()
    print(dist_after)

    # 5. Visualize before vs after class distribution using count plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.countplot(x=y_train, ax=axes[0])
    axes[0].set_title('Class Distribution BEFORE SMOTE')
    axes[0].set_xlabel('Class (0: Non-Fraud, 1: Fraud)')
    axes[0].set_ylabel('Count')

    sns.countplot(x=y_train_smote, ax=axes[1])
    axes[1].set_title('Class Distribution AFTER SMOTE')
    axes[1].set_xlabel('Class (0: Non-Fraud, 1: Fraud)')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig("smote_comparison.png")
    plt.close()
    print("\nVisualization saved to smote_comparison.png")

    # 6. Implement class weighting approach
    print("\n--- Class Weighting Approach ---")
    # Instead of generating synthetic samples (like SMOTE), we can assign a higher weight 
    # to the minority class directly in the model algorithm.
    model_with_weights = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
    print("Example Model Configured with Class Weights:")
    print(model_with_weights)
    print("\nTo use this, simply fit it on the ORIGINAL imbalanced training data: model.fit(X_train, y_train)")

    # Explanation difference
    print("\n--- Difference Between SMOTE and Class Weights ---")
    print("SMOTE (Synthetic Minority Oversampling Technique):")
    print("- Modifies the dataset by creating synthetic data points for the minority class.")
    print("- Balances the class distribution physically (e.g., creating a 50/50 split).")
    print("- Can increase training time due to more data and may introduce noise.")
    print("\nClass Weights:")
    print("- Does NOT modify the dataset. It modifies the algorithm's cost/loss function.")
    print("- Heavily penalizes the model for misclassifying the minority class (e.g., a fraud mistake costs more than a non-fraud mistake).")
    print("- computationally efficient and doesn't introduce synthetic data.")

if __name__ == "__main__":
    main()
