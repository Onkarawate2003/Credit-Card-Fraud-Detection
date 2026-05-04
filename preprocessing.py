import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

def main():
    file_path = "creditcard.csv"
    
    print("Loading dataset...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
        return

    # 1. Display dataset shape, column names, and basic info
    print("\n--- Dataset Info ---")
    print(f"Dataset Shape: {df.shape}")
    print(f"Column Names: {df.columns.tolist()}")
    print("\nBasic Info:")
    df.info()

    # 2. Check for missing values
    print("\n--- Missing Values ---")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0] if missing_values.any() else "No missing values found.")

    # 3. Show class distribution (fraud vs non-fraud)
    print("\n--- Class Distribution ---")
    # Assuming the target variable is named 'Class'
    if 'Class' in df.columns:
        class_dist = df['Class'].value_counts()
        print(class_dist)
        print(f"Fraud Percentage: {(class_dist[1] / df.shape[0]) * 100:.3f}%")
        
        # 4. Visualize class imbalance using a count plot
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x='Class')
        plt.title('Class Distribution (0: Non-Fraud, 1: Fraud)')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plot_path = "class_distribution.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"\nVisualization saved to {plot_path}")
    else:
        print("'Class' column not found for class distribution.")
        return

    # 5. Perform feature scaling using StandardScaler
    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    
    # In the creditcard dataset, V1-V28 are PCA features (already scaled)
    # Usually, we scale 'Amount' and 'Time'. We'll focus on 'Amount' as it's typically requested.
    if 'Amount' in df.columns:
        df['Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
        print("'Amount' column has been scaled.")
    if 'Time' in df.columns:
        df['Time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
        print("'Time' column has been scaled.")

    # 6. Split the dataset into training and testing sets (80-20 split)
    print("\n--- Train-Test Split ---")
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    print(f"Training set shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"Testing set shape: X_test: {X_test.shape}, y_test: {y_test.shape}")
    print("\nPreprocessing complete!")

if __name__ == "__main__":
    main()
