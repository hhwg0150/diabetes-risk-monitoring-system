import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os

def main():
    # Ensure the output folder exists
    os.makedirs('figures', exist_ok=True)

    # ==========================================
    # Phase 1: Data Preprocessing
    # ==========================================
    print(">>> 1. Loading and cleaning data...")
    df = pd.read_csv('diabetes.csv')

    # Replace unreasonable 0s with NaN
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

    # Remove Outcome for Unsupervised K-Means
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Imputation and Scaling
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)

    # ==========================================
    # Phase 2: Unsupervised EDA & Elbow Plot
    # ==========================================
    print(">>> 2. Calculating WCSS and generating Elbow Plot...")
    wcss = []
    # Test k=1 to k=10
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    # Plot Elbow Plot
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('WCSS')
    plt.grid(True)
    plt.savefig('figures/Elbow_Plot.png', bbox_inches='tight', dpi=300)
    plt.close()
    print("✅ Elbow Plot saved to 'figures/Elbow_Plot.png'.")

    # ----- Decide to use k=3 for final clustering -----
    k_chosen = 3
    print(f">>> 3. Using k={k_chosen} for final clustering...")

    kmeans_final = KMeans(n_clusters=k_chosen, init='k-means++', random_state=42, n_init=10)
    cluster_labels = kmeans_final.fit_predict(X_scaled)
    X_scaled['Cluster_Group'] = cluster_labels

    # ==========================================
    # Phase 3: Supervised Threshold Tuning
    # ==========================================
    print(">>> 4. Training baseline Random Forest for final threshold report...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]

    def assign_medical_status(prob):
        if prob < 0.30:
            return 'Normal (0-30%)'
        elif 0.30 <= prob < 0.70:
            return 'Pre-diabetic (30-70%)'
        else:
            return 'Diabetic (70-100%)'

    status_labels = [assign_medical_status(p) for p in y_pred_proba]
    results_df = X_test.copy()
    results_df['Actual_Outcome'] = y_test.values
    results_df['Diabetes_Probability'] = np.round(y_pred_proba, 3)
    results_df['Medical_Status'] = status_labels

    print("\n--- Final Risk Status Distribution ---")
    print(results_df['Medical_Status'].value_counts())

    results_df.to_csv('final_model_predictions.csv', index=False)
    print("\n✅ Success! Probability predictions saved to 'final_model_predictions.csv'")

if __name__ == "__main__":
    main()