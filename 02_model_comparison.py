import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc
import os


def main():
    os.makedirs('figures', exist_ok=True)

    print(">>> 1. 加载、清洗并缩放数据...")
    df = pd.read_csv('diabetes.csv')
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)

    print(">>> 2. 添加 K-Means 聚类特征 (k=3) ...")
    kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
    X_scaled['Cluster'] = kmeans.fit_predict(X_scaled)

    # 独热编码 (One-Hot Encoding)
    X_final = pd.get_dummies(X_scaled, columns=['Cluster'], drop_first=True)

    print(">>> 3. 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42, stratify=y)

    print(">>> 4. 训练【逻辑回归】和【随机森林】模型...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    y_prob_lr = lr_model.predict_proba(X_test)[:, 1]

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    print("\n===============================")
    print("Model Comparative Evaluation Report")
    print("===============================\n")

    print("--- Baseline (Logistic Regression) ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
    print(classification_report(y_test, y_pred_lr))

    print("\n--- Model (Random Forest) ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf))

    print(">>> 5. 正在生成 ROC 对比曲线图...")
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    roc_auc_lr = auc(fpr_lr, tpr_lr)

    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    roc_auc_rf = auc(fpr_rf, tpr_rf)

    # 绘制图形
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, color='blue', lw=2, label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})')
    plt.plot(fpr_rf, tpr_rf, color='red', lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison: Logistic Regression vs Random Forest')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    plt.savefig('figures/ROC_Comparison.png', dpi=300, bbox_inches='tight')
    print("✅ 成功！ROC 对比曲线已保存为: figures/ROC_Comparison.png")


if __name__ == "__main__":
    main()