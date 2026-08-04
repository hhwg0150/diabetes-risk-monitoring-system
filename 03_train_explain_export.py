import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap
import joblib
import os


def main():
    os.makedirs('figures', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # ==========================================
    # 1. 加载、清洗与数据标准化
    # ==========================================
    print(">>> 1. 正在加载和清洗数据...")
    df = pd.read_csv('diabetes.csv')
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)

    # ==========================================
    # 2. K-Means 聚类
    # ==========================================
    print(">>> 2. 正在进行 K-Means 聚类 (患者人群画像)...")
    kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
    X_scaled['Cluster_Profile'] = kmeans.fit_predict(X_scaled)

    # ==========================================
    # 3. 架构解耦：训练预测模型
    # ==========================================
    print(">>> 3. 正在训练纯净版随机森林模型...")
    X_rf_pure = X_scaled.drop('Cluster_Profile', axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X_rf_pure, y, test_size=0.2, random_state=42, stratify=y)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    rf_model.fit(X_train, y_train)

    # ==========================================
    # 4. 导出模型 (序列化 Save Artifacts)
    # ==========================================
    print("\n>>> 4. 💾 正在将模型组件导出到 models/ 目录...")
    # 注意：最终模型为了适应部署，此处对全量纯净数据再次训练
    final_rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    final_rf_model.fit(X_rf_pure, y)

    joblib.dump(imputer, 'models/med_imputer.joblib')
    joblib.dump(scaler, 'models/std_scaler.joblib')
    joblib.dump(kmeans, 'models/kmeans_cluster.joblib')
    joblib.dump(final_rf_model, 'models/diabetes_rf_model.joblib')
    print("✅ 四大核心模型组件打包完毕！")

    # ==========================================
    # 5. SHAP 模型可解释性分析
    # ==========================================
    print("\n>>> 5. 正在进行 SHAP 可解释性分析...")
    explainer = shap.TreeExplainer(rf_model)
    shap_obj = explainer(X_test)
    shap_obj_class1 = shap_obj[:, :, 1]

    print("  -> 正在生成 SHAP 全局重要性图...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_obj_class1, X_test, plot_type="bar", show=False)
    plt.title("Global Feature Importance (Pure Clinical Indicators)")
    plt.savefig('figures/SHAP_Global_Importance_Clean.png', bbox_inches='tight', dpi=300)
    plt.close()

    print("  -> 正在生成个性化瀑布图集...")
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    low_risk_idx = np.where(y_prob_rf < 0.2)[0][0]
    med_risk_idx = np.where((y_prob_rf > 0.4) & (y_prob_rf < 0.6))[0][0]
    high_risk_idx = np.where(y_prob_rf > 0.8)[0][0]

    patients_to_explain = {
        f"Low_Risk_Patient": low_risk_idx,
        f"Medium_Risk_PreDiabetic": med_risk_idx,
        f"High_Risk_Patient": high_risk_idx
    }

    for patient_label, idx in patients_to_explain.items():
        plt.figure(figsize=(10, 5))
        shap.waterfall_plot(shap_obj_class1[idx], show=False)
        plt.title(f"Personalized Risk Analysis: {patient_label.replace('_', ' ')}")
        plt.savefig(f'figures/SHAP_Waterfall_{patient_label}.png', bbox_inches='tight', dpi=300)
        plt.close()

    print("✅ 大功告成！纯净版 SHAP 图表已全部保存至 figures/ ！")


if __name__ == "__main__":
    main()
