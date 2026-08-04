import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. 页面全局配置
# ==========================================
st.set_page_config(page_title="Diabetes Risk CDSS", page_icon="🏥", layout="wide")


# ==========================================
# 2. 核心架构：离线模型加载
# ==========================================
@st.cache_resource
def load_models():
    # --- 核心修改：增加 models/ 路径 ---
    imputer = joblib.load('models/med_imputer.joblib')
    scaler = joblib.load('models/std_scaler.joblib')
    kmeans = joblib.load('models/kmeans_cluster.joblib')
    rf_model = joblib.load('models/diabetes_rf_model.joblib')
    return imputer, scaler, kmeans, rf_model


imputer, scaler, kmeans, rf_model = load_models()
feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
                 'DiabetesPedigreeFunction', 'Age']

# ==========================================
# 3. 🌐 双语语言包 (已新增并发症预警内容)
# ==========================================
lang_choice = st.sidebar.radio("🌐 Language / 语言", ["English", "中文"])
lang = "en" if lang_choice == "English" else "zh"

text = {
    "en": {
        "title": "🏥 Intelligent Diabetes Risk Decision Support System",
        "sidebar_title": "🩺 Patient Parameters",
        "slider_instruction": "Adjust the sliders based on patient data:",
        "age": "Age", "bmi": "BMI", "glucose": "Glucose", "insulin": "Insulin",
        "bp": "Blood Pressure", "skin": "Skin Thickness", "preg": "Pregnancies",
        "dpf": "Diabetes Pedigree Function (DPF)",
        "h_bmi": "Body Mass Index. Normal is 18.5-24.9.",
        "h_glucose": "Plasma glucose concentration. Normal is usually below 140.",
        "h_insulin": "2-Hour serum insulin. High levels indicate insulin resistance.",
        "h_dpf": "A function scoring likelihood of diabetes based on family history.",
        "h_skin": "Triceps skin fold thickness (mm).",
        "h_bp": "Diastolic blood pressure (mm Hg).",
        "h_preg": "Number of times pregnant.",
        "h_age": "Age in years.",
        "report_title": "💡 Comprehensive Risk Report",
        "status_safe": "Status: Normal (Low Risk)",
        "status_pre": "Status: Pre-diabetic (High Reversibility)",
        "status_danger": "Status: Diabetic (High Risk)",
        "advice_safe": "🎉 **Advice**: Your indicators are healthy. Keep up the good lifestyle!",
        "advice_pre": "⚠️ **Advice**: You are in a critical reversible stage! Diet control and exercise are strongly recommended.",
        "advice_danger": "🚨 **Advice**: High risk detected. Please consult an endocrinologist immediately.",
        "cluster_title": "🔬 Unsupervised Phenotype Profile",
        "h_cluster": "The system uses K-Means to automatically group patients with similar traits. This helps identify your sub-population profile.",
        "c0": "Cluster 0 (Standard Vital Signs)",
        "c1": "Cluster 1 (High BMI & Insulin Resistance Subtype)",
        "c2": "Cluster 2 (Advanced Age & Glucose Fluctuation Subtype)",
        "cluster_match": "The system determines your profile matches:",
        "comp_title": "⚠️ Complication Risk Alert",
        "h_comp": "Based on clinical guidelines and your AI cluster profile, the system flags potential long-term complications.",
        "comp_c1": "Your physiological profile significantly increases the risk of **Cardiovascular Disease** and **Hypertension**. Strict weight management and blood pressure monitoring are advised.",
        "comp_c2": "Your profile indicates a high risk for **Diabetic Retinopathy** and **Microvascular Damage**. Regular eye exams and kidney screenings are highly recommended.",
        "comp_safe": "No acute cluster-specific complications detected, but please maintain routine monitoring to prevent long-term risks.",
        "shap_title": "📊 Risk Attribution Analysis (SHAP)",
        "h_shap": "E[f(x)] is the average risk of the population. f(x) is YOUR specific score. Red pushes risk up, blue pulls it down.",
        "shap_desc": "The waterfall plot reveals which features **pushed up (Red)** or **pulled down (Blue)** your risk:"
    },
    "zh": {
        "title": "🏥 智能糖尿病风险决策支持系统 (CDSS)",
        "sidebar_title": "🩺 录入患者生理参数",
        "slider_instruction": "请根据实际情况拖动滑块：",
        "age": "年龄 (Age)", "bmi": "体重指数 (BMI)", "glucose": "血糖 (Glucose)", "insulin": "胰岛素 (Insulin)",
        "bp": "血压 (Blood Pressure)", "skin": "皮脂厚度 (Skin Thickness)", "preg": "怀孕次数 (Pregnancies)",
        "dpf": "遗传系数 (DPF)",
        "h_bmi": "身体质量指数。通常 18.5-24.9 为正常。偏高意味着超重。",
        "h_glucose": "血浆葡萄糖浓度。高血糖是糖尿病的核心指征。",
        "h_insulin": "血清胰岛素水平。持续高水平可能暗示胰岛素抵抗。",
        "h_dpf": "基于直系亲属是否有病史计算的遗传风险分值。",
        "h_skin": "肱三头肌皮脂厚度（毫米）。用于辅助评估体脂。",
        "h_bp": "舒张压（低压）。通常在80左右为正常。",
        "h_preg": "历史怀孕的次数。",
        "h_age": "患者的真实年龄。",
        "report_title": "💡 综合风险评估报告",
        "status_safe": "状态：Normal (安全区间)",
        "status_pre": "状态：Pre-diabetic (糖尿病前期)",
        "status_danger": "状态：Diabetic (高危状态)",
        "advice_safe": "🎉 **建议**：您的指标非常健康，请继续保持！",
        "advice_pre": "⚠️ **建议**：您正处于关键的**可逆转期**！请立刻控制饮食并增加运动。",
        "advice_danger": "🚨 **建议**：您的风险极高，强烈建议尽快前往内分泌科就诊。",
        "cluster_title": "🔬 无监督宏观亚型画像",
        "h_cluster": "本系统使用 K-Means 将体征相似的人群‘物以类聚’，帮助医生判断您属于哪一类典型的高危体质。",
        "c0": "Cluster 0 (常规体征人群)",
        "c1": "Cluster 1 (高 BMI 与 高胰岛素抵抗亚型)",
        "c2": "Cluster 2 (高龄 与 血糖波动亚型)",
        "cluster_match": "系统判定您的体征吻合：",
        "comp_title": "⚠️ 并发症高危预警",
        "h_comp": "系统基于临床医学指南与您的AI无监督聚类画像，为您提供远期并发症预警提示。",
        "comp_c1": "您的体征（高BMI/高胰岛素）极易引发**心血管疾病 (Cardiovascular Disease)** 和**高血压并发症**。建议严格进行体重管理并监测心血管指标。",
        "comp_c2": "您的长期高血糖波动（或高龄）极易引发**视网膜病变 (Retinopathy)**、微血管损伤及肾脏负担。强烈建议定期进行眼底检查。",
        "comp_safe": "暂未检测到特定亚型的急性并发症风险，但请继续保持常规指标监控，以预防远期并发症。",
        "shap_title": "📊 风险归因分析 (SHAP)",
        "h_shap": "E[f(x)] 代表全人群平均发病率。f(x) 代表您个人的最终发病概率。红色柱子代表推高风险，蓝色代表降低风险。",
        "shap_desc": "下方瀑布图揭示了哪些指标**推高（红色）**或**拉低（蓝色）**了您的患病风险："
    }
}
t = text[lang]

# ==========================================
# 4. 前端 UI：左侧边栏 (信息录入)
# ==========================================
st.sidebar.title(t["sidebar_title"])
st.sidebar.markdown(t["slider_instruction"])


def get_user_input():
    age = st.sidebar.slider(t["age"], 21, 90, 35, help=t["h_age"])
    bmi = st.sidebar.slider(t["bmi"], 15.0, 60.0, 26.0, help=t["h_bmi"])
    glucose = st.sidebar.slider(t["glucose"], 50, 250, 110, help=t["h_glucose"])
    insulin = st.sidebar.slider(t["insulin"], 0, 900, 80, help=t["h_insulin"])
    bp = st.sidebar.slider(t["bp"], 40, 130, 72, help=t["h_bp"])
    skin = st.sidebar.slider(t["skin"], 0, 100, 23, help=t["h_skin"])
    preg = st.sidebar.slider(t["preg"], 0, 20, 1, help=t["h_preg"])
    dpf = st.sidebar.slider(t["dpf"], 0.0, 3.0, 0.4, help=t["h_dpf"])

    user_data = {
        'Pregnancies': preg, 'Glucose': glucose, 'BloodPressure': bp,
        'SkinThickness': skin, 'Insulin': insulin, 'BMI': bmi,
        'DiabetesPedigreeFunction': dpf, 'Age': age
    }
    return pd.DataFrame(user_data, index=[0])


input_df = get_user_input()

# ==========================================
# 5. 后台引擎：数据处理与在线推理
# ==========================================
input_imputed = pd.DataFrame(imputer.transform(input_df), columns=feature_names)
input_scaled = pd.DataFrame(scaler.transform(input_imputed), columns=feature_names)

# K-Means 聚类预测
cluster_pred = kmeans.predict(input_scaled)[0]
cluster_labels = {0: t["c0"], 1: t["c1"], 2: t["c2"]}

# 随机森林概率预测
pred_prob = rf_model.predict_proba(input_scaled)[0][1]
risk_percentage = pred_prob * 100

# ==========================================
# 6. 前端 UI：主界面 (动态看板)
# ==========================================
st.title(t["title"])
st.markdown("---")

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader(t["report_title"])

    # --- A. 核心发病风险预警 ---
    if risk_percentage < 30:
        st.success(f"## Risk: {risk_percentage:.1f}%\n### {t['status_safe']}")
        st.write(t["advice_safe"])
    elif risk_percentage < 65:
        st.warning(f"## Risk: {risk_percentage:.1f}%\n### {t['status_pre']}")
        st.write(t["advice_pre"])
    else:
        st.error(f"## Risk: {risk_percentage:.1f}%\n### {t['status_danger']}")
        st.write(t["advice_danger"])

    st.markdown("---")

    # --- B. 宏观亚型画像 ---
    st.subheader(t["cluster_title"], help=t["h_cluster"])
    st.markdown(f"{t['cluster_match']} **{cluster_labels[cluster_pred]}**.")

    # --- C. 并发症规则引擎映射 (Complication Mapping) ---
    st.subheader(t["comp_title"], help=t["h_comp"])

    if risk_percentage < 30:
        st.success(t["comp_safe"])
    else:
        if cluster_pred == 1 or float(input_df['BMI'].iloc[0]) >= 30.0:
            st.error(t["comp_c1"])
        elif cluster_pred == 2 or float(input_df['Glucose'].iloc[0]) >= 150:
            st.error(t["comp_c2"])
        else:
            st.warning("您目前处于糖尿病风险期，请全面防范相关并发症。")

with col2:
    # --- D. 局部可解释性瀑布图 ---
    st.subheader(t["shap_title"], help=t["h_shap"])
    st.write(t["shap_desc"])

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer(input_scaled)[:, :, 1]

    shap_explanation = shap.Explanation(
        values=shap_values[0].values,
        base_values=shap_values[0].base_values,
        data=input_df.iloc[0].values,
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    shap.waterfall_plot(shap_explanation, show=False)
    st.pyplot(fig)
