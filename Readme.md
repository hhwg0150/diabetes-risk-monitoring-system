# Machine-Learning Based Early-Stage Diabetes Risk Monitoring CDSS

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-GUI-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Project Overview
This repository contains a comprehensive **Clinical Decision Support System (CDSS)** designed for the early detection of diabetes and proactive monitoring of associated complications. 

Unlike traditional "black-box" models, this system implements a **decoupled architecture**:
1. **Unsupervised K-Means Clustering**: Profiles patients into distinct macro-phenotypes to identify specific complication risks (e.g., Cardiovascular vs. Retinopathy).
2. **Supervised Random Forest**: Outputs a precise probability metric for diabetes onset.
3. **SHAP (SHapley Additive exPlanations)**: Provides dynamic, personalized visual explanations for individual risk attributions.
4. **Bilingual Streamlit GUI**: A highly responsive, production-ready web interface enabling real-time clinical assessment with sub-millisecond inference via `joblib` serialization.

## Repository Structure
```text
diabetes-risk-monitoring-system/
├── README.md                           # Project documentation
├── requirements.txt                    # Dependency list
├── .gitignore                          # Git ignore rules
├── diabetes.csv                        # Raw dataset (Pima Indians)
├── 01_kmeans_exploration.py            # Unsupervised EDA & Elbow method
├── 02_model_comparison.py              # Baseline (LR) vs Model (RF) evaluation
├── 03_train_explain_export.py          # Model training, SHAP plotting & joblib export
├── app.py                              # Bilingual Streamlit Web Application
├── models/                             # Directory for exported .joblib models
└── figures/                            # Directory for generated evaluation plots
```

## Installation & Setup

**1. Clone the repository**

Bash

```
git clone [https://github.com/your-username/diabetes-risk-monitoring-system.git](https://github.com/your-username/diabetes-risk-monitoring-system.git)
cd diabetes-risk-monitoring-system
```

**2. Install dependencies**

Bash

```
pip install -r requirements.txt
```

## Running the Pipeline

To fully replicate the project and deploy the GUI, follow these steps in order:

**Step 1: Data Exploration & Clustering**

Bash

```
python 01_kmeans_exploration.py
```

*(Generates the Elbow Plot and final medical status distributions in the `figures/` folder.)*

**Step 2: Model Evaluation**

Bash

```
python 02_model_comparison.py
```

*(Evaluates Logistic Regression against Random Forest and generates ROC Comparison curves.)*

**Step 3: Model Training & Artifact Export**

Bash

```
python 03_train_explain_export.py
```

*(Trains the final pure model, generates global/local SHAP plots, and serializes the 4 core model components into the `models/` directory.)*

**Step 4: Launch the Web GUI**

Bash

```
streamlit run app.py
```

*(Deploys the local web server. The browser will open automatically displaying the bilingual Clinical Decision Support System.)*