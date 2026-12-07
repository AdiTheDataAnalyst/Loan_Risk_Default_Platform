# 💳 LoanLens – Loan Risk & Default Prediction Platform

<p align="center">

**An Interactive Machine Learning Project for Loan Default Risk Analysis and Prediction**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Project-Completed-success)]()

</p>

## 📌 Project Overview

**LoanLens – Loan Risk Intelligence Platform** is a machine learning and data analytics project designed to analyze loan applications, identify potential loan default risks, and support data-driven lending decisions.

Financial institutions face challenges in identifying applicants who may fail to repay their loans. This project explores historical loan application data, performs Exploratory Data Analysis (EDA), addresses class imbalance using SMOTE, and compares multiple machine learning classification algorithms.

An interactive Streamlit dashboard provides loan risk assessment, visual insights, and machine learning model comparisons.

## 🎯 Project Objectives

- Analyze historical loan application data.
- Perform data cleaning and Exploratory Data Analysis (EDA).
- Identify important factors associated with loan defaults.
- Handle imbalanced target classes using SMOTE.
- Build and compare multiple machine learning models.
- Evaluate models using classification performance metrics.
- Develop an interactive dashboard for loan risk assessment.
- Present insights through interactive visualizations.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Imbalanced Data | SMOTE (imbalanced-learn) |
| Web Application | Streamlit |
| Model Evaluation | Accuracy, Precision, Recall, F1-Score, ROC-AUC |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git & GitHub |

## 📂 Project Structure

```text
Loan_Risk_Default_Platform/
│
├── outputs/
│   ├── best_loan_default_pipeline.joblib
│   ├── best_model_name.txt
│   └── model_comparison_metrics.csv
│
├── Loan_Dataset.csv
│
├── Loan_Risk_EDA_SMOTE_Model_Comparison (1).ipynb
│
├── screenshots/
│   ├── risk-assessment-high-risk.png
│   └── risk-assessment-low-risk.png
│
├── app.py
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

## 📊 Dataset Information

The project uses a loan default dataset containing approximately **255,447 records and 18 columns**.

The dataset includes applicant demographics, financial information, credit history, loan details, and default status.

### Important Features

| Feature | Description |
|---|---|
| Age | Applicant's age |
| Income | Annual income |
| LoanAmount | Requested loan amount |
| CreditScore | Applicant's credit score |
| MonthsEmployed | Employment duration |
| NumCreditLines | Number of existing credit lines |
| InterestRate | Loan interest rate |
| LoanTerm | Loan repayment duration |
| DTIRatio | Debt-to-income ratio |
| Education | Applicant's education level |
| EmploymentType | Employment category |
| MaritalStatus | Marital status |
| HasMortgage | Mortgage status |
| HasDependents | Dependent status |
| LoanPurpose | Purpose of the loan |
| HasCoSigner | Co-signer availability |
| Default | Loan default indicator |

**Target Variable:**
- `0` – No Default
- `1` – Default

## 🔍 Project Workflow

### 1. Data Collection & Understanding
- Load the loan dataset using Pandas.
- Understand dataset dimensions and structure.
- Inspect column names and data types.
- Identify numerical and categorical variables.

### 2. Data Cleaning & Preprocessing
- Check missing values.
- Identify and handle duplicate records.
- Perform data type checks.
- Detect and analyze outliers.
- Separate numerical and categorical features.

### 3. Exploratory Data Analysis (EDA)

Perform exploratory analysis to understand:
- Loan default distribution.
- Applicant income distribution.
- Credit score distribution.
- Loan amount distribution.
- Employment type and default relationships.
- Interest rate and default relationships.
- Debt-to-income ratio patterns.
- Correlation between numerical variables.

### 4. Feature Engineering & Preprocessing
- Handle missing values using imputation.
- Apply One-Hot Encoding to categorical features.
- Apply StandardScaler to numerical features.
- Split data into training and testing sets.

### 5. Handling Imbalanced Data

SMOTE (Synthetic Minority Over-sampling Technique) is used to address class imbalance.

SMOTE is applied only to the training data to avoid data leakage and maintain an untouched test dataset for evaluation.

### 6. Machine Learning Model Development

Three classification algorithms are implemented and compared:

1. **Logistic Regression** – Baseline classification model.
2. **Decision Tree Classifier** – Tree-based classification model.
3. **Random Forest Classifier** – Ensemble learning algorithm.

### 7. Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

**Why is Recall important?**

In loan default prediction, identifying potential defaulters is important because missing a genuine defaulter can expose a financial institution to losses.

Therefore, recall is an important metric alongside precision and other evaluation measures.

## 📈 Model Performance Comparison

The following results are recorded in the project's model evaluation output.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 68.26% | 22.18% | **69.09%** | 33.58% | **75.29%** |
| Decision Tree | 77.32% | 18.46% | 27.87% | 22.21% | 55.85% |
| Random Forest | **87.93%** | **42.50%** | 11.18% | 17.70% | 73.93% |

### Key Findings

- Random Forest achieved the highest accuracy of 87.93%.
- Logistic Regression achieved the highest recall of 69.09%.
- Logistic Regression also achieved the highest ROC-AUC of 75.29%.
- Random Forest achieved higher precision but identified fewer actual defaulters.
- Accuracy alone is not sufficient for evaluating an imbalanced classification problem.

**Model selection depends on business objectives.** If identifying as many potential defaulters as possible is the priority, Logistic Regression is a stronger candidate based on these results, although its precision also needs improvement.

## 🖥️ Streamlit Dashboard – LoanLens

The project includes an interactive dashboard built using Streamlit and Plotly.

### Dashboard Features

**1. Risk Assessment**
- Interactive applicant profile inputs.
- Credit score selection.
- Annual income and loan amount inputs.
- Interest rate and loan term selection.
- Debt-to-income ratio.
- Employment type and co-signer information.
- Visual risk gauge.
- Risk category indicators.
- Influencing factor visualization.
- Decision brief for the applicant.

**2. Model Comparison**
- Compare Logistic Regression, Decision Tree, and Random Forest.
- View model prediction probabilities.
- Compare Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- Interactive performance charts.
- Model evaluation metrics table.

**Note:** The current Risk Assessment gauge uses a transparent rule-based demonstration scoring function. The Model Comparison page separately trains classification pipelines using the available dataset. The demonstration score should not be interpreted as a calibrated machine learning prediction.

## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/AdiTheDataAnalyst/Loan_Risk_Default_Platform.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Loan_Risk_Default_Platform
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 6: Open the Dashboard

Streamlit will provide a local URL, generally:

```text
http://localhost:8501
```

Open the URL in your browser to explore the LoanLens dashboard.

### Important Files

- `Loan_Dataset.csv` – Dataset used by the application.
- `outputs/model_comparison_metrics.csv` – Model evaluation results required by the comparison page.
- `app.py` – Streamlit dashboard application.
- `Loan_Risk_EDA_SMOTE_Model_Comparison (1).ipynb` – Exploratory analysis, preprocessing, SMOTE and model comparison notebook.

## 🚀 Future Improvements

- Integrate the trained machine learning model directly into the risk assessment dashboard.
- Implement SHAP for model explainability.
- Improve model precision while maintaining strong recall.
- Add interactive ROC curves and confusion matrices.
- Introduce applicant-level prediction history.
- Add downloadable loan risk assessment reports.
- Deploy the application using Streamlit Community Cloud.
- Add automated model monitoring and performance tracking.

## 💡 Business Impact

This project demonstrates how machine learning and data analytics can support financial risk assessment.

Potential business applications include:

- Early identification of high-risk loan applications.
- Better understanding of borrower risk factors.
- Data-driven lending decisions.
- Improved credit risk analysis.
- Supporting manual underwriting and loan review processes.

## 👨‍💻 Author

**Aditya Choudhari**

Aspiring Data Analyst | Machine Learning Enthusiast | Python Developer

- GitHub: [AdiTheDataAnalyst](https://github.com/AdiTheDataAnalyst)
- Project Repository: [Loan Risk Default Platform](https://github.com/AdiTheDataAnalyst/Loan_Risk_Default_Platform)

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

Your feedback and suggestions are always welcome!

---

*Disclaimer: This project is developed for educational and portfolio demonstration purposes. It is not intended to make actual financial or lending decisions. The dashboard's current demonstration risk score is not a validated credit-risk model.*