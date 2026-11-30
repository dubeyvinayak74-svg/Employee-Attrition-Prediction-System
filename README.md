# Employee Attrition Prediction System

**Academic Project Documentation & Complete Experimental Report**  
- **Course:** Statistical Machine Learning  
- **Program:** B.Tech in Computer Science & Engineering (CSE)  
- **Institution:** Bennett University  

---

## Abstract

Employee turnover (attrition) is a critical organizational challenge that incurs substantial recruitment, onboarding, and productivity costs while eroding institutional knowledge. This project presents the **Employee Attrition Prediction System**, an end-to-end, pure-Python Statistical Machine Learning and Human Resource Analytics application built using **Streamlit**, **Scikit-learn**, **SciPy**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Joblib**, and **ReportLab**. Using the benchmark **IBM HR Analytics Employee Attrition & Performance** dataset ($N = 1,470$ records, $35$ attributes)—and supporting error-free universal uploads of any custom employee attrition CSV—the system implements a strict, leakage-free data preprocessing pipeline, exploratory data analysis (EDA), parametric and non-parametric inferential statistical hypothesis testing ($\chi^2$ tests of independence, Cramér's V, Point-Biserial/Pearson and Spearman rank correlations, Welch's two-sample $t$-tests, and Mann-Whitney U tests), and a comparative evaluation of three supervised classification algorithms: **Logistic Regression**, **Decision Tree Classifier**, and **Random Forest Classifier**. Because employee attrition is an imbalanced binary classification problem ($16.12\%$ positive class), model selection is conducted strictly on the stratified training partition ($n_{\text{train}} = 1,176$) via 5-Fold Stratified Cross-Validation using a composite criterion ($0.60 \times \text{CV } F_1 + 0.40 \times \text{CV ROC-AUC}$), keeping the held-out test partition ($n_{\text{test}} = 294$) completely isolated. On the held-out test set, the selected **Logistic Regression** pipeline achieves a **ROC-AUC of `0.8070`**, **Recall of `63.83%`**, and **$F_1$-Score of `0.4545`**, outperforming the Decision Tree (`ROC-AUC = 0.7017`) and Random Forest (`ROC-AUC = 0.7909`, `Recall = 31.91%`) in identifying at-risk employees.

---

## Table of Contents

1. [Problem Statement & Project Objectives](#1-problem-statement--project-objectives)
2. [Technology Stack & System Architecture](#2-technology-stack--system-architecture)
3. [Dataset Description & Schema Audit](#3-dataset-description--schema-audit)
4. [Data Preprocessing & Leakage Prevention Methodology](#4-data-preprocessing--leakage-prevention-methodology)
5. [Exploratory Data Analysis (EDA) Findings](#5-exploratory-data-analysis-eda-findings)
6. [Inferential Statistical Analysis (SciPy)](#6-inferential-statistical-analysis-scipy)
7. [Machine Learning Algorithms & Mathematical Formulation](#7-machine-learning-algorithms--mathematical-formulation)
8. [Experimental Evaluation, Confusion Matrices & Model Selection](#8-experimental-evaluation-confusion-matrices--model-selection)
9. [Feature Importance & Model Interpretability](#9-feature-importance--model-interpretability)
10. [Real-Time Attrition Prediction & Universal CSV Upload Engine](#10-real-time-attrition-prediction--universal-csv-upload-engine)
11. [Methodological Limitations & Ethical Considerations](#11-methodological-limitations--ethical-considerations)
12. [Conclusion & Future Scope](#12-conclusion--future-scope)
13. [Installation & Execution Instructions (Windows)](#13-installation--execution-instructions-windows)

---

## 1. Problem Statement & Project Objectives

### 1.1 Problem Statement
Organizations invest heavily in recruiting, training, and integrating employees. When an employee voluntarily or involuntarily leaves an organization (**Attrition = Yes**), the organization faces direct replacement expenses, project delays, and morale impacts on remaining staff. Traditional HR management often reacts to resignations only after an exit interview has been scheduled. A proactive, data-driven **Statistical Machine Learning** system is needed to:
1. Quantify which demographic, financial, and workplace satisfaction factors are **statistically associated** with employee turnover.
2. Estimate the **individual probability of attrition** $P(Y = 1 \mid \mathbf{x})$ for any employee profile so HR teams can prioritize supportive retention interventions early.

### 1.2 Core Objectives
- **Leakage-Free Preprocessing:** Construct a reproducible `ColumnTransformer` + `Pipeline` architecture where imputation, scaling, and categorical encoding are fitted strictly on training folds.
- **Descriptive & Inferential Statistical Rigor:** Conduct comprehensive EDA alongside formal hypothesis tests ($\chi^2$, Welch's $t$-test, Mann-Whitney U, Pearson $r$, Spearman $\rho$) with explicit verification of statistical assumptions.
- **Imbalance-Aware Model Selection:** Train and compare Logistic Regression, Decision Tree, and Random Forest models on identical stratified splits, selecting the final model using cross-validated $F_1$ and ROC-AUC rather than misleading raw accuracy.
- **Universal Dataset Compatibility:** Pre-train on the official IBM HR Analytics dataset while allowing users to upload any custom employee attrition CSV for automatic schema standardization, retraining, and prediction.

---

## 2. Technology Stack & System Architecture

### 2.1 Pure-Python Technology Stack
| Layer | Technology / Library | Purpose in Project |
| :--- | :--- | :--- |
| **User Interface** | `Streamlit` | Interactive 7-page Figma-styled SaaS web dashboard |
| **Data Processing** | `Pandas`, `NumPy` | DataFrame ingestion, schema auditing, vectorized computations |
| **Machine Learning** | `Scikit-learn` | Pipelines, `ColumnTransformer`, `StratifiedKFold`, classifiers & metrics |
| **Statistical Analysis** | `SciPy` (`scipy.stats`) | $\chi^2$ contingency tests, Welch's $t$-tests, Mann-Whitney U, correlations |
| **Visualizations** | `Matplotlib`, `Seaborn` | Publication-grade distributions, boxplots, ROC curves, heatmaps |
| **Model Persistence** | `Joblib` | Serialization and automatic reload of trained pipelines & metadata |
| **Report Export** | `ReportLab` | Dynamic generation of downloadable academic PDF project reports |

### 2.2 System Workflow Diagram
```mermaid
flowchart LR
    A["CSV Dataset Input\n(IBM HR or Custom CSV)"] --> B["Validation & Target\nStandardization (Yes=1, No=0)"]
    B --> C["Feature Hygiene\n(Drop Constants & IDs)"]
    C --> D["EDA & SciPy\nStatistical Testing"]
    C --> E["Stratified 80/20\nTrain-Test Split"]
    E --> F["Training Set (80%)\n5-Fold Stratified CV"]
    E --> G["Held-Out Test Set (20%)\nUnseen Final Evaluation"]
    F --> H["Model Selection\n(0.60*CV_F1 + 0.40*CV_AUC)"]
    H --> I["Joblib Artifact\nPersistence (.joblib)"]
    I --> J["Interactive Attrition\nPrediction & PDF Report"]
    G --> J
```

### 2.3 Codebase Organization
```text
employee_attrition_prediction/
│
├── app.py                        # Main Streamlit 7-page web application
├── requirements.txt              # Python package dependencies
├── README.md                     # Complete project report & documentation
├── .streamlit/
│   └── config.toml               # Figma SaaS light theme configuration
├── data/
│   ├── .gitkeep
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Official IBM HR dataset (1,470 rows)
├── models/
│   ├── .gitkeep
│   └── attrition_model_bundle.joblib           # Saved Joblib model & preprocessing bundle
├── reports/
│   ├── .gitkeep
│   └── Employee_Attrition_Project_Report.pdf   # Dynamically generated PDF report
└── src/
    ├── __init__.py
    ├── data_loader.py            # CSV upload, validation, target normalization & hashing
    ├── preprocessing.py          # Leakage-free ColumnTransformer & stratified splitting
    ├── eda.py                    # Descriptive stats & Matplotlib/Seaborn charts
    ├── statistical_analysis.py   # SciPy Chi-Square, correlation, Welch t-test & Mann-Whitney
    ├── model_training.py         # ML pipelines, 5-fold CV selection & Joblib persistence
    ├── evaluation.py             # Test metrics, confusion matrices, ROC & feature importance
    ├── prediction.py             # Input validation, feature alignment & probability inference
    └── report_generator.py       # ReportLab PDF report generator
```

---

## 3. Dataset Description & Schema Audit

### 3.1 Executive Summary of the Benchmark Dataset
The primary dataset used is the **IBM HR Analytics Employee Attrition & Performance** dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`):

| Dataset Metric | Actual Value |
| :--- | :--- |
| **Total Employee Records ($N$)** | `1,470` |
| **Total Attributes (Columns)** | `35` (`26` Numerical, `9` Categorical) |
| **Target Variable** | `Attrition` (`Yes` = Left, `No` = Stayed) |
| **Employees Who Left (`Attrition = Yes / 1`)** | `237` (`16.12%`) |
| **Employees Who Stayed (`Attrition = No / 0`)** | `1,233` (`83.88%`) |
| **Class Imbalance Ratio (Stayed : Left)** | `5.20 : 1` |
| **Missing Values Across All Cells** | `0` (`0.00%`) |
| **Exact Duplicate Rows** | `0` (`0.00%`) |
| **Constant Zero-Variance Columns** | `3` (`EmployeeCount = 1`, `Over18 = Y`, `StandardHours = 80`) |
| **Row Identifier Column** | `1` (`EmployeeNumber`) |
| **Final Active Input Features ($p$)** | `30` (`23` Numerical, `7` Categorical) |

### 3.2 Complete Attribute Dictionary
1. **Target Variable (1):** `Attrition` (`Yes` / `No`).
2. **Dropped Non-Informative Columns (4):** `EmployeeCount` (constant `1`), `Over18` (constant `'Y'`), `StandardHours` (constant `80`), `EmployeeNumber` (unique employee ID `1..2068`).
3. **Active Categorical Features (7):**
   - `BusinessTravel`: `Non-Travel`, `Travel_Rarely`, `Travel_Frequently`
   - `Department`: `Sales`, `Research & Development`, `Human Resources`
   - `EducationField`: `Life Sciences`, `Medical`, `Marketing`, `Technical Degree`, `Human Resources`, `Other`
   - `Gender`: `Male`, `Female`
   - `JobRole`: `Sales Executive`, `Research Scientist`, `Laboratory Technician`, `Manufacturing Director`, `Healthcare Representative`, `Manager`, `Sales Representative`, `Research Director`, `Human Resources`
   - `MaritalStatus`: `Single`, `Married`, `Divorced`
   - `OverTime`: `Yes`, `No`
4. **Active Numerical & Ordinal Features (23):** `Age`, `DailyRate`, `DistanceFromHome`, `Education` (1–5), `EnvironmentSatisfaction` (1–4), `HourlyRate`, `JobInvolvement` (1–4), `JobLevel` (1–5), `JobSatisfaction` (1–4), `MonthlyIncome`, `MonthlyRate`, `NumCompaniesWorked`, `PercentSalaryHike`, `PerformanceRating` (3–4), `RelationshipSatisfaction` (1–4), `StockOptionLevel` (0–3), `TotalWorkingYears`, `TrainingTimesLastYear`, `WorkLifeBalance` (1–4), `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`.

---

## 4. Data Preprocessing & Leakage Prevention Methodology

A common flaw in student machine learning projects is fitting scalers or imputers on the entire dataset prior to splitting, which causes **data leakage** from the test set into the training process. Our pipeline in [`src/preprocessing.py`](file:///d:/employee_attrition_prediction/src/preprocessing.py) prevents this completely:

1. **Target Separation & Encoding:**
   - The target column `Attrition` is extracted first and mapped strictly to binary integers:
     $$\text{Attrition} = \begin{cases} 1 & \text{if } \text{Yes (Left)} \\ 0 & \text{if } \text{No (Stayed)} \end{cases}$$
   - `Attrition` is immediately dropped from the feature matrix $\mathbf{X}$ so it can never be used as an input predictor.
2. **Feature Hygiene (Constant & Identifier Removal):**
   - Any column with $\le 1$ unique value (`EmployeeCount`, `Over18`, `StandardHours`) provides zero information gain and is automatically removed.
   - Pure identifier columns (`EmployeeNumber`, `EmployeeID`) are dropped so tree models cannot memorize arbitrary ID ranges.
3. **Stratified Train-Test Partitioning:**
   - Performed via `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)`:
     - **Training Set ($\mathbf{X}_{\text{train}}, \mathbf{y}_{\text{train}}$):** `1,176` records (`986` Stayed [`83.84%`], `190` Left [`16.16%`]).
     - **Held-Out Test Set ($\mathbf{X}_{\text{test}}, \mathbf{y}_{\text{test}}$):** `294` records (`247` Stayed [`84.01%`], `47` Left [`15.99%`]).
4. **ColumnTransformer Encapsulation:**
   - **Numerical Pipeline:** `SimpleImputer(strategy='median')` followed by `StandardScaler()` (for Logistic Regression: $z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$).
   - **Categorical Pipeline:** `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
   - Because this `ColumnTransformer` is the first step inside each model's `sklearn.pipeline.Pipeline`, during 5-fold cross-validation every fold computes its own median, mean, standard deviation, and one-hot categories exclusively on the 4 training folds.

---

## 5. Exploratory Data Analysis (EDA) Findings

### 5.1 Complete Descriptive Statistics of Numerical Features ($N = 1,470$)
Calculated directly from the dataset via [`compute_descriptive_statistics`](file:///d:/employee_attrition_prediction/src/eda.py#L22-L47):

| Feature | Count | Mean | Median | Std Dev | Min | 25% (Q1) | 75% (Q3) | Max | IQR | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age** | 1470 | 36.92 | 36.0 | 9.14 | 18.0 | 30.00 | 43.00 | 60.0 | 13.00 | 0.41 |
| **DailyRate** | 1470 | 802.49 | 802.0 | 403.51 | 102.0 | 465.00 | 1157.00 | 1499.0 | 692.00 | 0.00 |
| **DistanceFromHome** | 1470 | 9.19 | 7.0 | 8.11 | 1.0 | 2.00 | 14.00 | 29.0 | 12.00 | 0.96 |
| **Education** | 1470 | 2.91 | 3.0 | 1.02 | 1.0 | 2.00 | 4.00 | 5.0 | 2.00 | -0.29 |
| **EnvironmentSatisfaction** | 1470 | 2.72 | 3.0 | 1.09 | 1.0 | 2.00 | 4.00 | 4.0 | 2.00 | -0.32 |
| **HourlyRate** | 1470 | 65.89 | 66.0 | 20.33 | 30.0 | 48.00 | 83.75 | 100.0 | 35.75 | -0.03 |
| **JobInvolvement** | 1470 | 2.73 | 3.0 | 0.71 | 1.0 | 2.00 | 3.00 | 4.0 | 1.00 | -0.50 |
| **JobLevel** | 1470 | 2.06 | 2.0 | 1.11 | 1.0 | 1.00 | 3.00 | 5.0 | 2.00 | 1.03 |
| **JobSatisfaction** | 1470 | 2.73 | 3.0 | 1.10 | 1.0 | 2.00 | 4.00 | 4.0 | 2.00 | -0.33 |
| **MonthlyIncome** | 1470 | 6502.93 | 4919.0 | 4707.96 | 1009.0 | 2911.00 | 8379.00 | 19999.0 | 5468.00 | 1.37 |
| **MonthlyRate** | 1470 | 14313.10 | 14235.5 | 7117.79 | 2094.0 | 8047.00 | 20461.50 | 26999.0 | 12414.50 | 0.02 |
| **NumCompaniesWorked** | 1470 | 2.69 | 2.0 | 2.50 | 0.0 | 1.00 | 4.00 | 9.0 | 3.00 | 1.03 |
| **PercentSalaryHike** | 1470 | 15.21 | 14.0 | 3.66 | 11.0 | 12.00 | 18.00 | 25.0 | 6.00 | 0.82 |
| **PerformanceRating** | 1470 | 3.15 | 3.0 | 0.36 | 3.0 | 3.00 | 3.00 | 4.0 | 0.00 | 1.92 |
| **RelationshipSatisfaction** | 1470 | 2.71 | 3.0 | 1.08 | 1.0 | 2.00 | 4.00 | 4.0 | 2.00 | -0.30 |
| **StockOptionLevel** | 1470 | 0.79 | 1.0 | 0.85 | 0.0 | 0.00 | 1.00 | 3.0 | 1.00 | 0.97 |
| **TotalWorkingYears** | 1470 | 11.28 | 10.0 | 7.78 | 0.0 | 6.00 | 15.00 | 40.0 | 9.00 | 1.12 |
| **TrainingTimesLastYear** | 1470 | 2.80 | 3.0 | 1.29 | 0.0 | 2.00 | 3.00 | 6.0 | 1.00 | 0.55 |
| **WorkLifeBalance** | 1470 | 2.76 | 3.0 | 0.71 | 1.0 | 2.00 | 3.00 | 4.0 | 1.00 | -0.55 |
| **YearsAtCompany** | 1470 | 7.01 | 5.0 | 6.13 | 0.0 | 3.00 | 9.00 | 40.0 | 6.00 | 1.76 |
| **YearsInCurrentRole** | 1470 | 4.23 | 3.0 | 3.62 | 0.0 | 2.00 | 7.00 | 18.0 | 5.00 | 0.92 |
| **YearsSinceLastPromotion** | 1470 | 2.19 | 1.0 | 3.22 | 0.0 | 0.00 | 3.00 | 15.0 | 3.00 | 1.98 |
| **YearsWithCurrManager** | 1470 | 4.12 | 3.0 | 3.57 | 0.0 | 2.00 | 7.00 | 17.0 | 5.00 | 0.83 |

### 5.2 Key Visual & Subgroup Findings
1. **OverTime Impact:** Employees working overtime (`OverTime = Yes`, $n = 416$) exhibit an empirical attrition rate of **`30.53%`** (`127` left), which is nearly **three times higher** than the **`10.44%`** attrition rate (`110` left out of `1,054`) among employees who do not work overtime.
2. **Job Role Disparity:**
   - **Highest Turnover Roles:** `Sales Representative` (**`39.76%`** attrition), `Laboratory Technician` (**`23.94%`**), and `Human Resources` (**`23.08%`**).
   - **Lowest Turnover Roles:** `Research Director` (**`2.50%`**), `Manager` (**`4.90%`**), `Healthcare Representative` (**`6.87%`**), and `Manufacturing Director` (**`6.90%`**).
3. **Job Satisfaction Gradient:** Attrition decreases monotonically as job satisfaction rises:
   - `1 - Low`: **`22.84%`** attrition
   - `2 - Medium`: **`16.43%`** attrition
   - `3 - High`: **`16.52%`** attrition
   - `4 - Very High`: **`11.33%`** attrition
4. **Monthly Income Distribution:** `MonthlyIncome` is strongly right-skewed ($\text{Skewness} = 1.37$, Mean = `\$6,502.93`, Median = `\$4,919.00`). Employees who left had a median monthly income of **`\$3,202.00`** (Mean = `\$4,787.09`) compared to **`\$5,204.00`** (Mean = `\$6,832.74`) among those who stayed.
5. **Age Distribution:** Departing employees are younger on average (Mean = **`33.61` years**, Median = **`32.0` years**) than staying employees (Mean = **`37.56` years**, Median = **`36.0` years**).

> **Important Note:** Correlation and subgroup differences observed in EDA do not prove causation. For example, lower income and younger age co-occur with entry-level job roles (`Sales Representative`, `Laboratory Technician`), acting as confounding variables.

---

## 6. Inferential Statistical Analysis (SciPy)

### 6.1 Pearson's Chi-Square ($\chi^2$) Test of Independence
For each categorical and ordinal variable, we test:
- **$H_0$:** Variable $X$ and `Attrition` are statistically independent in the population.
- **$H_1$:** Variable $X$ and `Attrition` are statistically associated ($\alpha = 0.05$).
- **Test Statistic:** $\chi^2 = \sum_{i=1}^{r}\sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$, with $\text{dof} = (r-1)(c-1)$, and effect size **Cramér's V** $= \sqrt{\frac{\chi^2}{N \cdot \min(r-1, c-1)}}$.

| Variable | Categories | $\chi^2$ Statistic | Degrees of Freedom | $p$-Value | Cramér's V | Expected Freq $\ge 5$ | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OverTime** | 2 | `87.5643` | 1 | `8.1584e-21` | `0.2441` | Yes (Met) | **Yes** |
| **JobRole** | 9 | `86.1903` | 8 | `2.7525e-15` | `0.2421` | Yes (Met) | **Yes** |
| **JobLevel** | 5 | `72.5290` | 4 | `6.6347e-15` | `0.2221` | Yes (Met) | **Yes** |
| **StockOptionLevel** | 4 | `60.5983` | 3 | `4.3794e-13` | `0.2030` | Yes (Met) | **Yes** |
| **MaritalStatus** | 3 | `46.1637` | 2 | `9.4555e-11` | `0.1772` | Yes (Met) | **Yes** |
| **JobInvolvement** | 4 | `28.4920` | 3 | `2.8632e-06` | `0.1392` | Yes (Met) | **Yes** |
| **BusinessTravel** | 3 | `24.1824` | 2 | `5.6086e-06` | `0.1283` | Yes (Met) | **Yes** |
| **EnvironmentSatisfaction** | 4 | `22.5039` | 3 | `5.1235e-05` | `0.1237` | Yes (Met) | **Yes** |
| **JobSatisfaction** | 4 | `17.5051` | 3 | `0.0006` | `0.1091` | Yes (Met) | **Yes** |
| **WorkLifeBalance** | 4 | `16.3251` | 3 | `0.0010` | `0.1054` | Yes (Met) | **Yes** |
| **EducationField** | 6 | `16.0247` | 5 | `0.0068` | `0.1044` | Yes (Met) | **Yes** |
| **Department** | 3 | `10.7960` | 2 | `0.0045` | `0.0857` | Yes (Met) | **Yes** |
| **RelationshipSatisfaction** | 4 | `5.2411` | 3 | `0.1550` | `0.0597` | Yes (Met) | No ($p \ge 0.05$) |
| **Education** | 5 | `3.0740` | 4 | `0.5455` | `0.0457` | Yes (Met) | No ($p \ge 0.05$) |
| **Gender** | 2 | `1.1170` | 1 | `0.2906` | `0.0276` | Yes (Met) | No ($p \ge 0.05$) |
| **PerformanceRating** | 2 | `0.0002` | 1 | `0.9901` | `0.0003` | Yes (Met) | No ($p \ge 0.05$) |

**Key Inferential Insight:** `OverTime`, `JobRole`, `JobLevel`, `StockOptionLevel`, and `MaritalStatus` show the strongest statistically significant associations with attrition ($p < 10^{-10}$), whereas `Gender`, `Education`, `PerformanceRating`, and `RelationshipSatisfaction` fail to reject $H_0$ ($p \ge 0.05$).

### 6.2 Point-Biserial (Pearson $r$), Spearman Rank ($\rho$) & Two-Sample Tests
| Numerical Feature | Mean (Stayed) | Mean (Left) | Pearson $r$ | Pearson $p$-Value | Spearman $\rho$ | Welch $t$-Stat | Mann-Whitney $p$-Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TotalWorkingYears** | `11.86` | `8.24` | `-0.1711` | `4.06e-11` | `-0.1990` | `-7.0126` | `1.38e-14` |
| **JobLevel** | `2.15` | `1.64` | `-0.1691` | `6.80e-11` | `-0.1904` | `-7.3859` | `2.96e-13` |
| **YearsInCurrentRole** | `4.48` | `2.90` | `-0.1605` | `6.00e-10` | `-0.1806` | `-6.8471` | `3.09e-12` |
| **MonthlyIncome** | `6832.74` | `4787.09` | `-0.1598` | `7.15e-10` | `-0.1983` | `-7.4826` | `2.95e-14` |
| **Age** | `37.56` | `33.61` | `-0.1592` | `8.36e-10` | `-0.1712` | `-5.8280` | `5.30e-11` |
| **YearsWithCurrManager** | `4.37` | `2.85` | `-0.1562` | `1.74e-09` | `-0.1754` | `-6.6200` | `1.32e-11` |
| **StockOptionLevel** | `0.85` | `0.53` | `-0.1371` | `1.30e-07` | `-0.1723` | `-5.2683` | `3.01e-11` |
| **YearsAtCompany** | `7.37` | `5.13` | `-0.1344` | `2.32e-07` | `-0.1904` | `-5.2822` | `1.85e-13` |
| **JobInvolvement** | `2.77` | `2.52` | `-0.1300` | `5.68e-07` | `-0.1195` | `-4.6602` | `4.65e-06` |
| **JobSatisfaction** | `2.78` | `2.47` | `-0.1035` | `7.04e-05` | `-0.1029` | `-3.9261` | `7.96e-05` |
| **EnvironmentSatisfaction** | `2.77` | `2.46` | `-0.1034` | `7.17e-05` | `-0.0965` | `-3.7513` | `0.0002` |
| **DistanceFromHome** | `8.92` | `10.63` | `+0.0779` | `0.0028` | `+0.0792` | `+2.8882` | `0.0024` |

---

## 7. Machine Learning Algorithms & Mathematical Formulation

All three models are trained on the exact same stratified training partition ($n_{\text{train}} = 1,176$) and evaluated on the held-out test partition ($n_{\text{test}} = 294$) with `random_state = 42`:

### A. Logistic Regression
Models the log-odds of attrition as a linear combination of standardized numerical and one-hot encoded categorical predictors:
$$P(Y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + \exp(-(\mathbf{w}^\top \mathbf{x} + b))}$$
- **Hyperparameters:** `StandardScaler` enabled, L2 regularization $C = 0.5$, `class_weight='balanced'` (weights inversely proportional to class frequencies $\frac{N}{2 \cdot N_c}$), `max_iter=1000`, `solver='lbfgs'`.

### B. Decision Tree Classifier
Recursively partitions the feature space to minimize weighted Gini Impurity at each node $m$:
$$G(m) = 1 - \sum_{k \in \{0, 1\}} p_{mk}^2$$
- **Hyperparameters:** Regularized with `max_depth=5`, `min_samples_split=20`, `min_samples_leaf=10`, and `class_weight='balanced'` to prevent overfitting on minority samples.

### C. Random Forest Classifier
An ensemble of $B = 250$ bootstrap-aggregated (bagged) decision trees with random feature subsampling at each split:
$$\hat{P}_{\text{RF}}(Y = 1 \mid \mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} \hat{P}_{b}(Y = 1 \mid \mathbf{x})$$
- **Hyperparameters:** `n_estimators=250`, `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=4`, `class_weight='balanced_subsample'`, `random_state=42`.

---

## 8. Experimental Evaluation, Confusion Matrices & Model Selection

### 8.1 Why Accuracy Alone Is Misleading
In our dataset, `83.88%` of employees stayed (`No = 0`). A trivial classifier that predicts `"No"` for every employee achieves **`84.01%` accuracy** on the test set while achieving **`0.00%` Recall** and **`0.00` $F_1$-Score**—failing to catch a single departing employee.

### 8.2 Explicit Model Selection Criterion (5-Fold Stratified CV on Training Set)
To select the best model without touching the held-out test set, 5-Fold Stratified Cross-Validation is performed strictly on $\mathbf{X}_{\text{train}}$ using the composite score:
$$\text{Selection Composite Score} = 0.60 \times \text{Mean CV } F_1\text{-Score} + 0.40 \times \text{Mean CV ROC-AUC}$$

### 8.3 Complete Model Comparison Table (Actual Experimental Results)

| Model | Selection Status | Train CV $F_1$ (Mean ± Std) | Train CV ROC-AUC (Mean ± Std) | **Selection Composite Score (CV)** | Held-Out Test Accuracy | Held-Out Test Precision | Held-Out Test Recall | Held-Out Test $F_1$-Score | **Held-Out Test ROC-AUC** | Held-Out Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **Selected Best** | `0.4844 ± 0.0338` | `0.8282 ± 0.0288` | **`0.6219`** | `0.7551` | `0.3529` | **`0.6383`** | **`0.4545`** | **`0.8070`** | `0.7773` |
| **Random Forest Classifier** | Candidate | `0.4449 ± 0.0937` | `0.8008 ± 0.0340` | `0.5873` | **`0.8333`** | **`0.4688`** | `0.3191` | `0.3797` | `0.7909` | **`0.9312`** |
| **Decision Tree Classifier** | Candidate | `0.3719 ± 0.0131` | `0.6839 ± 0.0375` | `0.4967` | `0.7687` | `0.3562` | `0.5532` | `0.4333` | `0.7017` | `0.8097` |

### 8.4 Held-Out Test Set Confusion Matrices ($n_{\text{test}} = 294$: `247` Stayed, `47` Left)

| Model | True Negatives ($\text{TN}$) | False Positives ($\text{FP}$) | False Negatives ($\text{FN}$) | True Positives ($\text{TP}$) | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | `192` | `55` | `17` | **`30`** | Correctly identifies **30 out of 47** departing employees (`63.83%` Recall). |
| **Decision Tree Classifier** | `200` | `47` | `21` | `26` | Identifies **26 out of 47** departing employees (`55.32%` Recall). |
| **Random Forest Classifier** | `230` | `17` | `32` | `15` | High specificity (`93.12%`), but misses 32 departing employees (`31.91%` Recall). |

### 8.5 Justification of Selected Model (Logistic Regression)
**Logistic Regression** achieved the highest 5-Fold Cross-Validation Composite Score (`0.6219`), highest CV ROC-AUC (`0.8282`), and highest CV $F_1$-Score (`0.4844`) on the training partition. On the unseen held-out test set, it confirmed its superiority with the highest **Test ROC-AUC (`0.8070`)**, highest **Test $F_1$-Score (`0.4545`)**, and highest **Test Recall (`63.83%`)**, successfully flagging nearly two-thirds of departing employees for proactive HR retention outreach.

---

## 9. Feature Importance & Model Interpretability

### 9.1 Top 12 Influential Features — Selected Logistic Regression Model (Standardized Log-Odds & Odds Ratios)
| Rank | Encoded Feature | Standardized Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Direction of Predictive Association |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `JobRole_Laboratory Technician` | `+1.0678` | `2.9089` | Increases Attrition Risk (+) |
| 2 | `JobRole_Research Director` | `-1.0499` | `0.3500` | Decreases Attrition Risk (-) |
| 3 | `BusinessTravel_Non-Travel` | `-0.8991` | `0.4069` | Decreases Attrition Risk (-) |
| 4 | `JobRole_Sales Representative` | `+0.8879` | `2.4301` | Increases Attrition Risk (+) |
| 5 | `OverTime_No` | `-0.8273` | `0.4372` | Decreases Attrition Risk (-) |
| 6 | `OverTime_Yes` | `+0.7770` | `2.1749` | Increases Attrition Risk (+) |
| 7 | `BusinessTravel_Travel_Frequently` | `+0.7719` | `2.1639` | Increases Attrition Risk (+) |
| 8 | `EducationField_Other` | `-0.6673` | `0.5131` | Decreases Attrition Risk (-) |
| 9 | `TotalWorkingYears` | `-0.5658` | `0.5679` | Decreases Attrition Risk (-) |
| 10 | `EducationField_Human Resources` | `+0.5514` | `1.7356` | Increases Attrition Risk (+) |
| 11 | `JobRole_Healthcare Representative` | `-0.5477` | `0.5783` | Decreases Attrition Risk (-) |
| 12 | `JobLevel` | `+0.4953` | `1.6410` | Increases Attrition Risk (+) (when controlling for income/tenure) |

### 9.2 Top 10 Influential Features — Random Forest Classifier (Gini Importance)
| Rank | Feature | Gini Importance | Relative Importance (%) |
| :---: | :--- | :---: | :---: |
| 1 | `MonthlyIncome` | `0.08409` | `8.41%` |
| 2 | `Age` | `0.06720` | `6.72%` |
| 3 | `TotalWorkingYears` | `0.05984` | `5.98%` |
| 4 | `YearsAtCompany` | `0.04892` | `4.89%` |
| 5 | `DailyRate` | `0.04489` | `4.49%` |
| 6 | `YearsWithCurrManager` | `0.04043` | `4.04%` |
| 7 | `StockOptionLevel` | `0.03979` | `3.98%` |
| 8 | `DistanceFromHome` | `0.03907` | `3.91%` |
| 9 | `NumCompaniesWorked` | `0.03836` | `3.84%` |
| 10 | `OverTime_No` / `OverTime_Yes` | `0.03823` | `3.82%` |

---

## 10. Real-Time Attrition Prediction & Universal CSV Upload Engine

1. **Interactive Attrition Prediction Studio (Page 6):**
   - Exposes all 12 core HR features (`Age`, `BusinessTravel`, `Department`, `JobRole`, `MonthlyIncome`, `JobSatisfaction`, `WorkLifeBalance`, `YearsAtCompany`, `YearsInCurrentRole`, `OverTime`, `MaritalStatus`, `EnvironmentSatisfaction`) plus an expandable section for all remaining dataset attributes.
   - Includes one-click **⚡ Load High-Risk Sample** and **🛡️ Load Low-Risk Sample** buttons populated from real records in the active dataset.
   - Validates inputs for logical consistency (e.g., warning if `YearsInCurrentRole > YearsAtCompany`), aligns feature names and column ordering with `X_train`, and outputs:
     - **Predicted Class:** `Yes (Likely to Leave)` or `No (Likely to Stay)`
     - **Estimated Attrition Probability:** $P(Y = 1 \mid \mathbf{x}) \in [0\%, 100\%]$
     - **Risk Assessment Band:** `Low (<35%)`, `Moderate (35%–65%)`, or `High (>=65%)`
2. **Errorless Universal CSV Upload:**
   - Users can upload **any** employee attrition dataset via the sidebar or Dataset Explorer.
   - The system automatically detects delimiters, normalizes binary target columns (`Attrition`, `left`, `turnover`, `churn`, `exited`), drops high-cardinality IDs/constants, **automatically retrains all 3 ML pipelines on the uploaded dataset**, and dynamically reconfigures the Prediction Page inputs to match the uploaded dataset's columns.
   - A **🔄 Reset to IBM Dataset** button restores the default 1,470-row IBM HR dataset at any time.

---

## 11. Methodological Limitations & Ethical Considerations

1. **Observational Association vs. Causation:** Statistical tests ($\chi^2$, correlations) and model feature importances quantify empirical associations within historical records. They do not establish causal proof that changing a single variable in isolation will prevent an employee from leaving.
2. **Precision–Recall Trade-Off Under Class Imbalance:** Because only `16.12%` of employees leave, using balanced class weights to achieve high Recall (`63.83%`) results in moderate Precision (`35.29%`). In HR practice, a False Positive means having a supportive career check-in with an employee who would have stayed anyway (low cost), whereas a False Negative means losing a key employee unexpectedly (high cost).
3. **Unobserved Confounders:** External labor market conditions, competing salary offers, commute traffic changes, and personal family circumstances are not recorded in static HR snapshots.
4. **Responsible AI Usage:** Predictions are probabilistic estimates intended strictly to guide constructive HR retention initiatives (workload review, compensation benchmarking, career mentoring) and must never be used for punitive personnel actions.

---

## 12. Conclusion & Future Scope

The **Employee Attrition Prediction System** successfully fulfills all requirements of the B.Tech CSE Statistical Machine Learning course at Bennett University. By integrating automated data hygiene, publication-grade EDA, formal SciPy hypothesis testing, leakage-free Scikit-learn pipelines, cross-validated model selection, Joblib persistence, universal dataset support, and one-click PDF report generation inside a modern Figma-inspired Streamlit interface, the system provides a rigorous and practical decision-support tool for workforce retention.

**Future Scope:**
- Integration of survival analysis (Cox Proportional Hazards) to model *time-to-attrition*.
- Calibration of probability thresholds based on role-specific replacement cost matrices.

---

## 13. Installation & Execution Instructions (Windows)

Open **Command Prompt (`cmd`)** or **PowerShell** and run the following exact commands:

```cmd
cd /d d:\employee_attrition_prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

The application will open automatically in your browser at **`http://localhost:8501`**.
