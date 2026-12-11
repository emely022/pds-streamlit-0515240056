# HR Employee Attrition Classifier

**Department:** Department of Management Information Systems (MIS), Faculty of Economics, Istanbul University  
**Course & Instructor:** Programming for Data Science (YBSB3003) — Assoc. Prof. Elif Kartal  
**Student:** Emel Yurt  
**Student Number:** 0515240056  
**Live App:** https://hr-attrition-0515240056.streamlit.app  
**GitHub Repository:** https://github.com/emely022/pds-streamlit-0515240056

---

## Project Overview & Motivation

Employee attrition—when workers leave a company—creates major hiring, onboarding, and productivity costs for organizations. This interactive Streamlit web application walks through a complete, leakage-free data science workflow to explore employee turnover patterns and predict attrition risk using machine learning.

**Why This Topic?**  
I previously completed an internship in the **Organizational Development Directorate at Turkish Cargo**, where I saw firsthand how important employee retention and workforce planning are for large organizations. That experience inspired me to explore employee attrition using data science and build a practical prediction tool for HR teams and company managers.

---

## Dataset

- **Name:** IBM HR Analytics Employee Attrition & Performance
- **Source:** [Kaggle — IBM HR Analytics Attrition Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (uploaded by Pavan Subhash; originally created by IBM Watson Analytics; License: Database Contents License (DbCL) v1.0)
- **Local Path:** `data/hr_attrition.csv`
- **Size:** 1,470 rows (each row represents one employee) × 35 columns
- **Target Variable:** `Attrition` (`Yes` / `No`, imbalanced at ~16.1% `Yes` vs. ~83.9% `No`)
- **Predictors:** 34 features covering demographics, compensation, tenure, job roles, work conditions, and satisfaction scores (4 constant/identifier columns—`EmployeeNumber`, `EmployeeCount`, `StandardHours`, and `Over18`—are dropped during pre-processing)
- **Data Ethics:** Publicly available fictional/anonymized HR dataset containing no personally identifiable information of real individuals.

---

## Application Structure

The application uses six tabs (`st.tabs`) with a persistent **Model Performance (Test Set)** summary in the sidebar (`st.sidebar`):

| Tab | Focus | Key Components |
| --- | --- | --- |
| **1. Data Overview** | Problem & Dataset | Project context, dataset dimensions, 10-row preview, data types, `describe()`, and `Attrition` class distribution |
| **2. Data Visualization** | Exploratory Analysis | Interactive Histogram + Box Plot and interactive Scatter Plot (default: `Age` vs. `MonthlyIncome`, `st.selectbox`) with observations |
| **3. Data Pre-processing** | Data Preparation | Missing value check (0 missing), dropping constant/ID columns (35 → 31), One-Hot Encoding (Before/After), Correlation Heatmap, Scale Check decision (`passthrough`), and Data Leakage note |
| **4. Feature Importance & Selection** | Predictor Ranking | Training-set-only (`X_train`) Random Forest feature importance (sorted table + Top 15 bar chart) & Point-Biserial / Pearson target correlations |
| **5. Classification Model** | Model & Evaluation | Stratified 80/20 split (`random_state=42`), leakage-free `Pipeline` (`OneHotEncoder` + `RandomForestClassifier`), Test Accuracy, Test Error Rate, and 2×2 Confusion Matrix |
| **6. Make a Prediction** | Live Inference | 3-column employee input form (`st.form`) using the same trained `Pipeline` to show predicted class and class probabilities |

---

## How to Run Locally

```bash
git clone https://github.com/emely022/pds-streamlit-0515240056.git
cd pds-streamlit-0515240056

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## References

- Subhash, P. / IBM Watson Analytics. *IBM HR Analytics Employee Attrition & Performance*. Kaggle. https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- Streamlit Documentation. https://docs.streamlit.io
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python* (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`). https://scikit-learn.org/stable/
- pandas Documentation. https://pandas.pydata.org/docs/
- Matplotlib & Seaborn Documentation. https://matplotlib.org/stable/ | https://seaborn.pydata.org/

---

## AI Use Statement

I used **Google Gemini (Antigravity)** as a coding assistant during this project—specifically to help structure the Streamlit tab layout, style the Matplotlib/Seaborn charts, check the `scikit-learn` `Pipeline` syntax for data leakage prevention, and draft initial English descriptions. I chose the dataset and analysis steps myself, ran the application locally after each update, and manually reviewed every table, chart, and explanation to verify that the numbers and interpretations matched the data. Based on my review, I made the written explanations clearer and easier to follow, removed unnecessary components, aligned the Tab 3 scaling decision with the Random Forest model in Tab 5, and tested the Tab 6 prediction form with sample employee profiles before deployment.
