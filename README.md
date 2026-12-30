# ANTBOX – Customer Retention Intelligence Platform

🚀 **[LIVE DEMO – Open Dashboard](https://antbox-customer-retention-intelligence.streamlit.app/)**

An end-to-end customer churn prediction and retention intelligence platform built using Python, Machine Learning and Streamlit.


## Project Overview

ANTBOX Customer Retention Intelligence is an interactive analytics platform that combines customer segmentation, churn prediction, and retention policy evaluation.

The platform helps businesses understand customer purchasing patterns, identify customers at risk of churning, and evaluate retention strategies using machine learning and business analytics.

## Key Features

### 1. Executive Dashboard
- Total customer and revenue overview.
- Observed 90-day churn rate.
- Average order value.
- Customer retention distribution.
- Geographic customer distribution.

### 2. Customer Intelligence
- Customer spending analysis.
- Purchase frequency distribution.
- Country-based customer filtering.
- Customer behaviour insights.

### 3. Churn Analytics
- Customer churn distribution.
- High, medium, and low risk segmentation.
- Predicted churn risk analysis.

### 4. Retention Strategy
- Comparison of alternative retention policies.
- Expected profit analysis.
- Budget utilisation.
- Expected-value-based customer targeting.

### 5. Churn Prediction
- Individual customer churn probability prediction.
- Regularised Logistic Regression.
- Seven engineered customer features.
- Logarithmic feature transformations.
- Three-level churn risk classification.

## Technology Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualisation:** Plotly
- **Dashboard:** Streamlit
- **Model Persistence:** Joblib
- **Development Environment:** Google Colab

## Machine Learning Methodology

The project uses a Regularised Logistic Regression model.

The seven model features are:

1. Recency Days
2. Tenure Days
3. Total Spend
4. Invoice Count
5. Product Count
6. Transaction Lines
7. Average Order Value

The model uses historical customer snapshots and a 90-day future churn observation window.

### Historical Test Performance

| Evaluation Metric | Score |
|---|---:|
| ROC-AUC | 0.7966 |
| PR-AUC | 0.8144 |
| Brier Score | 0.1801 |

The model outperformed the recency-based baseline across these three evaluation metrics.

## Retention Strategy Evaluation

Three customer targeting approaches were evaluated:

- Recency-based heuristic
- Churn probability-based targeting
- Expected-value-based targeting

The expected-value policy achieved an estimated net profit of £8,123.54 under the project's business assumptions, with an estimated ROI of 162.63%.

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ANTBOX-Customer-Retention-Intelligence.git
cd ANTBOX-Customer-Retention-Intelligence
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Project Structure

```text
ANTBOX-Customer-Retention-Intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── model/
├── data/
├── notebooks/
└── screenshots/
```

## Business Impact

The platform demonstrates how customer analytics and predictive modelling can support:

- Early identification of churn-prone customers.
- Better customer retention planning.
- More efficient allocation of retention budgets.
- Data-driven customer targeting.
- Improved understanding of customer purchasing behaviour.

## Disclaimer

Model probabilities are estimates, not guarantees of future customer behaviour. Retention profit and ROI figures are based on the assumptions used in the project analysis.

---

**Developed as a Customer Analytics and Machine Learning project.**
