
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import sklearn

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ANTBOX | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #FFFFFF;
    }
    .subtitle {
        color: #A0AAB8;
        font-size: 14px;
    }
    div[data-testid="stMetric"] {
        background: #1B2230;
        border: 1px solid #303A4B;
        padding: 18px;
        border-radius: 12px;
    }
    div[data-testid="stMetricLabel"] {
        color: #AAB4C3;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD DATA AND MODEL
# =====================================================

@st.cache_data
def load_data():

    dashboard = pd.read_csv(
        os.path.join(BASE_DIR, "dashboard_data.csv")
    )

    targeting = pd.read_csv(
        os.path.join(BASE_DIR, "targeting_comparison.csv")
    )

    dashboard["First_Purchase"] = pd.to_datetime(
        dashboard["First_Purchase"], errors="coerce"
    )

    dashboard["Last_Purchase"] = pd.to_datetime(
        dashboard["Last_Purchase"], errors="coerce"
    )

    return dashboard, targeting


@st.cache_resource
def load_model():

    model = joblib.load(
        os.path.join(BASE_DIR, "churn_model.joblib")
    )

    with open(
        os.path.join(BASE_DIR, "model_metadata.json")
    ) as f:
        metadata = json.load(f)

    return model, metadata


try:
    df, targeting = load_data()
    model, metadata = load_model()

    expected_sklearn = metadata.get("sklearn_version")
    if expected_sklearn and sklearn.__version__ != expected_sklearn:
        st.error(
            f"Model compatibility issue: model trained with scikit-learn "
            f"{expected_sklearn}, but the app is running {sklearn.__version__}. "
            f"Install scikit-learn=={expected_sklearn}, then restart the runtime."
        )
        st.stop()

except Exception as e:
    st.error(f"Unable to load deployment files: {e}")
    st.stop()


# =====================================================
# COMMON CALCULATIONS
# =====================================================

labelled = df.dropna(subset=["Actual_Churn"]).copy()

predicted = df.dropna(
    subset=["Predicted_Churn_Probability"]
).copy()

churn_rate = labelled["Actual_Churn"].mean() * 100

total_customers = len(df)
predicted_customers = len(predicted)

total_revenue = df["Total_Spend"].sum()

avg_order_value = df["Average_Order_Value"].mean()

risk = predicted["Predicted_Churn_Probability"]

high_risk = (risk >= 0.70).sum()
medium_risk = ((risk >= 0.40) & (risk < 0.70)).sum()
low_risk = (risk < 0.40).sum()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# ANTBOX")
st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Dashboard",
        "Customer Intelligence",
        "Churn Analytics",
        "Retention Strategy",
        "Churn Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.caption("MODEL INFORMATION")
st.sidebar.write(metadata["model_name"])
st.sidebar.write("Features:", len(metadata["features"]))
st.sidebar.write("Churn horizon: 90 days")
st.sidebar.caption("Historical test performance")
st.sidebar.write("ROC-AUC: 0.7966")
st.sidebar.write("PR-AUC: 0.8144")
st.sidebar.write("Brier Score: 0.1801")

st.sidebar.caption("Version 1.0 | ANTBOX")


# =====================================================
# PAGE 1: EXECUTIVE DASHBOARD
# =====================================================

if page == "Executive Dashboard":

    st.markdown(
        '<div class="main-title">Executive Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Customer performance and business overview</div>',
        unsafe_allow_html=True
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")

    c2.metric("Total Revenue", f"£{total_revenue:,.0f}")

    c3.metric(
        "Observed 90-Day Churn Rate (Test Cohort)",
        f"{churn_rate:.2f}%",
        help=(
            f"Calculated from {len(labelled):,} customers with observed "
            "90-day churn labels; it is not the rate for all customer records."
        )
    )

    c4.metric("Average Order Value", f"£{avg_order_value:,.2f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Retention Distribution")

        churn_counts = labelled["Actual_Churn"].value_counts()

        fig = px.pie(
            values=[
                churn_counts.get(0, 0),
                churn_counts.get(1, 0)
            ],
            names=["Retained", "Churned"],
            hole=0.55,
            title="Observed Customer Status"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Customer Distribution by Country")

        country_data = (
            df.groupby("Primary_Country")
            .size()
            .reset_index(name="Customers")
            .sort_values("Customers", ascending=False)
            .head(10)
        )

        fig = px.bar(
            country_data,
            x="Primary_Country",
            y="Customers",
            title="Top 10 Countries"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Customer Spending Analysis")

    spending = df.sort_values(
        "Total_Spend", ascending=False
    ).head(15)

    fig = px.bar(
        spending,
        x="Customer ID",
        y="Total_Spend",
        title="Top 15 Customers by Spending"
    )

    st.plotly_chart(fig, use_container_width=True)


# =====================================================
# PAGE 2: CUSTOMER INTELLIGENCE
# =====================================================

elif page == "Customer Intelligence":

    st.title("Customer Intelligence")

    st.caption(
        "Explore customer profiles and purchasing behaviour."
    )

    countries = sorted(
        df["Primary_Country"].dropna().unique()
    )

    selected_country = st.selectbox(
        "Filter by country",
        ["All Countries"] + countries
    )

    filtered = df.copy()

    if selected_country != "All Countries":

        filtered = filtered[
            filtered["Primary_Country"] == selected_country
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Customers", f"{len(filtered):,}")

    c2.metric(
        "Total Spending",
        f"£{filtered['Total_Spend'].sum():,.2f}"
    )

    c3.metric(
        "Average Invoices",
        f"{filtered['Invoice_Count'].mean():.2f}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            filtered,
            x="Total_Spend",
            nbins=40,
            title="Customer Spending Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.histogram(
            filtered,
            x="Invoice_Count",
            nbins=30,
            title="Purchase Frequency Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Database")

    display_columns = [
        "Customer ID",
        "Total_Spend",
        "Invoice_Count",
        "Product_Count",
        "Primary_Country",
        "Predicted_Churn_Probability"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Customer Data",
        filtered.to_csv(index=False),
        "customer_intelligence.csv",
        "text/csv"
    )


# =====================================================
# PAGE 3: CHURN ANALYTICS
# =====================================================

elif page == "Churn Analytics":

    st.title("Churn Analytics")

    st.caption(
        "Understand customer churn patterns and model predictions."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Observed Churn", f"{churn_rate:.2f}%")

    c2.metric("High Risk Customers", f"{high_risk:,}")

    c3.metric("Medium Risk Customers", f"{medium_risk:,}")

    c4.metric("Low Risk Customers", f"{low_risk:,}")

    st.divider()

    st.subheader("Predicted Churn Risk Distribution")

    risk_df = pd.DataFrame({
        "Risk": ["High", "Medium", "Low"],
        "Customers": [
            high_risk,
            medium_risk,
            low_risk
        ]
    })

    fig = px.bar(
        risk_df,
        x="Risk",
        y="Customers",
        color="Risk",
        title="Customer Risk Categories"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn Probability Distribution")

    fig = px.histogram(
        predicted,
        x="Predicted_Churn_Probability",
        nbins=30,
        title="Predicted Churn Probabilities"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Model Performance")

    performance = pd.DataFrame({
        "Metric": ["PR-AUC", "ROC-AUC", "Brier Score"],
        "Value": [0.8144, 0.7966, 0.1801]
    })

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Feature Importance")

    classifier = model.named_steps["classifier"]

    importance = pd.DataFrame({
        "Feature": metadata["features"],
        "Coefficient": classifier.coef_[0]
    })

    importance["Absolute Importance"] = (
        importance["Coefficient"].abs()
    )

    importance = importance.sort_values(
        "Absolute Importance",
        ascending=True
    )

    fig = px.bar(
        importance,
        x="Coefficient",
        y="Feature",
        orientation="h",
        title="Logistic Regression Coefficients",
        color="Coefficient",
        color_continuous_scale="RdYlGn"
    )

    st.plotly_chart(fig, use_container_width=True)


# =====================================================
# PAGE 4: RETENTION STRATEGY
# =====================================================

elif page == "Retention Strategy":

    st.title("Retention Strategy")

    st.caption(
        "Compare customer targeting strategies and business outcomes."
    )

    st.subheader("Policy Comparison")

    st.dataframe(
        targeting,
        use_container_width=True,
        hide_index=True
    )

    best_policy = targeting.loc[
        targeting["Expected_Net_Profit"].idxmax()
    ]

    st.success(
        f"Best strategy: {best_policy['Policy']}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Expected Net Profit",
        f"£{best_policy['Expected_Net_Profit']:,.2f}"
    )

    c2.metric(
        "ROI",
        f"{best_policy['ROI_Percent']:.2f}%"
    )

    c3.metric(
        "Customers Targeted",
        f"{best_policy['Customers_Targeted']:,}"
    )

    st.divider()

    st.subheader("Expected Profit by Policy")

    fig = px.bar(
        targeting,
        x="Policy",
        y="Expected_Net_Profit",
        color="Policy",
        title="Retention Policy Profit Comparison"
    )

    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Budget Utilisation")

    fig = px.bar(
        targeting,
        x="Policy",
        y="Budget_Used",
        title="Budget Used by Retention Policy"
    )

    st.plotly_chart(fig, use_container_width=True)


# =====================================================
# PAGE 5: INDIVIDUAL CHURN PREDICTION
# =====================================================

elif page == "Churn Prediction":

    st.title("Customer Churn Prediction")

    st.caption(
        "Predict the probability of churn using the trained ML model."
    )

    st.info(
        "Enter customer values in their original units. The app applies "
        "the same log1p transformations used during model training. "
        "Recency and tenure are measured in days. Tenure is the number "
        "of days between the first and last purchase."
    )

    with st.form("prediction_form"):

        st.subheader("Customer Information")

        c1, c2 = st.columns(2)

        with c1:

            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                value=30
            )

            tenure = st.number_input(
                "Customer Tenure (Days)",
                min_value=0,
                value=180
            )

            total_spend = st.number_input(
                "Total Spend (£)",
                min_value=0.0,
                value=1000.0
            )

            invoice_count = st.number_input(
                "Invoice Count",
                min_value=0,
                value=5
            )

        with c2:

            product_count = st.number_input(
                "Product Count",
                min_value=0,
                value=10
            )

            transaction_lines = st.number_input(
                "Transaction Lines",
                min_value=0,
                value=20
            )

            average_order_value = st.number_input(
                "Average Order Value (£)",
                min_value=0.0,
                value=200.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        if invoice_count == 0:
            st.error("Invoice count must be greater than zero.")

        elif transaction_lines < invoice_count:
            st.error(
                "Transaction lines cannot be fewer than invoices."
            )

        else:

            # The training notebook applies log1p to these five
            # non-negative count/value features before the pipeline.
            # Recency_Days and Tenure_Days remain in raw days.
            input_data = pd.DataFrame([{
                "Recency_Days": float(recency),
                "Tenure_Days": float(tenure),
                "Total_Spend": float(np.log1p(total_spend)),
                "Invoice_Count": float(np.log1p(invoice_count)),
                "Product_Count": float(np.log1p(product_count)),
                "Transaction_Lines": float(np.log1p(transaction_lines)),
                "Average_Order_Value": float(np.log1p(average_order_value))
            }])

            try:

                # Preserve the exact feature order used during training.
                feature_names = metadata["features"]
                X = input_data.loc[:, feature_names].astype(float)

                # Select the probability column for churn class 1 explicitly.
                probabilities = model.predict_proba(X)[0]
                classes = list(model.classes_)
                if 1 not in classes:
                    raise ValueError(
                        f"Expected churn class 1, but model classes are {classes}"
                    )

                probability = float(probabilities[classes.index(1)])
                probability = min(max(probability, 0.0), 1.0)

                st.divider()
                st.subheader("Prediction Results")

                result_col1, result_col2 = st.columns(2)
                result_col1.metric(
                    "Predicted Churn Probability",
                    f"{probability:.4%}"
                )
                result_col2.metric(
                    "Risk Category",
                    "HIGH" if probability >= 0.70
                    else "MEDIUM" if probability >= 0.40
                    else "LOW"
                )

                st.progress(probability)
                st.caption(
                    "The model applies the training-time log1p transformations "
                    "to spend, invoice count, product count, transaction lines, "
                    "and average order value before prediction."
                )
                st.info(
                    "Risk bands: LOW < 40%; MEDIUM 40% to < 70%; "
                    "HIGH >= 70%. This is a model-estimated probability, "
                    "not a guarantee that the customer will churn."
                )

                if probability >= 0.70:
                    st.error(
                        "HIGH RISK: Customer requires immediate "
                        "retention attention."
                    )
                elif probability >= 0.40:
                    st.warning(
                        "MEDIUM RISK: Customer should be monitored."
                    )
                else:
                    st.success(
                        "LOW RISK: Customer currently has a lower "
                        "predicted churn probability."
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "ANTBOX | Customer Churn & Retention Intelligence "
    "| Powered by Machine Learning"
)
