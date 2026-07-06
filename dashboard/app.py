import os
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from theme import (
    COLORS,
    inject_theme,
    register_plotly_theme,
    icon_svg,
    page_header,
    section_label,
)

st.set_page_config(page_title="RetailPulse", page_icon="📈", layout="wide")
inject_theme()
register_plotly_theme()

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

REQUIRED_FILES = [
    "customers.csv",
    "transactions.csv",
    "products.csv",
    "customer_segments.csv",
    "demand_forecast.csv",
    "churn_scores.csv",
    "inventory_recommendations.csv",
]


@st.cache_data(show_spinner=False)
def load_data():
    missing = [
        f for f in REQUIRED_FILES if not os.path.exists(os.path.join(DATA_DIR, f))
    ]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    customers = pd.read_csv(
        os.path.join(DATA_DIR, "customers.csv"),
        parse_dates=["signup_date"],
        date_format="%Y-%m-%d",
    )
    transactions = pd.read_csv(
        os.path.join(DATA_DIR, "transactions.csv"),
        parse_dates=["date"],
        date_format="%Y-%m-%d",
    )
    products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
    segments = pd.read_csv(os.path.join(DATA_DIR, "customer_segments.csv"))
    forecast = pd.read_csv(
        os.path.join(DATA_DIR, "demand_forecast.csv"),
        parse_dates=["ds"],
        date_format="%Y-%m-%d",
    )
    churn = pd.read_csv(os.path.join(DATA_DIR, "churn_scores.csv"))
    inventory = pd.read_csv(os.path.join(DATA_DIR, "inventory_recommendations.csv"))
    return customers, transactions, products, segments, forecast, churn, inventory


@st.cache_data(show_spinner=False)
def load_metrics():
    metrics = {}
    for fname in ["forecast_metrics.json", "churn_metrics.json"]:
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                metrics[fname.replace(".json", "")] = json.load(f)
    return metrics


@st.cache_data(show_spinner=False)
def segment_profile(segments: pd.DataFrame) -> pd.DataFrame:
    return (
        segments.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .round(1)
        .sort_values("avg_monetary", ascending=False)
    )


with st.spinner("Loading pipeline outputs..."):
    try:
        customers, transactions, products, segments, forecast, churn, inventory = (
            load_data()
        )
    except FileNotFoundError as e:
        st.error(
            f"Missing data file(s): **{e}**.\n\n"
            "Run the batch pipeline first: `python src/run_pipeline.py`"
        )
        st.stop()
    metrics = load_metrics()

PAGES = [
    ("Overview", "overview"),
    ("Forecasting", "forecast"),
    ("Segmentation", "segments"),
    ("Churn Risk", "churn"),
    ("Inventory", "inventory"),
    ("What-If", "whatif"),
]

# --- Sidebar navigation ---
with st.sidebar:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;font-size:1.25rem;font-weight:700;padding:8px 0 4px 0">'
        f'{icon_svg("overview", size=24, color=COLORS["accent"])}RetailPulse</div>',
        unsafe_allow_html=True,
    )
    st.caption("Customer analytics & demand forecasting")
    st.markdown("---")

    section_label("Navigation")

    # Initialise the selected page index
    if "page_idx" not in st.session_state:
        st.session_state.page_idx = 0

    # Render nav items as icon (rendered SVG) + clickable label (plain text)
    for i, (label, icon) in enumerate(PAGES):
        is_active = st.session_state.page_idx == i
        icon_color = COLORS["accent"] if is_active else COLORS["text_muted"]
        c1, c2 = st.columns([0.15, 0.85])
        with c1:
            # Markdown renders the SVG properly (unsafe_allow_html=True)
            st.markdown(
                icon_svg(icon, size=16, color=icon_color),
                unsafe_allow_html=True,
            )
        with c2:
            kind = "primary" if is_active else "secondary"
            if st.button(
                label,
                key=f"nav_{i}_{label}",
                use_container_width=True,
                type=kind,
            ):
                st.session_state.page_idx = i
                st.rerun()

    selected_page = PAGES[st.session_state.page_idx][0]
    selected_icon = PAGES[st.session_state.page_idx][1]

    st.markdown("---")
    section_label("Pipeline status")
    if "forecast_metrics" in metrics and "churn_metrics" in metrics:
        st.markdown(
            f'{icon_svg("check", size=15, color=COLORS["positive"])}'
            f'<span style="color:{COLORS["text_muted"]};font-size:0.85rem">Last batch run: success</span>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric(
            "Forecast MAPE",
            f"{metrics['forecast_metrics'].get('overall_mape', 0):.1f}%",
        )
        c2.metric("Churn AUC", f"{metrics['churn_metrics'].get('auc_roc', 0):.3f}")
        st.caption(
            f"Recall (churn): {metrics['churn_metrics']['classification_report']['1']['recall']:.2f} "
            f"- Precision: {metrics['churn_metrics']['classification_report']['1']['precision']:.2f}"
        )
    else:
        st.warning("Model metrics not found - run src/run_pipeline.py.")

    st.markdown("---")
    st.caption("RetailPulse v2.1 - Zidio Development - 2026")

# --- Page content ---
if selected_page == "Overview":
    page_header(
        "Executive Overview", "End-to-end retail analytics at a glance", selected_icon
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${transactions['revenue'].sum()/1e6:,.2f}M")
    c2.metric("Total Customers", f"{len(customers):,}")
    c3.metric("Total Transactions", f"{len(transactions):,}")
    c4.metric("At-Risk Customers", f"{(churn['churn_risk_tier'] == 'High').sum():,}")

    section_label("Revenue trends")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            daily_rev = transactions.groupby("date")["revenue"].sum().reset_index()
            fig = px.line(daily_rev, x="date", y="revenue", title="Daily Revenue Trend")
            fig.update_traces(line_color=COLORS["accent"])
            fig.update_layout(yaxis_title="Revenue ($)", xaxis_title=None)
            st.plotly_chart(fig, width="stretch")
    with col2:
        with st.container(border=True):
            cat_rev = (
                transactions.groupby("category")["revenue"]
                .sum()
                .reset_index()
                .sort_values("revenue")
            )
            fig = px.bar(
                cat_rev,
                x="revenue",
                y="category",
                orientation="h",
                title="Revenue by Category",
            )
            fig.update_traces(marker_color=COLORS["accent"])
            fig.update_layout(xaxis_title="Revenue ($)", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")

    section_label("Customer composition")
    with st.container(border=True):
        seg_counts = segments["segment"].value_counts().reset_index()
        seg_counts.columns = ["segment", "count"]
        fig = px.pie(
            seg_counts,
            names="segment",
            values="count",
            hole=0.55,
            title="Segment Distribution",
        )
        st.plotly_chart(fig, width="stretch")

elif selected_page == "Forecasting":
    page_header(
        "Demand Forecasting",
        "Prophet-based 30-day ahead category demand forecasts",
        selected_icon,
    )

    categories = sorted(forecast["category"].unique().tolist())
    selected = st.selectbox("Category", categories, key="forecast_category")

    sub = forecast[forecast["category"] == selected]
    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sub["ds"],
                y=sub["yhat_ensemble"],
                name="Forecast",
                line=dict(color=COLORS["accent"], width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["ds"],
                y=sub["yhat_upper"],
                name="Upper bound",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["ds"],
                y=sub["yhat_lower"],
                name="90% confidence interval",
                fill="tonexty",
                line=dict(width=0),
                fillcolor="rgba(99,102,241,0.15)",
            )
        )
        fig.update_layout(
            title=f"30-day demand forecast - {selected}",
            xaxis_title=None,
            yaxis_title="Units",
        )
        st.plotly_chart(fig, width="stretch")

    if "forecast_metrics" in metrics:
        section_label("Model accuracy by category")
        m = {
            k: v for k, v in metrics["forecast_metrics"].items() if k != "overall_mape"
        }
        mape_df = pd.DataFrame(
            list(m.items()), columns=["category", "mape"]
        ).sort_values("mape")
        worst = mape_df.iloc[-1]
        with st.container(border=True):
            fig = px.bar(
                mape_df,
                x="mape",
                y="category",
                orientation="h",
                title="Forecast MAPE by category (lower is better, target <= 12%)",
            )
            fig.update_traces(
                marker_color=[
                    COLORS["negative"] if v > 12 else COLORS["accent"]
                    for v in mape_df["mape"]
                ]
            )
            fig.add_vline(
                x=12,
                line_dash="dash",
                line_color=COLORS["text_muted"],
                annotation_text="Target: 12%",
            )
            fig.update_layout(xaxis_title="MAPE (%)", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
        st.caption(
            f"{icon_svg('alert', size=14, color=COLORS['warn'])}"
            f"**{worst['category']}** has the highest error ({worst['mape']:.1f}% MAPE) - "
            f"consider category-specific seasonality tuning or an added demand regressor.",
            unsafe_allow_html=True,
        )

elif selected_page == "Segmentation":
    page_header(
        "Customer Segmentation", "RFM features clustered with K-Means", selected_icon
    )

    with st.container(border=True):
        fig = px.scatter_3d(
            segments,
            x="recency",
            y="frequency",
            z="monetary",
            color="segment",
            title="Customer segments in RFM space",
            opacity=0.7,
        )
        st.plotly_chart(fig, width="stretch")

    section_label("Segment profiles")
    profile = segment_profile(segments)
    with st.container(border=True):
        st.dataframe(profile, width="stretch")

    st.info(
        "**Reading this table:** Champions and Big Spenders carry the highest monetary value and lowest "
        "recency - they drive the majority of revenue and are good loyalty-program candidates. At Risk "
        "and Hibernating segments show high recency (long since last purchase) - cross-reference with the "
        "Churn Risk tab before running win-back campaigns, since not every high-recency customer is "
        "flagged as high churn-probability."
    )

elif selected_page == "Churn Risk":
    page_header(
        "Churn Risk",
        "XGBoost classifier scored on RFM + spend behavior features",
        selected_icon,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("High Risk", int((churn["churn_risk_tier"] == "High").sum()))
    c2.metric("Medium Risk", int((churn["churn_risk_tier"] == "Medium").sum()))
    c3.metric("Low Risk", int((churn["churn_risk_tier"] == "Low").sum()))

    if "churn_metrics" in metrics:
        cm = metrics["churn_metrics"]
        recall = cm["classification_report"]["1"]["recall"]
        if recall < 0.6:
            st.warning(
                f"{icon_svg('alert', size=15, color=COLORS['warn'])}"
                f"Model recall on churned customers is **{recall:.2f}** - roughly "
                f"{(1 - recall) * 100:.0f}% of customers who actually churn are not being flagged. "
                f"Treat the High-Risk list below as a partial view, not a complete one.",
                icon=None,
            )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            fig = px.histogram(
                churn,
                x="churn_probability",
                nbins=30,
                title="Churn probability distribution",
            )
            fig.update_traces(marker_color=COLORS["accent"])
            fig.update_layout(
                xaxis_title="Predicted churn probability", yaxis_title="Customers"
            )
            st.plotly_chart(fig, width="stretch")
    with col2:
        with st.container(border=True):
            fig2 = px.box(
                churn,
                x="segment",
                y="churn_probability",
                title="Churn probability by segment",
            )
            fig2.update_traces(marker_color=COLORS["accent"])
            st.plotly_chart(fig2, width="stretch")

    importance_path = os.path.join(MODEL_DIR, "churn_feature_importance.csv")
    if os.path.exists(importance_path):
        section_label("What drives churn predictions")
        importance = pd.read_csv(importance_path, index_col=0).head(10)
        importance.columns = ["importance"]
        with st.container(border=True):
            fig3 = px.bar(
                importance.sort_values("importance"),
                x="importance",
                y=importance.sort_values("importance").index,
                orientation="h",
                title="Top churn drivers (global feature importance)",
            )
            fig3.update_traces(marker_color=COLORS["accent"])
            fig3.update_layout(yaxis_title=None, xaxis_title="Relative importance")
            st.plotly_chart(fig3, width="stretch")
        st.caption(
            "Global importance shows which features matter on average across all customers. "
            "For a single customer's specific drivers, see per-customer SHAP explanations "
            "(models/churn_shap_values.csv, generated by src/churn_prediction.py)."
        )

    section_label("High-risk customer list")
    high_risk = churn[churn["churn_risk_tier"] == "High"].sort_values(
        "churn_probability", ascending=False
    )
    if high_risk.empty:
        st.info("No customers currently fall in the High risk tier.")
    else:
        with st.container(border=True):
            st.dataframe(high_risk.head(50), width="stretch")
        st.download_button(
            "Export high-risk customers (CSV)",
            high_risk.to_csv(index=False),
            file_name="high_risk_customers.csv",
        )

elif selected_page == "Inventory":
    page_header(
        "Inventory Optimization",
        "Reorder recommendations from forecasted demand",
        selected_icon,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Critical SKUs",
        int((inventory["stock_status"] == "Critical - Reorder Now").sum()),
    )
    c2.metric(
        "Low Stock SKUs", int((inventory["stock_status"] == "Low - Reorder Soon").sum())
    )
    c3.metric("Total Reorder Units", f"{inventory['recommended_order_qty'].sum():,.0f}")

    status_filter = st.multiselect(
        "Filter by status",
        inventory["stock_status"].unique(),
        default=list(inventory["stock_status"].unique()),
    )
    filtered = inventory[inventory["stock_status"].isin(status_filter)]

    if filtered.empty:
        st.info(
            "No SKUs match the current filter - try selecting a different stock status."
        )
    else:
        with st.container(border=True):
            top20 = filtered.sort_values("recommended_order_qty", ascending=False).head(
                20
            )
            fig = px.bar(
                top20,
                x="recommended_order_qty",
                y="product_name",
                color="stock_status",
                orientation="h",
                title="Top 20 recommended reorder quantities",
            )
            fig.update_layout(yaxis_title=None, xaxis_title="Recommended units")
            st.plotly_chart(fig, width="stretch")

        with st.container(border=True):
            st.dataframe(filtered, width="stretch")
        st.download_button(
            "Export inventory recommendations (CSV)",
            filtered.to_csv(index=False),
            file_name="inventory_recommendations.csv",
        )

elif selected_page == "What-If":
    page_header(
        "What-If Analysis",
        "Simulate how demand shifts affect safety stock needs",
        selected_icon,
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        with st.container(border=True):
            category = st.selectbox(
                "Category", sorted(forecast["category"].unique()), key="whatif_category"
            )
            demand_change = st.slider("Demand change (%)", -50, 100, 0, step=5)
            lead_time = st.slider("Lead time (days)", 1, 30, 7)

    sub = forecast[forecast["category"] == category].copy()
    sub["adjusted_demand"] = sub["yhat_ensemble"] * (1 + demand_change / 100)
    avg_daily = sub["adjusted_demand"].mean()
    recommended_stock = avg_daily * lead_time * 1.3

    with col2:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=sub["ds"],
                    y=sub["yhat_ensemble"],
                    name="Baseline",
                    line=dict(color=COLORS["text_muted"], width=2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=sub["ds"],
                    y=sub["adjusted_demand"],
                    name=f"Adjusted ({demand_change:+}%)",
                    line=dict(color=COLORS["accent"], width=2),
                )
            )
