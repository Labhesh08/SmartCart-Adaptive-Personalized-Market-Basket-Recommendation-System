"""
Retail Intelligence & Customer Experience Platform.

Features:
- Dual-Portal Architecture:
    1. Business Intelligence Console (Executive KPIs, Product Insights, Sales Analytics, Combos, Offers)
    2. Customer Storefront Experience (Catalog, Cart, Real-Time FP-Growth Bundles & Personalized MBA)
- Universal Dataset Engine:
    Upload ANY retail or transaction dataset (.csv, .xlsx, .parquet) with auto-column mapping.
    Instantly re-mines FP-growth rules and adapts the entire dashboard & customer recommender!

Run with:
    streamlit run business_dashboard.py
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.business.statistics import compute_overall_statistics
from src.business.product_insights import (
    get_frequently_ordered_products,
    get_product_sales_insight,
)
from src.business.combo_recommender import (
    get_top_product_combos,
    get_combos_for_product,
)
from src.business.offer_recommender import get_products_suitable_for_offers
from src.business.universal_pipeline import (
    CANONICAL_COLUMNS,
    detect_column_mapping,
    parse_uploaded_file,
    process_universal_dataset,
    build_recommender_from_bundle,
)
from src.business.customer_storefront import render_customer_storefront
from src.business.currency import (
    render_currency_selector,
    get_current_currency,
    convert_from_gbp,
    format_price,
)

# Set wide layout and professional page title
st.set_page_config(
    page_title="Retail Intelligence & Customer Experience",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_default_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Load and cache default UCI retail parquet datasets and association rules."""
    data_path = Path("data/processed/cleaned_online_retail.parquet")
    products_path = Path("data/processed/products.parquet")
    customers_path = Path("data/processed/customer_summary.parquet")
    rules_path = Path("models/fpgrowth_rules.parquet")

    df = pd.read_parquet(data_path) if data_path.exists() else pd.DataFrame()
    products_df = pd.read_parquet(products_path) if products_path.exists() else pd.DataFrame()
    customers_df = pd.read_parquet(customers_path) if customers_path.exists() else pd.DataFrame()
    rules_df = pd.read_parquet(rules_path) if rules_path.exists() else pd.DataFrame()

    if not products_df.empty and "order_count" not in products_df.columns:
        if "number_of_transactions" in products_df.columns:
            products_df["order_count"] = products_df["number_of_transactions"]
        elif "total_quantity" in products_df.columns:
            products_df["order_count"] = products_df["total_quantity"]

    if not df.empty and "LineRevenue" not in df.columns:
        df["LineRevenue"] = df["Quantity"] * df["UnitPrice"]
    if not df.empty and "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Build description lookup dictionary
    desc_map: Dict[str, str] = {}
    if not products_df.empty and "StockCode" in products_df.columns:
        for _, row in products_df.iterrows():
            code = str(row["StockCode"]).strip().upper()
            desc = str(row.get("Description", code)).strip()
            desc_map[code] = desc
    elif not df.empty:
        lookup = (
            df.dropna(subset=["StockCode", "Description"])
            .groupby("StockCode")["Description"]
            .first()
            .to_dict()
        )
        desc_map = {str(k).strip().upper(): str(v).strip() for k, v in lookup.items()}

    return df, products_df, customers_df, rules_df, desc_map


# Backward-compatible alias for unit test suite
load_all_data = load_default_data


def get_active_dataset_bundle() -> Dict[str, Any]:
    """Retrieves or initializes the active dataset bundle in session state."""
    if "active_dataset_bundle" not in st.session_state:
        df, products_df, customers_df, rules_df, desc_map = load_default_data()
        st.session_state["active_dataset_bundle"] = {
            "dataset_name": "UCI Online Retail (Default)",
            "df": df,
            "products_df": products_df,
            "customers_df": customers_df,
            "cust_history_df": pd.read_parquet("data/processed/customer_history.parquet") if Path("data/processed/customer_history.parquet").exists() else pd.DataFrame(),
            "rules_df": rules_df,
            "desc_map": desc_map,
            "total_rows": len(df),
            "total_invoices": df["InvoiceNo"].nunique() if not df.empty else 0,
            "total_products": df["StockCode"].nunique() if not df.empty else 0,
            "total_customers": df["CustomerID"].dropna().nunique() if not df.empty else 0,
            "is_default": True,
        }
    return st.session_state["active_dataset_bundle"]


def reset_to_default_dataset() -> None:
    """Resets active dataset back to the default UCI Online Retail dataset."""
    if "active_dataset_bundle" in st.session_state:
        del st.session_state["active_dataset_bundle"]
    if "active_recommender" in st.session_state:
        del st.session_state["active_recommender"]
    if "customer_cart" in st.session_state:
        st.session_state["customer_cart"] = {}
    st.toast("Reset to default UCI Online Retail dataset!", icon="🔄")


# Get the active dataset bundle
bundle = get_active_dataset_bundle()
df = bundle["df"]
products_df = bundle["products_df"]
customers_df = bundle["customers_df"]
rules_df = bundle["rules_df"]
desc_map = bundle["desc_map"]

# Caches recommender for active dataset bundle
if "active_recommender" not in st.session_state or st.session_state.get("recommender_dataset") != bundle["dataset_name"]:
    st.session_state["active_recommender"] = build_recommender_from_bundle(bundle)
    st.session_state["recommender_dataset"] = bundle["dataset_name"]
active_recommender = st.session_state["active_recommender"]

# ==============================================================================
# SIDEBAR NAVIGATION & PORTAL SELECTOR
# ==============================================================================
st.sidebar.markdown("# 🛒 Retail Intelligence")

# Multi-Currency Converter Feature
active_currency = render_currency_selector()
curr_symbol = active_currency["symbol"]
curr_rate = active_currency["rate"]
curr_code = active_currency["code"]

portal_mode = st.sidebar.radio(
    "Select Portal View:",
    [
        "🏪 Business Intelligence Console",
        "🛍️ Customer Storefront Experience",
    ],
    index=0,
)

st.sidebar.markdown("---")

# Active Dataset Status Card
st.sidebar.markdown(f"**Active Dataset**: `{bundle['dataset_name']}`")
st.sidebar.caption(f"📊 {bundle['total_rows']:,} records | {bundle['total_products']:,} SKUs")
if not bundle.get("is_default", False):
    if st.sidebar.button("🔄 Reset to Default UCI Dataset", use_container_width=True):
        reset_to_default_dataset()
        st.rerun()

st.sidebar.markdown("---")

# ==============================================================================
# PORTAL 2: 🛍️ CUSTOMER STOREFRONT EXPERIENCE
# ==============================================================================
if portal_mode == "🛍️ Customer Storefront Experience":
    render_customer_storefront(bundle, active_recommender)

# ==============================================================================
# PORTAL 1: 🏪 BUSINESS INTELLIGENCE CONSOLE
# ==============================================================================
else:
    page = st.sidebar.radio(
        "Navigation Menu",
        [
            "📊 Overview",
            "📦 Product Insights",
            "📈 Sales Analytics",
            "🔗 Combo Recommendations",
            "🏷️ Offer Opportunities",
            "📤 Upload & Change Dataset",
            "ℹ️ Data Limitations",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("⚡ **Engine**: FP-Growth Rules + Velocity Analytics")
    st.sidebar.caption("🤖 **AI Recommender**: Model G Adaptive Pipeline")

    # ==============================================================================
    # PAGE 1: 📊 OVERVIEW
    # ==============================================================================
    if page == "📊 Overview":
        st.title("📊 Executive Store Performance & KPIs")
        st.markdown(
            "Real-time overview of core retail KPIs, revenue generation, transaction volumes, "
            f"and customer purchasing behavior derived dynamically from **{bundle['dataset_name']}**."
        )

        if df.empty:
            st.error("No transaction data available in active dataset.")
        else:
            stats = compute_overall_statistics(df, customers_df)

            # KPI Metrics Cards (Row 1)
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Total Revenue", format_price(stats['total_revenue']))
            col2.metric("Total Orders", f"{stats['total_orders']:,}")
            col3.metric("Total Customers", f"{stats['total_customers']:,}")
            col4.metric("Total Products", f"{stats['total_products']:,}")
            col5.metric("Units Sold", f"{stats['total_units_sold']:,}")
            col6.metric("Avg Order Value", format_price(stats['avg_order_value']))

            st.markdown("---")

            # Secondary KPIs (Row 2)
            kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
            kpi_col1.info(f"📅 **Date Span**: {stats['date_range_start']} to {stats['date_range_end']}")
            kpi_col2.info(f"🧺 **Multi-Product Orders**: {stats['multi_product_orders_count']:,} ({stats['multi_product_orders_pct']:.1f}%)")
            kpi_col3.info(f"🔁 **Repeat Buyers**: {stats['repeat_customers_count']:,} ({stats['repeat_customers_pct']:.1f}%)")
            kpi_col4.info(f"📦 **Avg SKUs / Order**: {stats['avg_distinct_items_per_order']:.2f} items")

            st.markdown("### 📈 Revenue & Order Trajectory")

            # Time series aggregations (Daily)
            df_daily = (
                df.groupby(pd.Grouper(key="InvoiceDate", freq="D"))
                .agg(daily_revenue=("LineRevenue", "sum"), daily_orders=("InvoiceNo", "nunique"))
                .reset_index()
            )
            df_daily = df_daily[df_daily["daily_orders"] > 0]
            df_daily["converted_revenue"] = df_daily["daily_revenue"] * curr_rate

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig_rev = px.line(
                    df_daily,
                    x="InvoiceDate",
                    y="converted_revenue",
                    title=f"Daily Revenue Over Time ({curr_symbol})",
                    labels={"InvoiceDate": "Date", "converted_revenue": f"Revenue ({curr_symbol})"},
                    color_discrete_sequence=["#1f77b4"],
                )
                fig_rev.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_rev, use_container_width=True)

            with chart_col2:
                fig_ord = px.line(
                    df_daily,
                    x="InvoiceDate",
                    y="daily_orders",
                    title="Daily Order Volume Over Time",
                    labels={"InvoiceDate": "Date", "daily_orders": "Completed Orders"},
                    color_discrete_sequence=["#2ca02c"],
                )
                fig_ord.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_ord, use_container_width=True)

            # Top 10 Products by Revenue
            st.markdown("### 🏆 Top 10 Revenue-Generating Products")
            top10_rev = get_frequently_ordered_products(df, top_k=10, sort_by="revenue")
            if top10_rev:
                top10_df = pd.DataFrame(top10_rev)
                top10_df["converted_revenue"] = top10_df["total_revenue"] * curr_rate
                fig_top10 = px.bar(
                    top10_df.sort_values(by="converted_revenue", ascending=True),
                    x="converted_revenue",
                    y="description",
                    orientation="h",
                    text="converted_revenue",
                    title=f"Top 10 Products by Lifetime Revenue ({curr_symbol})",
                    labels={"converted_revenue": f"Total Revenue ({curr_symbol})", "description": "Product Description"},
                    color="converted_revenue",
                    color_continuous_scale="Viridis",
                )
                fig_top10.update_traces(texttemplate=f"{curr_symbol}%{{text:,.0f}}", textposition="outside")
                fig_top10.update_layout(
                    yaxis=dict(autorange="reversed"),
                    coloraxis_showscale=False,
                    margin=dict(l=20, r=40, t=40, b=20),
                    height=400,
                )
                st.plotly_chart(fig_top10, use_container_width=True)

    # ==============================================================================
    # PAGE 2: 📦 PRODUCT INSIGHTS
    # ==============================================================================
    elif page == "📦 Product Insights":
        st.title("📦 Product Performance & Rankings")
        st.markdown(
            "Analyze top-selling inventory by volume, order frequency, and financial revenue. "
            "Drill down into individual product sales trajectories and target markets."
        )

        col_ctrl1, col_ctrl2 = st.columns([1, 3])
        with col_ctrl1:
            top_k = st.radio("Select Top-K Items:", [5, 10, 20], index=1, horizontal=True)

        tab_qty, tab_orders, tab_rev, tab_sku = st.tabs([
            "📊 By Quantity Sold",
            "🛒 By Number of Orders",
            "💰 By Total Revenue",
            "🔍 Single SKU Lookup",
        ])

        with tab_qty:
            st.subheader(f"Top {top_k} Products by Quantity Sold")
            data_qty = get_frequently_ordered_products(df, top_k=top_k, sort_by="quantity")
            if data_qty:
                table_qty = pd.DataFrame(data_qty)[["rank", "stock_code", "description", "total_quantity", "order_count", "total_revenue"]].copy()
                table_qty["total_revenue"] = table_qty["total_revenue"] * curr_rate
                rev_col = f"Revenue ({curr_symbol})"
                table_qty.columns = ["Rank", "StockCode", "Product", "Quantity Sold", "Order Count", rev_col]

                col_t, col_c = st.columns([1, 1])
                with col_t:
                    st.dataframe(
                        table_qty.style.format({"Quantity Sold": "{:,}", "Order Count": "{:,}", rev_col: f"{curr_symbol}{{:,.2f}}"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                with col_c:
                    fig_q = px.bar(
                        table_qty,
                        x="Product",
                        y="Quantity Sold",
                        color="Quantity Sold",
                        title=f"Top {top_k} Products by Units Sold",
                        color_continuous_scale="Blues",
                    )
                    fig_q.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False, height=380)
                    st.plotly_chart(fig_q, use_container_width=True)

        with tab_orders:
            st.subheader(f"Top {top_k} Products by Order Frequency")
            data_ord = get_frequently_ordered_products(df, top_k=top_k, sort_by="order_count")
            if data_ord:
                table_ord = pd.DataFrame(data_ord)[["rank", "stock_code", "description", "order_count", "total_quantity", "total_revenue"]].copy()
                table_ord["total_revenue"] = table_ord["total_revenue"] * curr_rate
                rev_col = f"Revenue ({curr_symbol})"
                table_ord.columns = ["Rank", "StockCode", "Product", "Order Count", "Quantity Sold", rev_col]

                col_t, col_c = st.columns([1, 1])
                with col_t:
                    st.dataframe(
                        table_ord.style.format({"Order Count": "{:,}", "Quantity Sold": "{:,}", rev_col: f"{curr_symbol}{{:,.2f}}"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                with col_c:
                    fig_o = px.bar(
                        table_ord,
                        x="Product",
                        y="Order Count",
                        color="Order Count",
                        title=f"Top {top_k} Products by Unique Orders",
                        color_continuous_scale="Greens",
                    )
                    fig_o.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False, height=380)
                    st.plotly_chart(fig_o, use_container_width=True)

        with tab_rev:
            st.subheader(f"Top {top_k} Products by Revenue Generated")
            data_rev = get_frequently_ordered_products(df, top_k=top_k, sort_by="revenue")
            if data_rev:
                table_rev = pd.DataFrame(data_rev)[["rank", "stock_code", "description", "total_revenue", "order_count", "total_quantity"]].copy()
                table_rev["total_revenue"] = table_rev["total_revenue"] * curr_rate
                rev_col = f"Revenue ({curr_symbol})"
                table_rev.columns = ["Rank", "StockCode", "Product", rev_col, "Order Count", "Quantity Sold"]

                col_t, col_c = st.columns([1, 1])
                with col_t:
                    st.dataframe(
                        table_rev.style.format({rev_col: f"{curr_symbol}{{:,.2f}}", "Order Count": "{:,}", "Quantity Sold": "{:,}"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                with col_c:
                    fig_r = px.bar(
                        table_rev,
                        x="Product",
                        y=rev_col,
                        color=rev_col,
                        title=f"Top {top_k} Products by Sales Revenue ({curr_symbol})",
                        color_continuous_scale="Purples",
                    )
                    fig_r.update_layout(xaxis_tickangle=-45, coloraxis_showscale=False, height=380)
                    st.plotly_chart(fig_r, use_container_width=True)

        with tab_sku:
            st.subheader("🔍 Deep-Dive Single SKU Sales Inspection")
            available_codes = sorted(list(desc_map.keys()))
            if available_codes:
                default_idx = available_codes.index("85123A") if "85123A" in desc_map else 0
                selected_code = st.selectbox(
                    "Select or Type a StockCode:",
                    options=available_codes,
                    index=default_idx,
                )

                if selected_code:
                    insight = get_product_sales_insight(df, selected_code, products_df)
                    if insight:
                        st.markdown(f"### **[{insight['stock_code']}] {insight['description']}**")
                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("Lifetime Units Sold", f"{insight['total_quantity']:,}")
                        m2.metric("Total Orders", f"{insight['order_count']:,}")
                        m3.metric("Unique Buyers", f"{insight['customer_count']:,}")
                        m4.metric("Total Revenue", format_price(insight['total_revenue']))
                        m5.metric("Avg Unit Price", format_price(insight['avg_unit_price']))

                        st.markdown("---")
                        c1, c2 = st.columns(2)
                        with c1:
                            st.write("**Sales Date Span & Velocity:**")
                            st.write(f"- First Recorded Sale: `{insight['first_purchase_date']}`")
                            st.write(f"- Last Recorded Sale: `{insight['last_purchase_date']}`")
                            st.write(f"- Recent 90-Day Volume: **{insight['recent_90d_quantity']:,} units** across **{insight['recent_90d_orders']:,} orders**")
                        with c2:
                            st.write("**Top Purchasing Markets:**")
                            for country, qty in insight["top_countries"].items():
                                st.write(f"- **{country}**: {qty:,} units")
                    else:
                        st.warning(f"No records found for SKU '{selected_code}'.")

    # ==============================================================================
    # PAGE 3: 📈 SALES ANALYTICS
    # ==============================================================================
    elif page == "📈 Sales Analytics":
        st.title("📈 Sales & Demand Analytics")
        st.markdown(
            "Analyze macro sales patterns, seasonal trends, and order frequency across daily, "
            "weekly, and monthly aggregation intervals."
        )

        if df.empty:
            st.error("No transaction data available.")
        else:
            df_monthly = (
                df.groupby(pd.Grouper(key="InvoiceDate", freq="ME"))
                .agg(
                    monthly_revenue=("LineRevenue", "sum"),
                    monthly_orders=("InvoiceNo", "nunique"),
                    monthly_units=("Quantity", "sum"),
                )
                .reset_index()
            )
            df_monthly = df_monthly[df_monthly["monthly_orders"] > 0]

            if not df_monthly.empty:
                df_monthly["MonthLabel"] = df_monthly["InvoiceDate"].dt.strftime("%b %Y")
                best_sales_month = df_monthly.loc[df_monthly["monthly_revenue"].idxmax()]
                best_orders_month = df_monthly.loc[df_monthly["monthly_orders"].idxmax()]
                tot_rev = df_monthly["monthly_revenue"].sum()
                avg_mo_rev = df_monthly["monthly_revenue"].mean()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Best Sales Month", f"{best_sales_month['MonthLabel']}", format_price(best_sales_month['monthly_revenue']))
                m2.metric("Highest Order Month", f"{best_orders_month['MonthLabel']}", f"{best_orders_month['monthly_orders']:,} orders")
                m3.metric("Lifetime Revenue", format_price(tot_rev))
                m4.metric("Avg Monthly Revenue", format_price(avg_mo_rev))

                st.markdown("---")

                time_freq = st.radio(
                    "Select Time Granularity for Trends:",
                    ["Daily", "Weekly", "Monthly"],
                    index=2,
                    horizontal=True,
                )

                freq_code = {"Daily": "D", "Weekly": "W-MON", "Monthly": "ME"}[time_freq]

                df_trend = (
                    df.groupby(pd.Grouper(key="InvoiceDate", freq=freq_code))
                    .agg(
                        revenue=("LineRevenue", "sum"),
                        orders=("InvoiceNo", "nunique"),
                        units=("Quantity", "sum"),
                    )
                    .reset_index()
                )
                df_trend = df_trend[df_trend["orders"] > 0]
                df_trend["converted_revenue"] = df_trend["revenue"] * curr_rate

                fig_rev_trend = px.line(
                    df_trend,
                    x="InvoiceDate",
                    y="converted_revenue",
                    markers=True,
                    title=f"{time_freq} Revenue Trend ({curr_symbol})",
                    labels={"InvoiceDate": "Period", "converted_revenue": f"Revenue ({curr_symbol})"},
                    color_discrete_sequence=["#1f77b4"],
                )
                fig_rev_trend.update_layout(hovermode="x unified")
                st.plotly_chart(fig_rev_trend, use_container_width=True)

                col_trend1, col_trend2 = st.columns(2)
                with col_trend1:
                    fig_ord_trend = px.bar(
                        df_trend,
                        x="InvoiceDate",
                        y="orders",
                        title=f"{time_freq} Completed Orders Trend",
                        labels={"InvoiceDate": "Period", "orders": "Order Count"},
                        color_discrete_sequence=["#2ca02c"],
                    )
                    fig_ord_trend.update_layout(hovermode="x unified")
                    st.plotly_chart(fig_ord_trend, use_container_width=True)

                with col_trend2:
                    fig_unit_trend = px.line(
                        df_trend,
                        x="InvoiceDate",
                        y="units",
                        markers=True,
                        title=f"{time_freq} Quantity of Units Sold",
                        labels={"InvoiceDate": "Period", "units": "Units Sold"},
                        color_discrete_sequence=["#ff7f0e"],
                    )
                    fig_unit_trend.update_layout(hovermode="x unified")
                    st.plotly_chart(fig_unit_trend, use_container_width=True)

    # ==============================================================================
    # PAGE 4: 🔗 COMBO RECOMMENDATIONS
    # ==============================================================================
    elif page == "🔗 Combo Recommendations":
        st.title("🔗 Product Combo & Bundle Recommendations")
        st.markdown(
            "Leverage empirical association rules generated by **FP-Growth Mining** to design high-conversion "
            "product bundles, cross-selling placements, and checkout promotions."
        )

        if rules_df.empty:
            st.warning("No association rules available in active dataset. Upload a transaction dataset or lower min_support.")
        else:
            tab_top_combos, tab_search_combos = st.tabs([
                "🏆 Top Cross-Selling Bundles",
                "🔍 Product Synergy Search",
            ])

            with tab_top_combos:
                st.subheader("Top Product Bundle Combinations")
                col_f1, col_f2, col_f3 = st.columns(3)
                with col_f1:
                    top_combos_k = st.selectbox("Number of Combos:", [5, 10, 20, 50], index=1)
                with col_f2:
                    min_lift = st.slider("Minimum Lift Threshold:", min_value=1.0, max_value=80.0, value=2.0, step=0.5)
                with col_f3:
                    min_conf = st.slider("Minimum Confidence (%):", min_value=10, max_value=95, value=20, step=5) / 100.0

                combos = get_top_product_combos(
                    rules_df,
                    desc_map=desc_map,
                    top_k=top_combos_k,
                    min_lift=min_lift,
                    min_confidence=min_conf,
                )

                if not combos:
                    st.warning("No association rules match the selected thresholds. Try lowering Lift or Confidence.")
                else:
                    for c in combos:
                        ant_text = " + ".join([f"**[{code}]** {desc_map.get(code, code)}" for code in c["antecedent_codes"]])
                        con_text = " + ".join([f"**[{code}]** {desc_map.get(code, code)}" for code in c["consequent_codes"]])

                        with st.container(border=True):
                            st.markdown(f"#### 🏷️ Combo #{c['rank']}")
                            c_col1, c_col2 = st.columns([3, 2])
                            with c_col1:
                                st.markdown(f"🛒 **If Customer Buys**: {ant_text}")
                                st.markdown(f"➡️ **Recommend Bundle**: {con_text}")
                                st.caption(f"📌 **Merchandising Tip**: {c['strategy']}")
                            with c_col2:
                                m_l, m_c, m_s = st.columns(3)
                                m_l.metric("Synergy Lift", f"{c['lift']:.2f}x")
                                m_c.metric("Confidence", f"{c['confidence']*100:.1f}%")
                                m_s.metric("Support", f"{c['support']*100:.2f}%")

            with tab_search_combos:
                st.subheader("🔍 Search Associated Items for a Specific Product")
                avail_items = sorted(list(desc_map.keys()))
                if avail_items:
                    search_code = st.selectbox(
                        "Select Target Product:",
                        options=avail_items,
                        index=avail_items.index("22916") if "22916" in desc_map else 0,
                        key="combo_search_select",
                    )

                    if search_code:
                        matches = get_combos_for_product(rules_df, search_code, desc_map=desc_map, top_k=5)
                        target_desc = desc_map.get(search_code, search_code)
                        st.markdown(f"### Associated Products for: **[{search_code}] {target_desc}**")

                        if not matches:
                            st.info(f"No high-synergy association rules found for [{search_code}].")
                        else:
                            for m in matches:
                                partner_text = " + ".join([f"**[{c}]** {desc_map.get(c, c)}" for c in m["partner_codes"]])
                                with st.container(border=True):
                                    p_col1, p_col2 = st.columns([3, 2])
                                    with p_col1:
                                        st.markdown(f"📦 **Synergy Partner**: {partner_text}")
                                        st.markdown(f"🔗 **Relationship**: `{m['relationship']}`")
                                        st.caption(f"💡 {m['strategy']}")
                                    with p_col2:
                                        l_col, c_col = st.columns(2)
                                        l_col.metric("Lift", f"{m['lift']:.2f}x")
                                        c_col.metric("Confidence", f"{m['confidence']*100:.1f}%")

    # ==============================================================================
    # PAGE 5: 🏷️ OFFER OPPORTUNITIES
    # ==============================================================================
    elif page == "🏷️ Offer Opportunities":
        st.title("🏷️ Promotional Offer & Clearance Opportunities")
        st.markdown(
            "Identify products with strong historical sales volume that are experiencing recent "
            "demand velocity decline. Suggest explainable promotional strategies."
        )

        col_o1, col_o2, col_o3 = st.columns(3)
        with col_o1:
            offer_k = st.selectbox("Top Candidate Count:", [5, 10, 20], index=1)
        with col_o2:
            min_hist = st.slider("Min Historical Orders:", min_value=3, max_value=50, value=10, step=1)
        with col_o3:
            demand_thresh = st.slider("Demand Velocity Drop Threshold (%):", min_value=20, max_value=90, value=40, step=5) / 100.0

        offers = get_products_suitable_for_offers(
            df,
            recent_days=90,
            min_historical_orders=min_hist,
            demand_drop_threshold=demand_thresh,
            top_k=offer_k,
        )

        if not offers:
            st.info("No items qualify for promotional offers under these thresholds. Try lowering Min Historical Orders.")
        else:
            table_offers = pd.DataFrame(offers)[
                [
                    "rank", "stock_code", "description", "historical_orders", "recent_orders",
                    "historical_revenue", "recent_revenue", "demand_change_pct", "trend", "reason"
                ]
            ].copy()
            table_offers["historical_revenue"] = table_offers["historical_revenue"] * curr_rate
            table_offers["recent_revenue"] = table_offers["recent_revenue"] * curr_rate
            hist_rev_col = f"Hist Revenue ({curr_symbol})"
            rec_rev_col = f"Recent Revenue ({curr_symbol})"
            table_offers.columns = [
                "Rank", "StockCode", "Product", "Hist Orders", "Recent Orders",
                hist_rev_col, rec_rev_col, "Demand Change", "Trend", "Reason"
            ]

            st.dataframe(
                table_offers.style.format({
                    "Hist Orders": "{:,}",
                    "Recent Orders": "{:,}",
                    hist_rev_col: f"{curr_symbol}{{:,.2f}}",
                    rec_rev_col: f"{curr_symbol}{{:,.2f}}",
                    "Demand Change": "{:.1f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )

    # ==============================================================================
    # PAGE 6: 📤 UPLOAD & CHANGE DATASET (UNIVERSAL ENGINE)
    # ==============================================================================
    elif page == "📤 Upload & Change Dataset":
        st.title("📤 Universal Dataset Uploader & Dynamic Retraining")
        st.markdown(
            "Make this platform **Universal**: Upload **any retail or transactional dataset** (.csv, .xlsx, .parquet).  \n"
            "The system automatically detects column mappings, cleans and validates records, aggregates product "
            "and customer analytics, and dynamically re-mines **FP-Growth Association Rules**. All owner analytics "
            "and the customer storefront update in real time!"
        )

        # Active Dataset Status Banner
        st.info(
            f"📁 **Currently Active Dataset**: **{bundle['dataset_name']}**  \n"
            f"• Records: **{bundle['total_rows']:,}** | Invoices: **{bundle['total_invoices']:,}** | "
            f"Products: **{bundle['total_products']:,}** | Rules: **{len(bundle['rules_df']):,}**"
        )

        upload_col1, upload_col2 = st.columns([3, 2])

        # Discover pre-loaded datasets from datasets/ or data/datasets/
        datasets_dir = Path("datasets")
        if not datasets_dir.exists():
            datasets_dir = Path("data/datasets")
        sample_dataset_files = sorted([f.name for f in datasets_dir.glob("*.csv")]) if datasets_dir.exists() else []

        with upload_col1:
            uploaded_file = st.file_uploader(
                "Upload Dataset File (.csv, .xlsx, .parquet):",
                type=["csv", "xlsx", "xls", "parquet"],
                help="Accepts any retail transaction log containing orders, products, and prices.",
            )
            sample_options = ["None (Upload custom file)"] + sample_dataset_files
            selected_sample = st.selectbox(
                "💡 Or select a ready-to-test sample dataset from datasets/ folder:",
                sample_options,
                index=0,
                help="Select one of the pre-loaded multi-industry retail datasets."
            )

        with upload_col2:
            st.markdown("### 🔄 Dataset Controls")
            if not bundle.get("is_default", False):
                if st.button("🔄 Revert to UCI Online Retail Dataset", use_container_width=True):
                    reset_to_default_dataset()
                    st.rerun()
            st.caption("Supports CSV, Excel, and Parquet. Column names do not have to match exactly; automatic smart matching will align them.")
            if sample_dataset_files:
                st.caption(f"📁 Available in `datasets/`: {', '.join(sample_dataset_files)}")

        # Determine target file to process
        target_file_source = None
        dataset_display_name = ""

        if uploaded_file is not None:
            target_file_source = uploaded_file
            dataset_display_name = uploaded_file.name
        elif selected_sample != "None (Upload custom file)":
            sample_file_path = datasets_dir / selected_sample
            if sample_file_path.exists():
                target_file_source = sample_file_path
                dataset_display_name = selected_sample

        if target_file_source is not None:
            st.markdown("---")
            st.subheader(f"📄 Inspecting: `{dataset_display_name}`")

            # Parse file
            try:
                raw_df = parse_uploaded_file(target_file_source)
                st.success(f"✅ Successfully loaded raw file: **{len(raw_df):,} rows** across **{raw_df.shape[1]} columns**.")
            except Exception as e:
                st.error(f"❌ Error reading file: {e}")
                raw_df = pd.DataFrame()

            if not raw_df.empty:
                # Raw data preview
                with st.expander("👀 View Raw Dataset Preview (First 5 Rows)", expanded=True):
                    st.dataframe(raw_df.head(5), use_container_width=True)

                st.markdown("### 🔀 Smart Column Mapping Configuration")
                st.markdown(
                    "Our AI auto-detector has pre-matched your dataset's columns below. "
                    "Review or adjust the mapping if necessary:"
                )

                detected_mapping = detect_column_mapping(raw_df.columns.tolist())
                raw_col_options = ["None / Auto-generate"] + list(raw_df.columns)

                map_col1, map_col2, map_col3, map_col4 = st.columns(4)

                user_mapping: Dict[str, Optional[str]] = {}

                with map_col1:
                    # InvoiceNo
                    inv_match = detected_mapping.get("InvoiceNo")
                    inv_idx = raw_col_options.index(inv_match) if inv_match in raw_col_options else 0
                    user_mapping["InvoiceNo"] = st.selectbox("Invoice / Order ID *", raw_col_options, index=inv_idx)

                    # StockCode
                    sku_match = detected_mapping.get("StockCode")
                    sku_idx = raw_col_options.index(sku_match) if sku_match in raw_col_options else 0
                    user_mapping["StockCode"] = st.selectbox("Product Code / SKU *", raw_col_options, index=sku_idx)

                with map_col2:
                    # Description
                    desc_match = detected_mapping.get("Description")
                    desc_idx = raw_col_options.index(desc_match) if desc_match in raw_col_options else 0
                    user_mapping["Description"] = st.selectbox("Product Name / Description", raw_col_options, index=desc_idx)

                    # Quantity
                    qty_match = detected_mapping.get("Quantity")
                    qty_idx = raw_col_options.index(qty_match) if qty_match in raw_col_options else 0
                    user_mapping["Quantity"] = st.selectbox("Quantity Sold *", raw_col_options, index=qty_idx)

                with map_col3:
                    # UnitPrice
                    price_match = detected_mapping.get("UnitPrice")
                    price_idx = raw_col_options.index(price_match) if price_match in raw_col_options else 0
                    user_mapping["UnitPrice"] = st.selectbox("Unit Price / Amount *", raw_col_options, index=price_idx)

                    # CustomerID
                    cust_match = detected_mapping.get("CustomerID")
                    cust_idx = raw_col_options.index(cust_match) if cust_match in raw_col_options else 0
                    user_mapping["CustomerID"] = st.selectbox("Customer / User ID", raw_col_options, index=cust_idx)

                with map_col4:
                    # InvoiceDate
                    date_match = detected_mapping.get("InvoiceDate")
                    date_idx = raw_col_options.index(date_match) if date_match in raw_col_options else 0
                    user_mapping["InvoiceDate"] = st.selectbox("Transaction Date", raw_col_options, index=date_idx)

                    # Country
                    country_match = detected_mapping.get("Country")
                    country_idx = raw_col_options.index(country_match) if country_match in raw_col_options else 0
                    user_mapping["Country"] = st.selectbox("Country / Market", raw_col_options, index=country_idx)

                # Clean mapping dictionary
                clean_mapping = {
                    k: (None if v == "None / Auto-generate" else v)
                    for k, v in user_mapping.items()
                }

                st.markdown("### ⚙️ Association Mining Sensitivity")
                tune_c1, tune_c2 = st.columns(2)
                with tune_c1:
                    custom_min_supp = st.slider(
                        "Initial Minimum Support Threshold:",
                        min_value=0.001,
                        max_value=0.05,
                        value=0.01,
                        step=0.001,
                        format="%.3f",
                        help="Adaptive mining will automatically relax this if too few rules are found.",
                    )
                with tune_c2:
                    custom_min_conf = st.slider(
                        "Minimum Rule Confidence (%):",
                        min_value=5,
                        max_value=80,
                        value=10,
                        step=5,
                    ) / 100.0

                # Action button
                st.markdown("---")
                if st.button("🚀 Process & Apply Dataset to Dashboard & Store", type="primary", use_container_width=True):
                    with st.spinner("Processing dataset, cleaning transactions, and mining association rules..."):
                        try:
                            new_bundle = process_universal_dataset(
                                raw_df=raw_df,
                                column_mapping=clean_mapping,
                                min_support=custom_min_supp,
                                min_confidence=custom_min_conf,
                                dataset_name=dataset_display_name,
                            )
                            new_bundle["is_default"] = False

                            # Re-initialize recommender
                            new_recommender = build_recommender_from_bundle(new_bundle)

                            # Save to session state
                            st.session_state["active_dataset_bundle"] = new_bundle
                            st.session_state["active_recommender"] = new_recommender
                            st.session_state["recommender_dataset"] = new_bundle["dataset_name"]
                            st.session_state["customer_cart"] = {}

                            st.success(
                                f"🎉 Dataset **{new_bundle['dataset_name']}** successfully activated in {new_bundle['process_time_sec']}s!  \n"
                                f"• Valid Rows: **{new_bundle['total_rows']:,}**  \n"
                                f"• Unique Invoices: **{new_bundle['total_invoices']:,}**  \n"
                                f"• Products Cataloged: **{new_bundle['total_products']:,}**  \n"
                                f"• Association Rules Mined: **{len(new_bundle['rules_df']):,}**"
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Failed to process dataset: {e}")

    # ==============================================================================
    # PAGE 7: ℹ️ DATA LIMITATIONS
    # ==============================================================================
    elif page == "ℹ️ Data Limitations":
        st.title("ℹ️ Dataset Limitations & System Principles")
        st.markdown(
            "Academic and architectural transparency regarding transactional data analysis "
            "and analytical boundaries."
        )

        col_l1, col_l2 = st.columns(2)

        with col_l1:
            st.markdown("### ✅ Supported Analytics")
            st.success(
                """
                - **Sales & Revenue Aggregations**: Accurate transaction-level sums (`Quantity × UnitPrice`).
                - **Demand Velocity Analysis**: Historical vs. recent ordering patterns across time.
                - **Product Rankings**: Ranked by orders, physical units, and financial returns.
                - **Market Basket Associations**: Unbiased FP-Growth itemset mining.
                - **Demand-Based Promotion Candidates**: Explainable velocity drop heuristics.
                - **Customer Personalization**: 5-case cold-start hierarchy & adaptive ranking.
                """
            )

        with col_l2:
            st.markdown("### ❌ Out-of-Scope / Unavailable Data")
            st.error(
                """
                - **No Product Expiry Dates**: Standard retail datasets do not record perishable goods expiry.
                - **No Warehouse Stock Counts**: Exact real-time physical warehouse inventory is unrecorded.
                - **No Supplier Wholesale Costs**: Purchase costs and gross profit margins are absent.
                - **No Stock-Out Logs**: Inability to purchase cannot be differentiated from zero buyer interest.
                """
            )

        st.markdown("---")
        st.markdown("### 🛡️ System Design Integrity Standards")
        st.markdown(
            """
            1. **Zero Hallucinated Data**: No synthetic expiry dates or fabricated warehouse stock numbers are introduced.
            2. **Explainable Recommendations**: Offers and combo suggestions are grounded purely in empirical statistics and association mining metrics (Support, Confidence, Lift).
            3. **Universal Compatibility**: Any retail dataset can be uploaded, automatically mapped, and immediately deployed.
            """
        )
