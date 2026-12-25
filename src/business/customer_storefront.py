"""
Customer-Facing E-Commerce Storefront & Real-Time Personalized Recommender UI.

Provides an interactive shopping experience:
- Shopper Profile Switcher (Returning Loyal Customers vs. Guest Mode)
- Browsable Product Showcase with Search, Category Filters, and Sorting
- Real-Time Interactive Shopping Cart
- Live ML Recommendations (FP-Growth Bundles + Personalized Adaptive MBA)
- Transparent Recommendation Explanations
- One-Click Checkout Simulation with Receipt Generation
"""

import datetime
from typing import Any, Dict, List, Optional, Set
import pandas as pd
import streamlit as st

from src.business.universal_pipeline import build_recommender_from_bundle
from src.recommendation.personalized_mba import PersonalizedMBARecommender
from src.business.currency import (
    get_current_currency,
    convert_from_gbp,
    format_price,
)


def init_cart_session() -> None:
    """Initializes customer shopping session states."""
    if "customer_cart" not in st.session_state:
        st.session_state["customer_cart"] = {}  # {stock_code: {"quantity": int, "unit_price": float, "description": str}}
    if "selected_customer_id" not in st.session_state:
        st.session_state["selected_customer_id"] = None
    if "order_history" not in st.session_state:
        st.session_state["order_history"] = []
    if "last_checkout_order" not in st.session_state:
        st.session_state["last_checkout_order"] = None


def add_to_cart(stock_code: str, description: str, unit_price: float, qty: int = 1) -> None:
    """Adds or increments an item in the cart."""
    code = str(stock_code).strip().upper()
    cart = st.session_state["customer_cart"]
    if code in cart:
        cart[code]["quantity"] += qty
    else:
        cart[code] = {
            "description": description,
            "unit_price": float(unit_price),
            "quantity": qty,
        }
    st.session_state["customer_cart"] = cart


def remove_from_cart(stock_code: str) -> None:
    """Removes an item completely from the cart."""
    code = str(stock_code).strip().upper()
    if code in st.session_state["customer_cart"]:
        del st.session_state["customer_cart"][code]


def update_cart_quantity(stock_code: str, new_qty: int) -> None:
    """Updates the quantity of an item in the cart."""
    code = str(stock_code).strip().upper()
    if new_qty <= 0:
        remove_from_cart(code)
    elif code in st.session_state["customer_cart"]:
        st.session_state["customer_cart"][code]["quantity"] = new_qty


def clear_cart() -> None:
    """Empties the current cart."""
    st.session_state["customer_cart"] = {}


def render_customer_storefront(
    bundle: Dict[str, Any],
    recommender: Optional[PersonalizedMBARecommender] = None,
) -> None:
    """Renders the comprehensive customer shopping storefront."""
    init_cart_session()
    curr = get_current_currency()
    curr_symbol = curr["symbol"]
    curr_rate = curr["rate"]
    curr_code = curr["code"]

    df_clean = bundle["df"]
    products_df = bundle["products_df"].copy() if "products_df" in bundle and isinstance(bundle["products_df"], pd.DataFrame) else pd.DataFrame()
    customers_df = bundle.get("customers_df", pd.DataFrame())
    cust_history_df = bundle.get("cust_history_df", pd.DataFrame())
    desc_map = bundle.get("desc_map", {})

    # Ensure required columns exist in products_df for catalog display & sorting
    if not products_df.empty:
        if "order_count" not in products_df.columns:
            if "number_of_transactions" in products_df.columns:
                products_df["order_count"] = products_df["number_of_transactions"]
            elif "total_quantity" in products_df.columns:
                products_df["order_count"] = products_df["total_quantity"]
            else:
                products_df["order_count"] = 1

        if "average_unit_price" not in products_df.columns:
            if "UnitPrice" in products_df.columns:
                products_df["average_unit_price"] = products_df["UnitPrice"]
            elif "Price" in products_df.columns:
                products_df["average_unit_price"] = products_df["Price"]
            else:
                products_df["average_unit_price"] = 9.99

        if "category" not in products_df.columns:
            products_df["category"] = "General"

    if recommender is None:
        recommender = build_recommender_from_bundle(bundle)

    # -------------------------------------------------------------------------
    # Top Storefront Banner & Navigation Header
    # -------------------------------------------------------------------------
    st.markdown(
        """
        <style>
        .store-header {
            background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 15px rgba(30, 58, 138, 0.2);
        }
        .store-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            color: #ffffff;
        }
        .store-subtitle {
            font-size: 1rem;
            opacity: 0.9;
            margin: 0.3rem 0 0 0;
            color: #e2e8f0;
        }
        .rec-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.04);
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .rec-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        }
        .badge-bundle {
            background-color: #ecfdf5;
            color: #065f46;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid #a7f3d0;
        }
        .badge-personalized {
            background-color: #eff6ff;
            color: #1e40af;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid #bfdbfe;
        }
        </style>
        <div class="store-header">
            <h1 class="store-title">🛍️ RetailPulse Customer Experience</h1>
            <p class="store-subtitle">Interactive E-Commerce Storefront powered by Real-Time Market Basket Analytics & Personalized AI Recommendations</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"💱 **Display Currency**: `{curr['name']}` (1 £ = {curr['rate']:,.2f} {curr_symbol}) "
        f"— switch currency or adjust rate anytime in the sidebar."
    )

    # -------------------------------------------------------------------------
    # Shopper Persona / Customer Auth Simulation Bar
    # -------------------------------------------------------------------------
    with st.container():
        profile_col1, profile_col2, profile_col3 = st.columns([2, 2, 1])

        customer_options = ["Guest Shopper (Cold Start)"]
        valid_cust_ids = []
        if not customers_df.empty:
            valid_cust_ids = [int(x) for x in customers_df["CustomerID"].dropna().unique()]
            # Show top 50 active customers with their spend for selection
            top_customers = customers_df.head(50)
            for _, c_row in top_customers.iterrows():
                cid = int(c_row["CustomerID"])
                tx_cnt = int(c_row.get("total_transactions", 1))
                spend = float(c_row.get("total_spend", 0.0))
                customer_options.append(f"Customer #{cid} ({tx_cnt} orders, {format_price(spend, decimals=0)} spend)")

        with profile_col1:
            selected_persona = st.selectbox(
                "👤 Current Shopper Profile:",
                customer_options,
                index=0 if st.session_state["selected_customer_id"] is None else (
                    [i for i, opt in enumerate(customer_options) if f"#{st.session_state['selected_customer_id']} " in opt] or [0]
                )[0],
                help="Switch between Guest (cold-start) and real returning customers from the active dataset.",
            )

            if "Guest Shopper" in selected_persona:
                current_cust_id = None
                st.session_state["selected_customer_id"] = None
            else:
                try:
                    current_cust_id = int(selected_persona.split("#")[1].split(" ")[0])
                    st.session_state["selected_customer_id"] = current_cust_id
                except Exception:
                    current_cust_id = None
                    st.session_state["selected_customer_id"] = None

        with profile_col2:
            if current_cust_id is not None:
                cust_match = customers_df[customers_df["CustomerID"] == current_cust_id]
                if not cust_match.empty:
                    c_row = cust_match.iloc[0]
                    rec_days = c_row.get("days_since_last_transaction", "N/A")
                    st.success(
                        f"✅ **Recognized Customer #{current_cust_id}**  \n"
                        f"• Total Orders: **{c_row.get('total_transactions', 1)}** | "
                        f"Spend: **{format_price(c_row.get('total_spend', 0.0))}** | "
                        f"Recency: **{rec_days} days** | Currency: **{curr_code} ({curr_symbol})**"
                    )
            else:
                st.info("ℹ️ **Browsing as Guest**: Recommendations use global popularity & real-time basket co-occurrence.")

        with profile_col3:
            cart_item_count = sum(item["quantity"] for item in st.session_state["customer_cart"].values())
            cart_total_val = sum(item["quantity"] * item["unit_price"] for item in st.session_state["customer_cart"].values())
            st.metric("🛒 Active Cart", f"{cart_item_count} items", format_price(cart_total_val))

    # Inspect customer history if returning customer
    if current_cust_id is not None and not cust_history_df.empty:
        with st.expander(f"📜 View Customer #{current_cust_id}'s Verified Purchase History", expanded=False):
            cust_tx = cust_history_df[cust_history_df["CustomerID"] == current_cust_id]
            if not cust_tx.empty:
                hist_disp = cust_tx[["StockCode", "purchase_count", "total_quantity", "total_spend"]].copy()
                hist_disp["Product"] = hist_disp["StockCode"].map(desc_map).fillna(hist_disp["StockCode"])
                hist_disp["total_spend"] = hist_disp["total_spend"] * curr_rate
                spend_col = f"Spend ({curr_symbol})"
                hist_disp.columns = ["StockCode", "Orders", "Units", spend_col, "Product Description"]
                st.dataframe(
                    hist_disp[["StockCode", "Product Description", "Orders", "Units", spend_col]]
                    .sort_values(by="Orders", ascending=False)
                    .head(10)
                    .style.format({spend_col: f"{curr_symbol}{{:,.2f}}"}),
                    use_container_width=True,
                    hide_index=True,
                )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Main 2-Column Layout: Catalog & Cart (Left) vs. ML Recommendations (Right)
    # -------------------------------------------------------------------------
    main_col_catalog, main_col_rec = st.columns([1.6, 1.4], gap="large")

    # =========================================================================
    # LEFT COLUMN: PRODUCT CATALOG & ACTIVE BASKET
    # =========================================================================
    with main_col_catalog:
        store_tabs = st.tabs(["🛍️ Product Catalog", "🧺 Active Cart / Basket", "🧾 Order Receipts"])

        # TAB 1: PRODUCT CATALOG
        with store_tabs[0]:
            st.subheader("Browse Product Catalog")

            # Catalog Filters
            filter_c1, filter_c2, filter_c3 = st.columns([2, 1.5, 1.5])

            categories = ["All Categories"]
            if "category" in products_df.columns:
                unique_cats = sorted([str(c) for c in products_df["category"].dropna().unique() if str(c).strip()])
                categories.extend(unique_cats)

            with filter_c1:
                selected_category = st.selectbox("Filter Category:", categories, index=0)
            with filter_c2:
                search_query = st.text_input("🔍 Search Products:", placeholder="e.g. Mug, Bag, Heart, Cakestand...")
            with filter_c3:
                sort_option = st.selectbox(
                    "Sort By:",
                    ["Popularity (Best Sellers)", "Price: Low to High", "Price: High to Low", "Alphabetical"],
                    index=0,
                )

            # Filter data
            filtered_prods = products_df.copy()
            if selected_category != "All Categories":
                filtered_prods = filtered_prods[filtered_prods["category"] == selected_category]

            if search_query.strip():
                q = search_query.strip().upper()
                filtered_prods = filtered_prods[
                    filtered_prods["StockCode"].str.contains(q, na=False)
                    | filtered_prods["Description"].str.contains(q, na=False)
                ]

            if sort_option == "Popularity (Best Sellers)":
                sort_col = "order_count" if "order_count" in filtered_prods.columns else ("number_of_transactions" if "number_of_transactions" in filtered_prods.columns else ("total_quantity" if "total_quantity" in filtered_prods.columns else None))
                if sort_col:
                    filtered_prods = filtered_prods.sort_values(by=sort_col, ascending=False)
            elif sort_option == "Price: Low to High":
                price_col = "average_unit_price" if "average_unit_price" in filtered_prods.columns else ("UnitPrice" if "UnitPrice" in filtered_prods.columns else None)
                if price_col:
                    filtered_prods = filtered_prods.sort_values(by=price_col, ascending=True)
            elif sort_option == "Price: High to Low":
                price_col = "average_unit_price" if "average_unit_price" in filtered_prods.columns else ("UnitPrice" if "UnitPrice" in filtered_prods.columns else None)
                if price_col:
                    filtered_prods = filtered_prods.sort_values(by=price_col, ascending=False)
            elif sort_option == "Alphabetical":
                if "Description" in filtered_prods.columns:
                    filtered_prods = filtered_prods.sort_values(by="Description", ascending=True)

            st.caption(f"Showing **{min(len(filtered_prods), 12)}** of **{len(filtered_prods)}** matching items.")

            # Catalog Grid (Showing top 12 items for clean UX)
            display_items = filtered_prods.head(12)

            for i in range(0, len(display_items), 2):
                row_items = display_items.iloc[i : i + 2]
                grid_cols = st.columns(2)

                for col_idx, (_, prod) in enumerate(row_items.iterrows()):
                    with grid_cols[col_idx]:
                        sku = str(prod["StockCode"])
                        desc = str(prod["Description"])
                        cat = str(prod.get("category", "General"))
                        price = float(prod.get("average_unit_price", 9.99))
                        orders = int(prod.get("order_count", prod.get("number_of_transactions", 0)))

                        with st.container(border=True):
                            st.markdown(f"**{desc}**")
                            st.caption(f"🏷️ `{sku}` | 📂 *{cat}*")
                            price_col, btn_col = st.columns([1, 1])
                            with price_col:
                                st.markdown(f"### {format_price(price)}")
                                st.caption(f"⭐ {orders:,} orders")
                            with btn_col:
                                if st.button("➕ Add to Cart", key=f"cat_add_{sku}_{i}_{col_idx}", use_container_width=True):
                                    add_to_cart(sku, desc, price, 1)
                                    st.toast(f"Added {desc[:25]} to cart!", icon="🛒")
                                    st.rerun()

        # TAB 2: ACTIVE CART / BASKET
        with store_tabs[1]:
            st.subheader("Your Shopping Cart")

            cart = st.session_state["customer_cart"]

            # Preset Basket Quick-Loaders for Fast Demonstrations
            with st.expander("⚡ Quick-Load Test Baskets (for testing recommendation triggers)", expanded=False):
                p_col1, p_col2, p_col3 = st.columns(3)
                with p_col1:
                    if st.button("🧁 Party & Cakestand Set", use_container_width=True):
                        clear_cart()
                        add_to_cart("22423", desc_map.get("22423", "REGENCY CAKESTAND 3 TIER"), 12.75, 1)
                        add_to_cart("22386", desc_map.get("22386", "JUMBO BAG PINK POLKADOT"), 2.08, 1)
                        st.rerun()
                with p_col2:
                    if st.button("🎒 Lunch Bags Duo", use_container_width=True):
                        clear_cart()
                        add_to_cart("20725", desc_map.get("20725", "LUNCH BAG RED RETROSPOT"), 1.65, 1)
                        add_to_cart("20727", desc_map.get("20727", "LUNCH BAG BLACK SKULL"), 1.65, 1)
                        st.rerun()
                with p_col3:
                    if st.button("🕯️ Tealights & Hearts", use_container_width=True):
                        clear_cart()
                        add_to_cart("85123A", desc_map.get("85123A", "WHITE HANGING HEART T-LIGHT HOLDER"), 2.95, 2)
                        add_to_cart("85099B", desc_map.get("85099B", "JUMBO BAG RED RETROSPOT"), 2.08, 1)
                        st.rerun()

            if not cart:
                st.info("🛒 Your cart is currently empty. Browse the catalog or click a Quick-Load basket to start shopping!")
            else:
                cart_rows = []
                subtotal = 0.0

                for sku, item in list(cart.items()):
                    qty = item["quantity"]
                    unit_p = item["unit_price"]
                    line_total = qty * unit_p
                    subtotal += line_total

                    with st.container(border=True):
                        c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                        with c1:
                            st.markdown(f"**{item['description']}**")
                            st.caption(f"SKU: `{sku}` | Unit Price: {format_price(unit_p)}")
                        with c2:
                            new_q = st.number_input(
                                "Qty",
                                min_value=1,
                                max_value=99,
                                value=qty,
                                step=1,
                                key=f"cart_qty_{sku}",
                                label_visibility="collapsed",
                            )
                            if new_q != qty:
                                update_cart_quantity(sku, new_q)
                                st.rerun()
                        with c3:
                            st.markdown(f"**{format_price(line_total)}**")
                        with c4:
                            if st.button("🗑️", key=f"del_{sku}", help="Remove from cart"):
                                remove_from_cart(sku)
                                st.rerun()

                st.markdown("---")
                tot_c1, tot_c2 = st.columns([2, 2])
                with tot_c1:
                    if st.button("🧹 Clear Entire Cart", type="secondary", use_container_width=True):
                        clear_cart()
                        st.rerun()
                with tot_c2:
                    st.markdown(f"### Total: {format_price(subtotal)}")

                # Checkout Button
                st.markdown("#### 💳 Simulated Checkout")
                ship_col1, ship_col2 = st.columns(2)
                with ship_col1:
                    shipping_opt = st.selectbox(
                        "Delivery Option:",
                        [
                            f"Standard Delivery ({format_price(3.99)})",
                            f"Express Courier ({format_price(7.99)})",
                            "Store Pickup (Free)",
                        ],
                    )
                with ship_col2:
                    payment_opt = st.selectbox("Payment Method:", ["Credit / Debit Card", "Digital Wallet", "Store Account Credit"])

                ship_fee = 0.0 if "Free" in shipping_opt else (7.99 if "Express" in shipping_opt else 3.99)
                grand_total = subtotal + ship_fee

                if st.button("🚀 Confirm & Place Order", type="primary", use_container_width=True):
                    order_num = f"INV-{int(datetime.datetime.now().timestamp()) % 1000000:06d}"
                    order_record = {
                        "order_id": order_num,
                        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "customer_id": current_cust_id or "Guest",
                        "items": list(cart.values()),
                        "item_count": sum(it["quantity"] for it in cart.values()),
                        "subtotal": subtotal,
                        "shipping_fee": ship_fee,
                        "grand_total": grand_total,
                        "payment_method": payment_opt,
                    }
                    st.session_state["order_history"].append(order_record)
                    st.session_state["last_checkout_order"] = order_record
                    clear_cart()
                    st.balloons()
                    st.success(f"🎉 Order **{order_num}** placed successfully! Receipt generated in Order Receipts tab.")
                    st.rerun()

        # TAB 3: ORDER RECEIPTS
        with store_tabs[2]:
            st.subheader("Simulated Order Receipts")
            if not st.session_state["order_history"]:
                st.info("No orders placed during this session yet. Complete checkout to view receipt here!")
            else:
                for ord_rec in reversed(st.session_state["order_history"]):
                    with st.container(border=True):
                        st.markdown(f"### 🧾 Order `{ord_rec['order_id']}`")
                        st.caption(f"📅 Placed: {ord_rec['date']} | Shopper: {ord_rec['customer_id']} | Method: {ord_rec['payment_method']}")
                        st.markdown(f"**Items ({ord_rec['item_count']} units):**")
                        for it in ord_rec["items"]:
                            st.write(f"- {it['quantity']}x **{it['description']}** ({format_price(it['unit_price'])} ea)")
                        st.markdown(f"**Grand Total Paid**: `{format_price(ord_rec['grand_total'])}`")

    # =========================================================================
    # RIGHT COLUMN: REAL-TIME ML RECOMMENDATIONS
    # =========================================================================
    with main_col_rec:
        current_basket_skus: Set[str] = set(st.session_state["customer_cart"].keys())

        st.subheader("🤖 AI Smart Recommendations")
        st.markdown(
            "Powered by the real machine learning pipeline: **FP-Growth Association Mining** + "
            "**Adaptive Personalized Recommender (Model G)**."
        )

        # ---------------------------------------------------------------------
        # WIDGET 1: FREQUENTLY BOUGHT TOGETHER (FP-GROWTH COMBOS)
        # ---------------------------------------------------------------------
        st.markdown("#### ⚡ Frequently Bought Together")
        st.caption("Empirical co-purchase synergy mined from thousands of real transactions.")

        if not current_basket_skus:
            st.info("💡 Add items to your cart to trigger basket co-occurrence bundles!")
        else:
            # Query candidate generator using active basket
            try:
                matching_rules = recommender.candidate_generator.find_matching_rules_list(
                    current_basket=current_basket_skus,
                    match_type="subset",
                    min_support=0.005,
                    min_confidence=0.10,
                    min_lift=1.00,
                )
            except Exception:
                matching_rules = []

            bundle_items: Dict[str, Dict[str, Any]] = {}
            for rule in matching_rules:
                consequents = rule["consequent_set"] - current_basket_skus
                for c_sku in consequents:
                    if c_sku not in bundle_items:
                        bundle_items[c_sku] = {
                            "sku": c_sku,
                            "rule": rule,
                            "lift": rule["lift"],
                            "confidence": rule["confidence"],
                        }
                    else:
                        if rule["lift"] > bundle_items[c_sku]["lift"]:
                            bundle_items[c_sku] = {
                                "sku": c_sku,
                                "rule": rule,
                                "lift": rule["lift"],
                                "confidence": rule["confidence"],
                            }

            top_bundles = sorted(bundle_items.values(), key=lambda x: x["lift"], reverse=True)[:3]

            if not top_bundles:
                st.caption("No specific high-lift bundle rules found for current combination. Displaying general complements.")
            else:
                for b_idx, b_item in enumerate(top_bundles):
                    b_sku = b_item["sku"]
                    b_desc = desc_map.get(b_sku, f"Product #{b_sku}")
                    prod_lookup = products_df[products_df["StockCode"] == b_sku]
                    b_price = float(prod_lookup["average_unit_price"].iloc[0]) if not prod_lookup.empty else 4.99
                    b_lift = b_item["lift"]
                    b_conf = b_item["confidence"] * 100

                    with st.container(border=True):
                        st.markdown(
                            f"<span class='badge-bundle'>🔥 {b_lift:.1f}x Co-Purchase Lift</span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"**{b_desc}**")
                        st.caption(f"SKU: `{b_sku}` | Co-occurs with items in basket in **{b_conf:.1f}%** of matching orders.")

                        b_c1, b_c2 = st.columns([1, 1])
                        with b_c1:
                            st.markdown(f"**{format_price(b_price)}**")
                        with b_c2:
                            if st.button("➕ Add to Cart", key=f"bundle_add_{b_sku}_{b_idx}", use_container_width=True):
                                add_to_cart(b_sku, b_desc, b_price, 1)
                                st.toast(f"Added {b_desc[:25]} to cart!", icon="🛒")
                                st.rerun()

        st.markdown("---")

        # ---------------------------------------------------------------------
        # WIDGET 2: PERSONALIZED FOR YOU (ADAPTIVE MODEL G)
        # ---------------------------------------------------------------------
        st.markdown("#### ✨ Personalized Just For You")
        st.caption("Combines Association Synergy, Personal Affinity, Recency Decay, and Category Balance.")

        try:
            rec_result = recommender.recommend(
                current_basket=current_basket_skus,
                customer_id=current_cust_id,
                model_type="MODEL_G",
                top_k=5,
            )
            recommendations = rec_result.get("recommendations", [])
        except Exception as e:
            logger.warning(f"Recommender run failed: {e}")
            recommendations = []

        if not recommendations:
            st.info("Generating personalized recommendations...")
        else:
            for r_idx, rec in enumerate(recommendations[:5]):
                r_sku = rec.product_id
                r_desc = desc_map.get(r_sku, f"Product #{r_sku}")
                prod_lookup = products_df[products_df["StockCode"] == r_sku]
                r_price = float(prod_lookup["average_unit_price"].iloc[0]) if not prod_lookup.empty else 5.50
                r_score = rec.score
                r_why = rec.explanation

                with st.container(border=True):
                    tag_color = "badge-personalized"
                    tag_label = "🎯 Top AI Pick" if r_idx == 0 else f"Rank #{r_idx + 1}"
                    st.markdown(
                        f"<span class='{tag_color}'>{tag_label} • Match Score: {r_score:.2f}</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{r_desc}**")
                    st.caption(f"SKU: `{r_sku}`")
                    st.info(f"💡 **Why**: {r_why}")

                    r_c1, r_c2 = st.columns([1, 1])
                    with r_c1:
                        st.markdown(f"**{format_price(r_price)}**")
                    with r_c2:
                        if st.button("➕ Add to Cart", key=f"rec_add_{r_sku}_{r_idx}", use_container_width=True):
                            add_to_cart(r_sku, r_desc, r_price, 1)
                            st.toast(f"Added {r_desc[:25]} to cart!", icon="🛒")
                            st.rerun()
