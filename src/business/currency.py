"""
Currency Conversion & Multi-Currency Management Module.

Provides dynamic auto-conversion from base dataset currency (GBP £)
to user-selected currencies, including Indian Rupee (INR ₹), US Dollar (USD $),
Euro (EUR €), UAE Dirham (AED), Australian Dollar (AUD A$), Canadian Dollar (CAD C$),
and British Pound (GBP £).
"""

from typing import Dict, Any, Tuple, Optional
import streamlit as st

BASE_CURRENCY_CODE = "GBP"
BASE_CURRENCY_SYMBOL = "£"

# Supported currency dictionary with standard live conversion rates from 1 GBP
CURRENCY_CONFIG: Dict[str, Dict[str, Any]] = {
    "INR": {
        "code": "INR",
        "symbol": "₹",
        "name": "Indian Rupee (INR ₹)",
        "rate": 108.50,
        "format": "₹{:,.2f}",
        "short_format": "₹{:,.0f}",
    },
    "GBP": {
        "code": "GBP",
        "symbol": "£",
        "name": "British Pound (GBP £)",
        "rate": 1.00,
        "format": "£{:,.2f}",
        "short_format": "£{:,.0f}",
    },
    "USD": {
        "code": "USD",
        "symbol": "$",
        "name": "US Dollar (USD $)",
        "rate": 1.30,
        "format": "${:,.2f}",
        "short_format": "${:,.0f}",
    },
    "EUR": {
        "code": "EUR",
        "symbol": "€",
        "name": "Euro (EUR €)",
        "rate": 1.18,
        "format": "€{:,.2f}",
        "short_format": "€{:,.0f}",
    },
    "AED": {
        "code": "AED",
        "symbol": "AED ",
        "name": "UAE Dirham (AED)",
        "rate": 4.77,
        "format": "AED {:,.2f}",
        "short_format": "AED {:,.0f}",
    },
    "AUD": {
        "code": "AUD",
        "symbol": "A$",
        "name": "Australian Dollar (AUD A$)",
        "rate": 1.95,
        "format": "A${:,.2f}",
        "short_format": "A${:,.0f}",
    },
    "CAD": {
        "code": "CAD",
        "symbol": "C$",
        "name": "Canadian Dollar (CAD C$)",
        "rate": 1.76,
        "format": "C${:,.2f}",
        "short_format": "C${:,.0f}",
    },
}

DEFAULT_CURRENCY = "INR"  # Auto-selected default as requested by user

_BARE_MODE_STATE: Dict[str, Any] = {
    "preferred_currency": DEFAULT_CURRENCY,
    "custom_currency_rates": {},
}


def _get_state() -> Any:
    """Safely retrieves active session state or fallback dictionary for bare scripts/tests."""
    try:
        if hasattr(st, "runtime") and hasattr(st.runtime, "exists") and st.runtime.exists():
            return st.session_state
    except Exception:
        pass
    return _BARE_MODE_STATE


def init_currency_state() -> None:
    """Ensures currency conversion session state is initialized."""
    state = _get_state()
    if "preferred_currency" not in state:
        state["preferred_currency"] = DEFAULT_CURRENCY
    if "custom_currency_rates" not in state:
        state["custom_currency_rates"] = {}


def get_current_currency() -> Dict[str, Any]:
    """
    Returns active currency details dict:
    {'code': 'INR', 'symbol': '₹', 'name': 'Indian Rupee (INR ₹)', 'rate': 108.50, 'format': '₹{:,.2f}'}
    """
    init_currency_state()
    state = _get_state()
    code = state.get("preferred_currency", DEFAULT_CURRENCY)

    if code not in CURRENCY_CONFIG:
        code = DEFAULT_CURRENCY

    cfg = dict(CURRENCY_CONFIG[code])
    custom_rates = state.get("custom_currency_rates", {})
    if code in custom_rates and custom_rates[code] is not None:
        cfg["rate"] = float(custom_rates[code])
    return cfg


def convert_from_gbp(amount_gbp: float, rate: Optional[float] = None) -> float:
    """Converts a monetary value in GBP to preferred currency."""
    if amount_gbp is None:
        return 0.0
    if rate is None:
        curr = get_current_currency()
        rate = curr["rate"]
    return float(amount_gbp) * float(rate)


def format_price(amount_gbp: float, decimals: int = 2, rate: Optional[float] = None, symbol: Optional[str] = None) -> str:
    """Converts and formats a monetary value into string with currency symbol."""
    curr = get_current_currency()
    use_rate = rate if rate is not None else curr["rate"]
    use_sym = symbol if symbol is not None else curr["symbol"]
    converted = convert_from_gbp(amount_gbp, rate=use_rate)
    if decimals == 0:
        return f"{use_sym}{converted:,.0f}"
    return f"{use_sym}{converted:,.{decimals}f}"


def render_currency_selector() -> Dict[str, Any]:
    """
    Renders the Currency Converter widget in the Streamlit UI.
    Allows user to select their desired currency and optionally customize the conversion rate.
    Returns the active currency dictionary.
    """
    init_currency_state()
    state = _get_state()

    st.sidebar.markdown("### 💱 Currency Converter")

    options = list(CURRENCY_CONFIG.keys())
    label_map = {k: CURRENCY_CONFIG[k]["name"] for k in options}

    current_code = state.get("preferred_currency", DEFAULT_CURRENCY)
    current_idx = options.index(current_code) if current_code in options else 0

    selected_name = st.sidebar.selectbox(
        "Which currency do you want?",
        options=[label_map[k] for k in options],
        index=current_idx,
        help="Converts all product prices, cart values, revenues, and sales metrics in real-time.",
    )

    # Reverse lookup code from selected name
    selected_code = next(k for k, v in label_map.items() if v == selected_name)
    if selected_code != state.get("preferred_currency"):
        state["preferred_currency"] = selected_code
        st.rerun()

    curr = get_current_currency()
    base_rate = CURRENCY_CONFIG[selected_code]["rate"]
    current_active_rate = curr["rate"]

    st.sidebar.caption(
        f"**Rate**: 1 {BASE_CURRENCY_SYMBOL} ({BASE_CURRENCY_CODE}) = "
        f"**{current_active_rate:,.2f} {curr['symbol']} ({curr['code']})**"
    )

    # Optional expander to inspect or adjust conversion rate
    with st.sidebar.expander("⚙️ Adjust Exchange Rate", expanded=False):
        st.caption("Standard rates are automatically preset. You can fine-tune or override the conversion rate below:")
        custom_rate_val = st.number_input(
            f"1 GBP = ({curr['symbol']}):",
            min_value=0.01,
            max_value=10000.0,
            value=float(current_active_rate),
            step=0.5 if selected_code == "INR" else 0.05,
            key=f"rate_input_{selected_code}",
        )
        if custom_rate_val != current_active_rate:
            state["custom_currency_rates"][selected_code] = custom_rate_val
            st.rerun()

        if custom_rate_val != base_rate:
            if st.button("Reset to Standard Rate", key=f"reset_rate_{selected_code}"):
                if selected_code in state.get("custom_currency_rates", {}):
                    del state["custom_currency_rates"][selected_code]
                st.rerun()

    st.sidebar.markdown("---")
    return curr
