"""
Unit tests for Multi-Currency Auto Converter Module (src.business.currency).
"""

import pytest
from src.business.currency import (
    CURRENCY_CONFIG,
    DEFAULT_CURRENCY,
    BASE_CURRENCY_CODE,
    BASE_CURRENCY_SYMBOL,
    get_current_currency,
    convert_from_gbp,
    format_price,
    _get_state,
)


def test_default_currency_is_inr():
    """Verify that default currency is Indian Rupee (INR ₹)."""
    assert DEFAULT_CURRENCY == "INR"
    curr = get_current_currency()
    assert curr["code"] == "INR"
    assert curr["symbol"] == "₹"
    assert curr["rate"] == 108.50


def test_convert_from_gbp_standard():
    """Verify standard currency conversions from GBP."""
    # 10 GBP to INR
    inr_val = convert_from_gbp(10.0, rate=108.50)
    assert inr_val == 1085.0

    # 10 GBP to USD
    usd_val = convert_from_gbp(10.0, rate=1.30)
    assert usd_val == 13.0

    # 10 GBP to EUR
    eur_val = convert_from_gbp(10.0, rate=1.18)
    assert round(eur_val, 2) == 11.80

    # 10 GBP to GBP (1:1)
    gbp_val = convert_from_gbp(10.0, rate=1.00)
    assert gbp_val == 10.0


def test_convert_from_gbp_edge_cases():
    """Verify conversion handles zero, negative, and None safely."""
    assert convert_from_gbp(0.0) == 0.0
    assert convert_from_gbp(None) == 0.0
    assert convert_from_gbp(-5.0, rate=100.0) == -500.0


def test_format_price_default():
    """Verify string formatting with currency symbols and thousand commas."""
    # Default is INR (₹) at 108.50
    formatted = format_price(10.0, rate=108.50, symbol="₹")
    assert formatted == "₹1,085.00"

    formatted_zero_dec = format_price(10.0, decimals=0, rate=108.50, symbol="₹")
    assert formatted_zero_dec == "₹1,085"

    formatted_usd = format_price(100.0, rate=1.30, symbol="$")
    assert formatted_usd == "$130.00"

    formatted_gbp = format_price(50.25, rate=1.0, symbol="£")
    assert formatted_gbp == "£50.25"


def test_custom_rate_override():
    """Verify that a user-specified custom exchange rate correctly overrides base rate."""
    state = _get_state()
    state["preferred_currency"] = "INR"
    state["custom_currency_rates"]["INR"] = 110.0

    curr = get_current_currency()
    assert curr["rate"] == 110.0

    assert convert_from_gbp(10.0) == 1100.0
    assert format_price(10.0) == "₹1,100.00"

    # Reset
    del state["custom_currency_rates"]["INR"]
    curr_reset = get_current_currency()
    assert curr_reset["rate"] == 108.50
