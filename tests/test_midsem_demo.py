"""
Unit and Integration Tests for Mid-Semester Presentation Demo Application.
"""

import pytest
from midsem_demo import MidsemDemoApp


def test_midsem_demo_lazy_load():
    """Verify MidsemDemoApp lazy loads datasets, rules, and recommender engine."""
    demo = MidsemDemoApp()
    assert not demo.is_loaded
    demo.lazy_load_engine()
    assert demo.is_loaded
    assert demo.df_clean is not None
    assert demo.rules_df is not None
    assert demo.recommender is not None
    assert len(demo.product_desc_map) > 0


def test_midsem_demo_summary_execution(capsys):
    """Verify MidsemDemoApp runs full automated summary demo without error."""
    demo = MidsemDemoApp()
    demo.run_summary()
    captured = capsys.readouterr()
    assert "MID-SEMESTER PROJECT AUTOMATED SUMMARY DEMO" in captured.out
    assert "DATASET OVERVIEW" in captured.out
    assert "TOP MINED ASSOCIATION RULES SAMPLE" in captured.out
    assert "TOP-5 RECOMMENDATIONS" in captured.out
    assert "MODEL COMPARISON" in captured.out
    assert "EVALUATION" in captured.out
    assert "Mid-Semester Summary Demo completed successfully" in captured.out
