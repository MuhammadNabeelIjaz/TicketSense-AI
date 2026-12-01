"""Automated edge-case tests for validation, short/misspelled/ambiguous/out-of-category inputs, and CSV handling."""

import pytest
import pandas as pd

from ticketsense.config import APPROVED_CATEGORIES
from ticketsense.inference.engine import extract_ticket_summary
from ticketsense.data.validator import validate_batch_dataframe


@pytest.mark.parametrize(
    "text,expected_category",
    [
        ("Refund please", "Billing"),
        ("Login failed", "Account Access"),
        ("Package lost", "Delivery"),
        ("App crashed", "Technical Issue"),
    ],
)
def test_valid_short_tickets_not_broken(inference_engine, text, expected_category):
    """Verify legitimate short tickets classify cleanly without false out-of-scope rejection."""
    res = inference_engine.predict_ticket(text)
    assert res["success"] is True
    assert res["is_out_of_scope"] is False
    assert res["predicted_category"] == expected_category
    assert res["is_uncertain"] is False


@pytest.mark.parametrize(
    "text,expected_category",
    [
        ("cant log in to my accout bcuz password is incorect", "Account Access"),
        ("I was chargd twice on my credt card billng statment", "Billing"),
        ("my packge delivry trackng is stuck and late", "Delivery"),
    ],
)
def test_misspelled_tickets(inference_engine, text, expected_category):
    """Verify misspelled customer tickets remain predictable and do not crash."""
    res = inference_engine.predict_ticket(text)
    assert res["success"] is True
    assert res["is_out_of_scope"] is False
    assert res["predicted_category"] == expected_category


def test_ambiguous_multi_topic_ticket_flagged_for_review(inference_engine):
    """Verify multi-topic ambiguous tickets are flagged for human review."""
    text = "My account was billed twice but I also cannot log in to download my invoice."
    res = inference_engine.predict_ticket(text)
    assert res["success"] is True
    assert res["is_out_of_scope"] is False
    assert res["is_uncertain"] is True
    assert res["category_review_required"] is True
    assert res["overall_review_required"] is True


@pytest.mark.parametrize(
    "off_topic_text",
    [
        "What is the weather in Tokyo today?",
        "What is the weather like?",
        "Tell me a funny joke about penguins.",
        "What is the capital of France?",
        "Who won the FIFA World Cup in 2022?",
        "How tall is Mount Everest?",
        "Write a poem about the ocean.",
        "Bake a chocolate cake at 350 degrees.",
        "asdfghjkl qwertyuiop zxcvbnm",
        "1234567890 9876543210",
    ],
)
def test_out_of_category_messages_routed_to_human_review(inference_engine, off_topic_text):
    """Verify unrelated, trivia, and gibberish messages are flagged out-of-scope and routed to review."""
    res = inference_engine.predict_ticket(off_topic_text)
    assert res["success"] is True
    assert res["is_out_of_scope"] is True
    assert res["is_uncertain"] is True
    assert res["category_review_required"] is True
    assert res["overall_review_required"] is True
    assert res["category_status"] == "OUT_OF_SCOPE_REVIEW"
    assert "out-of-scope" in res["out_of_scope_reason"].lower()


@pytest.mark.parametrize("bad_input", ["", "   ", "hi", "ok", None, 12345])
def test_empty_too_short_and_non_string_inputs(inference_engine, bad_input):
    """Verify empty, <5-char, and non-string inputs are rejected gracefully."""
    res = inference_engine.predict_ticket(bad_input)
    assert res["success"] is False
    assert "error" in res


def test_invalid_csv_and_missing_columns(inference_engine):
    """Verify missing required columns, empty DataFrames, and non-DataFrame inputs fail cleanly."""
    # Missing required columns
    bad_cols_df = pd.DataFrame({"subject": ["Help"], "body": ["Need refund on order"]})
    success, msg, enriched_df, stats = inference_engine.predict_batch(bad_cols_df)
    assert success is False
    assert "ticket_text" in msg
    assert enriched_df.empty

    # Empty CSV
    empty_df = pd.DataFrame(columns=["ticket_text"])
    success_empty, msg_empty, _, _ = inference_engine.predict_batch(empty_df)
    assert success_empty is False
    assert "no rows" in msg_empty.lower()

    # Non-DataFrame input
    ok, err, _, _ = validate_batch_dataframe("not a dataframe")  # type: ignore[arg-type]
    assert ok is False
    assert "DataFrame" in err


def test_batch_out_of_scope_tracking(inference_engine):
    """Verify batch inference flags out-of-scope rows and tracks out_of_scope_count."""
    df = pd.DataFrame({
        "ticket_text": [
            "I was charged twice on my credit card statement.",
            "What is the capital of France?",
        ]
    })
    success, _, enriched_df, stats = inference_engine.predict_batch(df)
    assert success is True
    assert "is_out_of_scope" in enriched_df.columns
    assert bool(enriched_df.iloc[0]["is_out_of_scope"]) is False
    assert bool(enriched_df.iloc[1]["is_out_of_scope"]) is True
    assert bool(enriched_df.iloc[1]["category_review_required"]) is True
    assert stats["out_of_scope_count"] >= 1


def test_extract_ticket_summary_preserves_decimals():
    """Verify sentence splitting does not break on decimal currency or version numbers."""
    text = "I was charged $49.99 twice on my Visa card. Please refund the duplicate charge."
    excerpt = extract_ticket_summary(text)
    assert "$49.99" in excerpt
    assert excerpt == "I was charged $49.99 twice on my Visa card."
