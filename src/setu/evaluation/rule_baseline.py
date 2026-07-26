from __future__ import annotations

import re
import time
from pathlib import Path

from setu.data.io import read_jsonl, write_jsonl
from setu.evaluation.predictions import PredictionRecord
from setu.prompting import PROMPT_VERSION
from setu.schema import (
    Category,
    DatasetRecord,
    Intent,
    IssueType,
    LanguageMix,
    PaymentMethod,
    Resolution,
    Sentiment,
    SetuOutput,
    Urgency,
)

ISSUE_RULES = (
    ("card_charged_twice", ("charged twice", "do baar deduct", "twice charge")),
    ("upi_failed", ("upi", "gpay", "phonepe")),
    ("cod_issue", ("cod", "cash on delivery")),
    ("emi_issue", ("emi",)),
    ("wallet_issue", ("wallet", "paytm")),
    ("refund_pending", ("refund", "pending")),
    ("refund_failed", ("refund failed", "refund fail")),
    ("delivery_delayed", ("delivery", "late", "delay", "abhi tak nahi aaya")),
    ("track_package", ("track", "tracking")),
    ("login_issue", ("login", "sign in")),
    ("otp_issue", ("otp",)),
    ("damaged_product", ("damaged", "toot")),
    ("wrong_size", ("wrong size", "size fit")),
    ("product_defective", ("defective", "kaam nahi kar")),
)

CATEGORY_BY_ISSUE = {
    "card_charged_twice": Category.PAYMENTS,
    "upi_failed": Category.PAYMENTS,
    "cod_issue": Category.PAYMENTS,
    "emi_issue": Category.PAYMENTS,
    "wallet_issue": Category.PAYMENTS,
    "refund_pending": Category.REFUNDS,
    "refund_failed": Category.REFUNDS,
    "delivery_delayed": Category.ORDERS,
    "track_package": Category.ORDERS,
    "login_issue": Category.ACCOUNT,
    "otp_issue": Category.ACCOUNT,
    "damaged_product": Category.RETURNS,
    "wrong_size": Category.RETURNS,
    "product_defective": Category.PRODUCTS,
}


def predict_rule(text: str) -> SetuOutput:
    lower = text.casefold()
    issue_type: IssueType | None = None
    for candidate, keywords in ISSUE_RULES:
        if candidate == "refund_pending":
            if all(keyword in lower for keyword in keywords):
                issue_type = IssueType(candidate)
                break
        elif any(keyword in lower for keyword in keywords):
            issue_type = IssueType(candidate)
            break

    if any(term in lower for term in ("recipe", "weather", "joke", "cricket", "football")):
        intent, category, issue_type = (
            Intent.OUT_OF_DOMAIN,
            Category.OOD,
            IssueType.WEATHER_QUERY,
        )
    elif "http" in lower or "guaranteed reward" in lower or "paise kamao" in lower:
        intent, category, issue_type = Intent.SPAM, Category.SPAM, IssueType.CLICK_LINK
    elif "discount" in lower or "coupon" in lower or "better price" in lower:
        intent, category = Intent.NEGOTIATING, Category.OFFERS
    elif "refund" in lower:
        intent, category = Intent.REFUND_REQUEST, Category.REFUNDS
    elif issue_type in {"track_package"} or "status" in lower or "expected delivery" in lower:
        intent, category = Intent.ORDER_INQUIRY, Category.ORDERS
    else:
        intent = Intent.COMPLAINT
        category = CATEGORY_BY_ISSUE.get(issue_type or "", Category.ORDERS)

    payment = None
    for method, terms in (
        (PaymentMethod.UPI, ("upi", "gpay", "phonepe")),
        (PaymentMethod.WALLET, ("wallet", "paytm")),
        (PaymentMethod.CARD, ("card",)),
        (PaymentMethod.EMI, ("emi",)),
        (PaymentMethod.COD, ("cod", "cash on delivery")),
        (PaymentMethod.NETBANKING, ("netbanking", "net banking")),
    ):
        if any(term in lower for term in terms):
            payment = method
            break

    order_match = re.search(r"(?:ORD\d+|IN-\d+|#\d+|\b\d{6,12}\b)", text, re.I)
    urgency = Urgency.HIGH if "urgent" in lower or "immediate" in lower else Urgency.LOW
    sentiment = (
        Sentiment.NEGATIVE
        if intent in {Intent.COMPLAINT, Intent.REFUND_REQUEST}
        else Sentiment.NEUTRAL
    )
    resolution = Resolution.REFUND if "refund" in lower else Resolution.INFORMATION
    if intent in {Intent.SPAM, Intent.OUT_OF_DOMAIN}:
        resolution = Resolution.NONE
        order_match = None
        payment = None

    return SetuOutput(
        intent=intent,
        category=category,
        issue_type=issue_type,
        urgency=urgency,
        sentiment=sentiment,
        language_mix=LanguageMix.BALANCED,
        order_id=order_match.group(0) if order_match else None,
        product_name=None,
        payment_method=payment,
        resolution_requested=resolution,
    )


def run_rule_baseline(dataset_path: Path, output_path: Path) -> int:
    records = read_jsonl(dataset_path, DatasetRecord)
    predictions: list[PredictionRecord] = []
    for record in records:
        started = time.perf_counter()
        parsed = predict_rule(record.text)
        predictions.append(
            PredictionRecord(
                id=record.id,
                model_id="setu-rule-baseline",
                prompt_version=PROMPT_VERSION,
                raw_output=parsed.canonical_json(),
                parsed=parsed,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )
    return write_jsonl(output_path, predictions)
