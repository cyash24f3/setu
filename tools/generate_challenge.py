"""Create a new synthetic challenge draft using only fictional briefs."""

import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from setu.schema import SetuOutput
from setu.taxonomy import SCENARIOS

MODEL = "gemini-3.1-flash-lite"
STYLES = {
    "mixed_script": "Mix Devanagari with English in Latin script.",
    "shorthand": "Roman Hinglish texting. Use dropped vowels, nonstandard spellings.",
    "indirect": "Imply the problem without the English issue keywords. Use colloquial Hinglish.",
    "correction": "Code-switch mid-sentence. Start with a false lead, then explicitly correct it.",
}


def generate():
    briefs = [
        dict(id=f"shift-{i:02}", topic=s.id, style=list(STYLES)[i % len(STYLES)])
        for i, s in enumerate(SCENARIOS)
    ]
    prompt = f"""As different Indian shoppers, write one fictional chat per brief.
    Output a JSON array of objects with id, text, urgency, sentiment, language_mix,
    order_id, product_name, payment_method, resolution_requested. Text length 12-150.
    Vary details, grammar and regions. No greeting templates. No personal data, real links
    or phone numbers. Sometimes include fictional order IDs (ORD or # plus 6 digits),
    different invented product names or payment methods. Use null for absent entities.
    Copy product and ID exactly as typed. Use only one resolved issue per text.
    Spam and unrelated requests must have null entities. Return only JSON.
    Styles: {json.dumps(STYLES)}
    Briefs: {json.dumps(briefs)}
    Allowed labels: {json.dumps(SetuOutput.model_json_schema()["$defs"])}
    Guide: {Path("configs/gemini_guide_v1.md").read_text().split("## Review queue")[0]}"""
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        headers={
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
            "Content-Type": "application/json",
        },
        data=json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
        ).encode(),
    )
    with urlopen(request, timeout=150) as response:
        items = json.loads(json.load(response)["candidates"][0]["content"]["parts"][0]["text"])
    if [item["id"] for item in items] != [b["id"] for b in briefs]:
        raise ValueError("Missing or reordered briefs")
    for brief, item, scenario in zip(briefs, items, SCENARIOS, strict=True):
        yield {
            **item,
            **brief,
            "intent": scenario.intent,
            "category": scenario.category,
            "issue_type": scenario.issue_type,
            "source": MODEL,
        }


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        for row in generate():
            print(json.dumps(row, ensure_ascii=False), file=out)
