"""Generate route-only training paraphrases from scenario names, never evaluation text."""

import argparse
import json
import os
import random
from pathlib import Path
from urllib.request import Request, urlopen

from setu.taxonomy import SCENARIOS

MODEL = "gemini-3.1-flash-lite"
STYLES = [
    "Colloquial Hindi sentence in Latin script with English keywords",
    "Messy abbreviated texting, dropped vowels and spelling mistakes",
    "Mostly English with mid-sentence switch to Hindi",
    "Devanagari mixed with English in Latin script",
    "Indirect wording without naming the issue. Include a useful clue",
    "Include an explicit negation of a different issue before or after the actual issue",
    "Short impatient mobile user in informal Roman Hindi, use colloquial regional phrasing",
    "Two clauses. First issue is already resolved, second is the current problem",
    "Unusual phrasing in Roman Hinglish, natural Indian marketplace language",
    "Short Hindi question in Latin script with slang and no punctuation",
]


def generate(batch):
    issues = [s.id for s in SCENARIOS] + ["duplicate_charge"]
    random.Random(407).shuffle(issues)
    topics = issues[batch * 6 : (batch + 1) * 6]
    prompt = f"""Write fictional Hinglish e-commerce support messages, varying tone and region.
Output a single JSON object with the exact topic names as keys.
For EACH topic write a JSON array of ten different short chats, in this style order:
{json.dumps(STYLES, ensure_ascii=False)}
Topics: {json.dumps(topics)}
Order_cancelled means already cancelled unexpectedly. Duplicate_charge means money
debited twice via a NON-card method. Card_charged_twice requires an explicit card.
Complaints must describe an actual problem in the specified topic. Praise must be
positive. Earn_money, click_link and call_now are unsolicited spam. Never include
real links, numbers, names or personal data. No explanations, formatting or greetings."""
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        headers={
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
            "Content-Type": "application/json",
        },
        data=json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": {
                        "type": "object",
                        "required": topics,
                        "properties": {
                            topic: {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 10,
                                "maxItems": 10,
                            }
                            for topic in topics
                        },
                    },
                    "thinkingConfig": {"thinkingLevel": "minimal"},
                },
            }
        ).encode(),
    )
    with urlopen(request, timeout=40) as response:
        parts = json.load(response)["candidates"][0]["content"]["parts"]
    entries = json.loads(parts[-1]["text"])
    if set(entries) != set(topics) or any(len(items) != 10 for items in entries.values()):
        raise ValueError("Incomplete training batch")
    return [dict(topic=key, text=t, style=i) for key in topics for i, t in enumerate(entries[key])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=int, choices=range(9))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = generate(args.batch)
    with args.output.open("x") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)
