"""Check every field of the deployed SVM against its sklearn source."""

import json
import subprocess
from pathlib import Path

from classifiers import fit

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split

if __name__ == "__main__":
    splits = group_aware_split(generate_dataset())
    rows = [dict(id=r.id, text=r.text) for r in splits["test"]]
    rows.extend(
        json.loads(line) for line in Path("data/challenge/shift.jsonl").read_text().splitlines()
    )
    payload = dict(warmup=[splits["valid"][0].text], rows=rows)
    linear = fit("svm", splits["train"])
    deployed = json.loads(
        subprocess.check_output(
            ["node", "tools/run_browser.mjs", "--linear"], input=json.dumps(payload).encode()
        )
    )
    for row, browser in zip(rows, deployed["rows"], strict=True):
        if linear(row["text"]) != browser["parsed"]:
            raise ValueError(f"Browser prediction differs for {row['id']}")
    print(f"{len(rows)} records match")
