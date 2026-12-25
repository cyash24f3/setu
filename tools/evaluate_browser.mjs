// Pipe held-out model evaluation rows into the exact browser predictor.
import { readFileSync } from "node:fs";
import { buildIndex } from "../demo/model.mjs";
const { examples } = JSON.parse(
  readFileSync(new URL("../demo/data.json", import.meta.url)),
);
const predict = buildIndex(examples);
const test = JSON.parse(readFileSync(0, "utf8"));
const seen = new Set(examples.map((row) => row[0]));
if (test.length !== 600 || test.some(([t]) => seen.has(t)))
  throw Error("Unexpected test split");
const scores = {
  test_rows: test.length,
  abstentions: 0,
  intent_correct: 0,
  category_correct: 0,
  issue_correct: 0,
  all_three_correct: 0,
};
for (const [text, intent, category, issue] of test) {
  const r = predict(text);
  if (!r) {
    scores.abstentions++;
    continue;
  }
  const a = r.intent === intent,
    b = r.category === category,
    c = r.issue_type === issue;
  scores.intent_correct += Number(a);
  scores.category_correct += Number(b);
  scores.issue_correct += Number(c);
  scores.all_three_correct += Number(a && b && c);
}
console.log(JSON.stringify(scores, null, 2));
