import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildIndex } from "../demo/model.mjs";
const data = JSON.parse(
  readFileSync(new URL("../demo/data.json", import.meta.url)),
);
test("Train only, no overlapping held-out cases", () => {
  const train = new Set(data.examples.map((row) => row[0]));
  assert.equal(train.size, 4800);
  assert.equal(data.cases.length, 50);
  for (const row of data.cases) {
    assert(!train.has(row.text));
    assert.equal(Object.keys(row.gold).length, 10);
  }
  assert.equal(data.cases.filter((row) => row.q8).length, 46);
  assert.equal(data.cases.filter((row) => row.q4km).length, 45);
});
test("Sparse classifier returns a grounded neighbour or abstains", () => {
  const predict = buildIndex(data.examples);
  for (const message of [
    "UPI keeps failing at checkout",
    "refund ka current status kya hai",
    "delivery promised date se late ho gayi",
  ]) {
    const r = predict(message);
    console.log(message, r?.issue_type);
    assert.ok(r);
    assert.ok(data.examples.some(([text]) => text === r.example));
  }
  assert.equal(
    predict("UPI keeps failing at checkout").issue_type,
    "upi_failed",
  );
  assert.equal(predict("xyzzyz 123"), null);
});
