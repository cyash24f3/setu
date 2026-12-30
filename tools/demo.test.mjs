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

import { buildExtractor } from "../demo/model.mjs";
const linear = JSON.parse(
  readFileSync(new URL("../demo/linear.json", import.meta.url)),
);
test("Both ten-field classifiers extract from the current message only", () => {
  for (const weights of [undefined, linear]) {
    const extract = buildExtractor(data, weights);
    const r = extract(
      "order ID #628117, delivery promised date se late ho gayi, GPay payment use kiya tha",
    ).record;
    assert.deepEqual(Object.keys(r), Object.keys(data.schema.properties));
    assert.equal(r.order_id, "#628117");
    assert.equal(r.payment_method, "upi");
    assert.equal(r.product_name, null);
    assert.equal(extract("xyzzyz 123"), null);
    assert.equal(
      extract("mera order abhi kis stage pe hai").record.order_id,
      null,
    );
  }
});
test("All five systems have the same denominators and valid scores", () => {
  const stats = JSON.parse(
    readFileSync(new URL("../demo/benchmark.json", import.meta.url)),
  );
  for (const [key, n] of [
    ["test", 600],
    ["shift", 50],
  ]) {
    const r = stats[key];
    assert.equal(r.n, n);
    for (const name of ["knn", "svm", "minilm", "qwen", "hybrid"]) {
      const s = r.systems[name];
      assert.equal(Object.keys(s.correct).length, 10);
      assert.ok(s.exact <= s.valid && s.valid <= n);
      assert.ok(
        Object.values(s.correct).every((k) => s.exact <= k && k <= s.valid),
      );
    }
  }
});
