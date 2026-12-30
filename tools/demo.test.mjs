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
test("All systems have the same denominators and valid scores across test, shift, and field", () => {
  const stats = JSON.parse(
    readFileSync(new URL("../demo/benchmark.json", import.meta.url)),
  );
  for (const [key, n] of [
    ["test", 600],
    ["shift", 50],
    ["field", 150],
  ]) {
    const r = stats[key];
    assert.equal(r.n, n);
    for (const name of [
      "knn",
      "svm",
      "minilm",
      "qwen",
      "qwen_constrained",
      "hybrid",
      "hybrid_constrained",
    ]) {
      const s = r.systems[name];
      assert.equal(Object.keys(s.correct).length, 10);
      assert.ok(s.exact <= s.valid && s.valid <= n);
      assert.ok(
        Object.values(s.correct).every((k) => s.exact <= k && k <= s.valid),
      );
    }
    assert.equal(r.systems.qwen_constrained.valid, n);
    assert.equal(r.systems.qwen_constrained.errors.rejected ?? 0, 0);
  }
});
import { buildRouter, decide } from "../demo/router.mjs";
const loadDeskFile = (name) =>
  JSON.parse(
    readFileSync(new URL("../demo/" + name + ".json", import.meta.url)),
  );
const route = buildRouter(data, linear, loadDeskFile("router"));
const gate = (t, m) => decide(route(t, m), loadDeskFile("policy").threshold);
test("UPI double debits with a cancellation veto are held for verification", () => {
  for (const text of [
    "Paise do baar kat gaye UPI se, please check karo. Order cancel mat karna.",
    "UPI se 2 br pse kt gye, ordr cncl mt krna",
    "Don't cancel my order. I was charged twice on UPI.",
    "UPI से दो बार पैसे कट गए, ऑर्डर रद्द मत करना।",
  ]) {
    for (const mode of ["svm", "knn"]) {
      const r = gate(text, mode);
      assert.equal(r.review, true, text);
      assert.equal(r.record?.issue_type, "duplicate_charge", text);
      assert.equal(r.record?.category, "payments");
      assert.equal(r.record?.payment_method, "upi");
      assert.equal(r.record?.resolution_requested, "none");
    }
  }
});
test("Negation, explicit events and independent issues", () => {
  for (const text of [
    "Order cancel mat karna",
    "Don't cancel my order",
    "Order cancel nahi hua",
    "I was not charged twice by UPI",
    "card se do baar paise nahi kate",
    "xyzzyz 98765",
  ]) {
    const r = gate(text);
    assert.equal(r.review, true, text);
    assert.equal(r.record, null, text);
  }
  assert.equal(
    gate("card se double paise kat gaye").record.issue_type,
    "card_charged_twice",
  );
  assert.equal(
    gate("Mera order apne aap cancel ho gaya").record.issue_type,
    "order_cancelled",
  );
  assert.equal(
    gate("UPI payment fail ho rahi hai, order cancel mat karna").record
      .issue_type,
    "upi_failed",
  );
  assert.equal(
    gate("Please don't cancel my order, when will it arrive?").record
      .issue_type,
    "expected_delivery",
  );
  assert.equal(
    gate("Refund mat karo sirf replacement chahiye").record
      .resolution_requested,
    "replacement",
  );
  assert.equal(
    gate("UPI payment fail hua aur product damaged hai").review,
    true,
  );
  assert.equal(
    gate("UPI payment fail hua aur product damaged hai").record,
    null,
  );
  const low = decide({ review: false, margin: 0.1 }, 0.2);
  assert.equal(low.review, true);
  assert.equal(decide({ review: true, margin: 3 }, 0.2).review, true);
});
test("A greeting or resolved debit should not create an actionable issue", () => {
  for (const t of [
    "hello support",
    "Hi team",
    "please help",
    "Gpay se double paise kate the, ab refund mil gaya",
  ]) {
    const decision = gate(t);
    assert.equal(decision.review, true, t);
    assert.equal(decision.record, null, t);
  }
  assert.equal(
    gate("Cancel mat karo, delivery kab hogi").record.issue_type,
    "expected_delivery",
  );
});
