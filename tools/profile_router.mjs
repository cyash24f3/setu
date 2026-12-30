import { readFileSync } from "node:fs";
import { buildRouter, decide } from "../demo/router.mjs";
import { buildExtractor } from "../demo/model.mjs";
const load = (name) =>
  JSON.parse(
    readFileSync(new URL("../demo/" + name + ".json", import.meta.url)),
  );
const data = load("data"),
  linear = load("linear");
const router = buildRouter(data, linear, load("router")),
  old = buildExtractor(data, linear);
const { warmup, texts, threshold } = JSON.parse(readFileSync(0, "utf8"));
const route = (text) => decide(router(text), threshold);
for (const t of warmup) {
  old(t);
  route(t);
}
const output = texts.map((text, i) => {
  const times = [],
    raw = [];
  let r;
  for (let j = 0; j < 3; j++) {
    for (const f of (i + j) % 2 ? [old, route] : [route, old]) {
      const start = performance.now(),
        y = f(text),
        elapsed = performance.now() - start;
      if (f === old) raw.push(elapsed);
      else {
        times.push(elapsed);
        r = y;
      }
    }
  }
  const median = (a) => a.sort((a, b) => a - b)[1];
  return { ...r, example: undefined, ms: median(times), oldMs: median(raw) };
});
console.log(JSON.stringify(output));
