import { readFileSync } from "node:fs";
import { buildExtractor } from "../demo/model.mjs";
const { warmup, rows } = JSON.parse(readFileSync(0, "utf8"));
const predict = buildExtractor(
  JSON.parse(readFileSync(new URL("../demo/data.json", import.meta.url))),
  process.argv.includes("--linear")
    ? JSON.parse(readFileSync(new URL("../demo/linear.json", import.meta.url)))
    : undefined,
);
predict(warmup.shift());
const latency_ms = warmup.map((text) => {
  const start = performance.now();
  predict(text);
  return performance.now() - start;
});
const output = rows.map(({ id, text }) => ({
  id,
  text,
  parsed: predict(text)?.record ?? null,
}));
console.log(
  JSON.stringify({
    rows: output,
    latency_ms,
    peak_mib: process.resourceUsage().maxRSS / 1024,
  }),
);
