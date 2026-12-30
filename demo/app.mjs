import { buildRouter, decide } from "./router.mjs";
const $ = (id) => document.getElementById(id);
const human = (s) =>
  s == null
    ? "—"
    : s
        .replaceAll("_", " ")
        .replace(/^./, (c) => c.toUpperCase())
        .replace(/\b(upi|cod|otp|emi|ood)\b/gi, (w) => w.toUpperCase());
const labels = {
  order_id: "Order ID",
  language_mix: "Language mix",
  resolution_requested: "Requested action",
};
const label = (k) => labels[k] ?? human(k);
const names = {
  knn: "TF-IDF · 9 neighbors",
  svm: "Linear SVM",
  minilm: "MiniLM + SVM",
  qwen: "Qwen 2B · MLX",
  qwen_constrained: "Qwen 2B · GBNF",
  hybrid: "Qwen + SVM context",
  hybrid_constrained: "Qwen GBNF + SVM",
  gemini: "Gemini 3.5 Flash Lite",
};
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function show() {
  const links = [...document.querySelectorAll("nav a")];
  const hash = links.some((a) => a.hash === location.hash)
    ? location.hash
    : "#desk";
  for (const a of links) {
    const active = a.hash === hash;
    if (active) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
    $(a.hash.slice(1)).hidden = !active;
  }
  window.scrollTo(0, 0);
}
function desk(data, linear, modelData, policy, startBatch) {
  const predict = buildRouter(data, linear, modelData);
  const pending = new Map();
  function renderQueue() {
    $("queue").hidden = !pending.size;
    $("queued").textContent = pending.size;
    $("pending").replaceChildren();
    for (const item of pending.values()) {
      const li = el("li", item.text);
      const discard = el("button", "Remove", "quiet");
      discard.onclick = () => {
        pending.delete(item.text);
        if (message.value.trim() === item.text) reset();
        renderQueue();
      };
      li.append(discard);
      $("pending").append(li);
    }
  }
  const packet = () => ({ kind: "queue", messages: [...pending.values()] });
  $("exportQueue").onclick = () => download("review-queue.json", packet());
  $("openQueue").onclick = () => {
    const started = startBatch(packet(), (text) => {
      pending.delete(text);
      if (message.value.trim() === text) reset();
      renderQueue();
    });
    if (started === false) return;
    location.hash = "collect";
    setTimeout(() => $("review").scrollIntoView(), 100);
  };
  const message = $("message"),
    first = message.defaultValue;
  let record,
    timeout,
    version = 0;
  const onDevice = document.querySelector(".privacy").lastChild;
  const localNotice = onDevice.textContent;
  if (location.host === "127.0.0.1:8766") {
    load("/models")
      .then((models) => {
        for (const k of models)
          if (["qwen", "gemini"].includes(k))
            $("model").add(
              new Option(k === "gemini" ? "Gemini · cloud" : "Qwen · local", k),
            );
      })
      .catch(() => {});
  }
  function reset() {
    $("count").textContent = message.value.length + " / 600";
    version++;
    clearTimeout(timeout);
    $("copy").textContent = "⧉ Copy JSON";
    record = null;
    $("copy").disabled = true;
    $("neighbor").replaceChildren();
    $("prediction").replaceChildren(
      el("p", "Analyze the message to refresh this record."),
    );
  }
  async function run() {
    reset();
    const model = $("model").value,
      text = message.value.trim(),
      output = $("prediction");
    const current = version,
      t = performance.now();
    let result;
    const local = ["svm", "knn"].includes(model);
    const gate = decide(predict(text, local ? model : "svm"), policy.threshold);
    if (local || gate.review) result = gate;
    else if (text.length >= 3) {
      output.textContent = "Reading the message…";
      try {
        const r = await fetch("/extract", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model, text }),
        });
        if (current !== version) return;
        if (!r.ok) {
          output.textContent =
            r.status === 422
              ? "The model returned an invalid record. No fields were filled."
              : r.status === 429
                ? "The model is busy. Try again in a moment."
                : "The model is unavailable. Check the local service or choose a browser classifier.";
          return;
        }
        const generated = await r.json();
        result = { record: generated };
        if (
          ["intent", "category", "issue_type", "resolution_requested"].some(
            (k) => generated[k] !== gate.record[k],
          )
        )
          result = {
            record: null,
            review: true,
            reason: "The proposed routes disagree.",
          };
        if (current !== version) return;
      } catch {
        if (current === version)
          output.textContent = "Could not reach the local service.";
        return;
      }
    }
    const ms = performance.now() - t;
    const provider =
      !local && gate.review ? "Local review check" : names[model];
    if (!result || message.value.trim().length < 3) {
      output.replaceChildren(
        el(
          "p",
          "No usable match. Add a few words about the issue, then try again.",
        ),
      );
      return;
    }
    const warning = el(
      "p",
      result.review ? "Queued for review. " + result.reason : "",
      "warn",
    );
    if (result.review) {
      if (!pending.has(text))
        pending.set(text, { id: crypto.randomUUID(), text });
      renderQueue();
      const link = el("button", "View queue →", "quiet");
      link.onclick = () => {
        $("queue").open = true;
        $("queue").scrollIntoView({ block: "center" });
      };
      warning.append(" ", link);
      if (!result.record) {
        output.replaceChildren(warning);
        return;
      }
    }
    record = result.record;
    $("copy").disabled = !!result.review;
    const route = el("div", undefined, "route");
    route.append(
      el(
        "span",
        human(record.category) !== "—" ? human(record.category) : "Unassigned",
        "tag",
      ),
      el("strong", human(record.issue_type ?? record.intent)),
    );
    const list = el("dl");
    for (const [key, value] of Object.entries(record)) {
      if (["category", "issue_type"].includes(key)) continue;
      const pair = el("div", undefined, "pair");
      const v = ["order_id", "product_name"].includes(key)
        ? value
        : human(value);
      pair.append(
        el("dt", label(key)),
        el("dd", value == null ? "Not found" : v, value == null ? "empty" : ""),
      );
      list.append(pair);
    }
    output.replaceChildren(
      route,
      list,
      el("p", provider + " · " + ms.toFixed(1) + " ms · 10 fields", "credit"),
    );
    if (result.review) output.prepend(warning);
    if (result.example)
      $("neighbor").append(
        el(
          "div",
          "Related training example · " +
            result.similarity.toFixed(2) +
            " similarity",
          "mono",
        ),
        el("p", result.example),
      );
  }
  message.oninput = reset;
  $("form").onsubmit = (e) => {
    e.preventDefault();
    run();
  };
  function refresh() {
    const model = $("model").value;
    onDevice.textContent =
      model === "gemini"
        ? "Analyze sends this fictional message to Google AI Studio."
        : model === "qwen"
          ? "Runs on this Mac. Use fictional details only."
          : localNotice;
    if (model === "gemini") reset();
    else run();
  }
  $("model").onchange = refresh;
  document.querySelectorAll(".examples button").forEach(
    (b, i) =>
      (b.onclick = () => {
        message.value = [
          first,
          "UPI se payment fail ho rahi hai, please check karke batao.",
          "Refund ka current status kya hai? Mera order ORD728194, payment credit card se ki thi.",
          "Paise do baar kat gaye UPI se, please check karo. Order cancel mat karna.",
        ][i];
        refresh();
      }),
  );
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(record, null, 2));
      $("copy").textContent = "Copied ✓";
    } catch {
      download("support-record.json", record);
      $("copy").textContent = "Downloaded";
    }
    clearTimeout(timeout);
    timeout = setTimeout(() => ($("copy").textContent = "⧉ Copy JSON"), 1700);
  };
  run();
}
function table(root, headers, rows) {
  const head = el("tr");
  for (const h of headers) head.append(el("th", h));
  const body = el("tbody");
  for (const values of rows) {
    const row = el("tr");
    for (const v of values)
      row.append(v instanceof HTMLElement ? v : el("td", v));
    body.append(row);
  }
  const thead = el("thead");
  thead.append(head);
  root.replaceChildren(thead, body);
}
function runs(cases) {
  cases.sort((a, b) => a.topic.localeCompare(b.topic));
  const select = $("case");
  cases.forEach((c, i) => select.add(new Option(human(c.topic), i)));
  function render(i) {
    const n = (i + cases.length) % cases.length,
      c = cases[n];
    select.value = n;
    $("position").textContent = n + 1 + " / " + cases.length;
    $("quote").textContent = c.text;
    const fields = Object.keys(c.gold);
    const score = (k) =>
      c[k]
        ? fields.filter((f) => c[k][f] === c.gold[f]).length + "/10"
        : "Rejected";
    table(
      $("cases"),
      ["Field", "Reference", "Q4 · " + score("q4km"), "Q8 · " + score("q8")],
      fields.map((f) => [
        label(f),
        ...["gold", "q4km", "q8"].map((key) => {
          const value = c[key]?.[f];
          return el(
            "td",
            !c[key]
              ? "Rejected"
              : f === "product_name"
                ? (value ?? "—")
                : human(value),
            value === c.gold[f] ? "" : "miss",
          );
        }),
      ]),
    );
  }
  select.onchange = () => render(+select.value);
  $("next").onclick = () => render(+select.value + 1);
  $("prev").onclick = () => render(+select.value - 1);
  render(0);
}
function benchmark(data, routing) {
  const buttons = document.querySelectorAll("[data-set]");
  function render(key) {
    buttons.forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.set === key),
    );
    const {
      total: n,
      review,
      accepted,
      original,
      proposed,
      automatic,
      ms,
      oldMs,
    } = routing[key];
    const pct = (x) => ((100 * x) / n).toFixed(1) + "%";
    const container = $("metrics");
    container.replaceChildren();
    function panel(title, headers, rows, note) {
      const box = el("article", undefined, "paper pad"),
        scroll = el("div", undefined, "scroll"),
        t = el("table");
      table(t, headers, rows);
      scroll.append(t);
      box.append(el("h2", title), scroll, el("p", note, "note"));
      container.append(box);
    }
    const ratio = (count, base) =>
      count + " / " + base + " · " + ((100 * count) / base).toFixed(1) + "%";
    panel(
      "Routing decisions",
      ["Step", "Correct route", "All ten fields", "Held for review"],
      [
        [
          "Previous desk",
          ratio(original.route, n),
          ratio(original.exact, n),
          "—",
        ],
        [
          "New drafts · all messages",
          ratio(proposed.route, n),
          ratio(proposed.exact, n),
          "—",
        ],
        [
          "Accepted automatically",
          ratio(automatic.route, accepted),
          ratio(automatic.exact, accepted),
          review + " / " + n,
        ],
      ],
      "The route requires the correct intent, category and issue. Automatic accuracy uses only accepted messages. A held draft still needs a person to check it.",
    );
    panel(
      "Workload and latency",
      ["Policy", "Median", "95th percentile", "API calls", "Review workload"],
      [
        ["Previous desk", oldMs[0] + " ms", oldMs[1] + " ms", 0, "No queue"],
        [
          "Confidence routing",
          ms[0] + " ms",
          ms[1] + " ms",
          0,
          review + " cases · " + review / 2 + " min at 30 s each",
        ],
      ],
      "Local Node timing on an M5 Air. Human time is a planning estimate and is excluded from inference latency. Neither policy sends data to a paid API.",
    );
    if (key === "field") {
      container.prepend(
        el(
          "p",
          "150 messy Hinglish messages with provisional labels across 30 issues (shorthand, mixed script, contrast, conversation, multi-clause). " +
            pct(accepted) +
            " handled automatically by the browser router. Independent review is pending.",
        ),
      );
      const reasons = routing[key].reasons;
      panel(
        "Why messages were held",
        ["Reason", "Cases"],
        Object.entries(reasons),
        "Uncertain cases stay in the current tab for review or export.",
      );
      if (!data[key]) return;
    }
    const { systems, products } = data[key],
      entries = Object.entries(systems);
    const heads = ["Field", ...entries.map(([id]) => names[id] ?? id)];
    panel(
      "Complete records (all systems)",
      ["System", "Exact match", "Intent", "Schema valid", "Products found"],
      entries.map(([id, r]) => {
        const td = el("td", r.exact + " / " + n + " · " + pct(r.exact)),
          bar = el("span", undefined, "bar"),
          fill = el("b");
        fill.style.width = pct(r.exact);
        bar.append(fill);
        td.append(bar);
        return [
          names[id] ?? id,
          td,
          pct(r.correct.intent),
          pct(r.valid),
          r.product_hits + " / " + products,
        ];
      }),
      key === "test"
        ? "Held-out template families from the original generator. GBNF constrained decoding in llama.cpp eliminates schema rejections (100% valid) without retraining."
        : key === "field"
          ? "150 messy Hinglish tickets (typos, shorthand, Devanagari/Latin mix, negation, multi-clause). GBNF constrained decoding raises Qwen schema validity from 57.3% to 100.0% and intent accuracy from 47.3% to 82.0%."
          : "Unfamiliar phrasing challenge with provisional labels. Products are outside the training catalog. GBNF constrained decoding eliminates all 20/50 schema rejections and recovers 11/12 unseen products locally.",
    );
    panel(
      "Accuracy by field",
      heads,
      Object.keys(systems.svm.correct).map((k) => [
        label(k),
        ...entries.map(([, r]) => pct(r.correct[k])),
      ]),
      "The hybrid keeps valid Qwen outputs and uses the SVM for urgency, sentiment and language mix. Rejected outputs stay rejected.",
    );
    panel(
      key === "test"
        ? "Complete records by language"
        : "Complete records by writing style",
      ["Group", ...heads.slice(1)],
      Object.keys(systems.svm.slices).map((k) => [
        human(k),
        ...entries.map(([, r]) => r.slices[k].exact + " / " + r.slices[k].n),
      ]),
      key === "test"
        ? "Language labels come from the dataset generator."
        : "Style groups contain different scenarios. These small samples cannot isolate a style effect.",
    );
    panel(
      "Error counts",
      ["Type", ...heads.slice(1)],
      ["route", "context", "entities", "resolution", "rejected"].map((k) => [
        human(k),
        ...entries.map(([, r]) => r.errors[k] ?? 0),
      ]),
      "One valid record can have errors in several groups. Context covers urgency, sentiment and language mix.",
    );
    panel(
      "Local performance",
      ["System", "Median", "95th percentile", "Peak process RSS"],
      entries
        .filter(([, r]) => r.peak_mib)
        .map(([id, r]) => [
          names[id],
          r.p50_ms + " ms",
          r.p95_ms + " ms",
          r.peak_mib + " MiB",
        ]),
      "Apple M5 Air · 24 GB. Thirty warm single-message validation calls. Peak memory includes loading, any fitting and evaluation. Qwen uses batched evaluation. Hybrid uses recorded outputs and has no independent timing.",
    );
  }
  buttons.forEach((b) => (b.onclick = () => render(b.dataset.set)));
  render("field");
}
function download(name, data) {
  const a = el("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
function collect(schema, routes, payments) {
  const author = $("author"),
    form = $("review");
  let item;
  author.onsubmit = (e) => {
    e.preventDefault();
    const { author: alias, text } = Object.fromEntries(new FormData(author));
    if (text.trim().length < 12) return alert("Please add more detail.");
    const id = crypto.randomUUID();
    download("message-" + id + ".json", {
      author: alias,
      id,
      text: text.trim(),
      consent: true,
    });
  };
  for (const [key, spec] of Object.entries(schema.properties)) {
    const nullable = !!spec.anyOf,
      ref = (spec.anyOf?.[0] ?? spec).$ref;
    const wrap = el("label", label(key)),
      input = el(ref ? "select" : "input");
    if (ref) {
      input.add(new Option("Choose…", ""));
      input.required = true;
      if (nullable) input.add(new Option("None", "null"));
      for (const value of schema.$defs[ref.split("/").pop()].enum)
        input.add(new Option(human(value), value));
    } else input.placeholder = "Exact phrase or blank";
    input.name = key;
    wrap.append(input);
    $("fields").append(wrap);
  }
  const { intent, category, issue_type } = form.elements;
  function narrow(select, values) {
    for (const opt of select.options)
      opt.disabled = !!opt.value && !values.has(opt.value);
    if (select.selectedOptions[0]?.disabled) select.value = "";
  }
  function filterFields() {
    const matches = routes.filter(([i]) => !intent.value || intent.value === i);
    narrow(category, new Set(matches.map(([, c]) => String(c))));
    narrow(
      issue_type,
      new Set(
        matches
          .filter(([, c]) => !category.value || category.value === String(c))
          .map(([, , t]) => String(t)),
      ),
    );
  }
  intent.onchange = category.onchange = filterFields;
  let batch, done, onDone;
  const reviewer = form.elements.reviewer;
  function display() {
    const count = done.length;
    item = batch.messages[count];
    $("progress").textContent =
      batch.kind === "writer"
        ? ""
        : count + " / " + batch.messages.length + " reviewed";
    $("source").textContent =
      item?.text ?? "Review complete. Your labels have been downloaded.";
    $("labels").hidden = !item;
    $("again").hidden = !!item;
    $("saveLabel").textContent =
      batch.kind === "writer"
        ? "Download labels ↓"
        : count + 1 === batch.messages.length
          ? "Finish and download ↓"
          : "Save and continue →";
    $("saveProgress").hidden = batch.kind === "writer";
    for (const i of $("fields").querySelectorAll("input,select")) i.value = "";
    filterFields();
    reviewer.readOnly = count > 0;
  }
  function startBatch(d, callback) {
    if (
      !["queue", "field", "writer"].includes(d.kind) ||
      !Array.isArray(d.messages) ||
      !d.messages.length ||
      d.messages.some(
        (m) =>
          typeof m.text !== "string" ||
          m.text.length < 3 ||
          m.text.length > 600 ||
          typeof m.id !== "string",
      )
    )
      throw Error();
    if (
      batch &&
      done.length &&
      item &&
      !confirm("Replace this review? Download your progress first to keep it.")
    )
      return false;
    if (
      d.completed !== undefined &&
      (!Array.isArray(d.completed) ||
        d.completed.length > d.messages.length ||
        d.completed.some(
          (entry, i) => entry.id !== d.messages[i].id || !entry.labels,
        ) ||
        (d.completed.length && !/^[a-zA-Z0-9_-]{2,32}$/.test(d.reviewer ?? "")))
    )
      throw Error();
    batch = d;
    done = d.completed ?? [];
    onDone = callback;
    reviewer.value = d.reviewer ?? "";
    display();
    return true;
  }
  $("startBlind").onclick = async () => {
    try {
      startBatch({ kind: "field", messages: await load("review.json") });
    } catch {
      $("source").textContent = "Could not load the review cases.";
    }
  };
  $("upload").onchange = async (e) => {
    try {
      const file = e.target.files[0];
      if (!file || file.size > 2000000) throw Error();
      const d = JSON.parse(await file.text());
      if (d.kind === "field" || d.kind === "queue") startBatch(d);
      else if (
        d.consent === true &&
        typeof d.author === "string" &&
        d.author &&
        d.text.length >= 12
      )
        startBatch({ kind: "writer", messages: [d] });
      else throw Error();
    } catch {
      alert("Choose a valid BoliDesk review or message file.");
    }
    e.target.value = "";
  };
  function save() {
    download(batch.kind + "-" + reviewer.value + ".json", {
      kind: batch.kind,
      reviewer: reviewer.value,
      messages: batch.messages,
      completed: done,
    });
  }
  $("saveProgress").onclick = $("again").onclick = save;
  form.onsubmit = (e) => {
    e.preventDefault();
    if (!item) return;
    const { reviewer: alias, ...fields } = Object.fromEntries(
      new FormData(form),
    );
    if (alias.toLowerCase() === item.author?.toLowerCase())
      return alert("Please use a separate reviewer.");
    for (const key of Object.keys(fields))
      if (!fields[key].trim() || fields[key] === "null") fields[key] = null;
    for (const k of ["order_id", "product_name"])
      if (fields[k] && !item.text.includes(fields[k]))
        return alert("Copy " + label(k) + " exactly from the message.");
    if (
      !routes.some(
        ([i, c, t]) =>
          fields.intent === i &&
          fields.category === c &&
          fields.issue_type === t,
      )
    )
      return alert(
        "Check the combination of intent, category and issue against the annotation guide.",
      );
    if (
      ["spam", "out_of_domain"].includes(fields.intent) &&
      (fields.payment_method || fields.order_id || fields.product_name)
    )
      return alert("Spam and unrelated messages require empty entities.");
    if (
      fields.payment_method &&
      !payments[fields.payment_method].some((k) =>
        item.text.toLowerCase().includes(k),
      )
    )
      return alert("Only label a payment method present in the message.");
    if (batch.kind === "writer") {
      download("labels-" + item.id + "-" + alias + ".json", {
        ...item,
        reviewer: alias,
        labels: fields,
      });
      return;
    }
    done.push({ id: item.id, labels: fields });
    onDone?.(item.text);
    if (done.length === batch.messages.length) save();
    display();
    $("source").scrollIntoView({ block: "center" });
  };
  return startBatch;
}
async function load(file) {
  const r = await fetch(file);
  if (!r.ok) throw Error(file);
  return r.json();
}
try {
  const [data, linear, stats, model, policy, routing] = await Promise.all(
    [
      "data.json",
      "linear.json",
      "benchmark.json",
      "router.json",
      "policy.json",
      "routing.json",
    ].map(load),
  );
  const startBatch = collect(data.schema, model.routes, data.payments);
  desk(data, linear, model, policy, startBatch);
  runs(data.cases);
  benchmark(stats, routing);
  $("load").hidden = true;
  window.onhashchange = show;
  show();
} catch (err) {
  console.error(err);
  $("load").textContent =
    "Could not open the model files. Refresh the page to retry.";
}
