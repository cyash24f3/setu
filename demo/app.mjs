import { buildIndex } from "./model.mjs";
const $ = (id) => document.getElementById(id);
const human = (s) =>
  s == null
    ? "—"
    : s
        .replaceAll("_", " ")
        .replace(/\b(upi|otp|emi|cod|ood)\b/g, (m) => m.toUpperCase());
const el = (tag, text) => {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
};
const message = $("message");
function init({ examples, cases }) {
  const predict = buildIndex(examples);
  const count = () =>
    ($("counter").textContent = message.value.length + " / 600");
  function run() {
    count();
    const answer = $("prediction");
    answer.replaceChildren();
    const r = predict(message.value);
    if (!r) {
      answer.append(
        el(
          "p",
          "No close match. Try describing a payment, order or refund in a little more detail.",
        ),
      );
      return;
    }
    const dl = el("dl", "");
    for (const [key, v] of Object.entries({
      Intent: r.intent,
      Category: r.category,
      Issue: r.issue_type,
    })) {
      dl.append(el("dt", key), el("dd", human(v)));
    }
    answer.append(
      dl,
      el(
        "small",
        "Closest example for this route · " + r.similarity + " similarity",
      ),
      el("blockquote", r.example),
    );
  }
  message.oninput = () => {
    count();
    $("prediction").replaceChildren(
      el("p", "Analyze the edited message to refresh the suggestion."),
    );
  };
  $("form").onsubmit = (e) => {
    e.preventDefault();
    run();
  };
  $("form").onreset = (e) => {
    e.preventDefault();
    message.value = "";
    message.oninput();
    message.focus();
  };
  document.querySelectorAll(".chips button").forEach(
    (b, i) =>
      (b.onclick = () => {
        message.value = [
          "UPI keeps failing at checkout",
          "Delivery promised date se late ho gayi",
          "Mujhe help chahiye, refund ka current status kya hai?",
        ][i];
        run();
      }),
  );
  cases.sort((a, b) => a.topic.localeCompare(b.topic));
  cases.forEach((c, i) => $("case").add(new Option(human(c.topic), i)));
  function show(i) {
    const index = (i + cases.length) % cases.length;
    $("case").selectedIndex = index;
    const c = cases[index];
    $("quote").textContent = c.text;
    const tally = (k) =>
      c[k]
        ? Object.keys(c.gold).filter((f) => c[k][f] === c.gold[f]).length +
          "/10"
        : "rejected";
    $("delta").textContent =
      "Q4 " +
      tally("q4km") +
      "  ·  Q8 " +
      tally("q8") +
      "  ·  Case " +
      (index + 1) +
      " of 50";
    $("rows").replaceChildren();
    for (const [field, v] of Object.entries(c.gold)) {
      const row = el("tr", "");
      row.append(el("th", human(field)), el("td", human(v)));
      for (const k of ["q4km", "q8"]) {
        const val = c[k]?.[field],
          td = el("td", c[k] ? human(val) : "Rejected");
        if (val !== v) {
          td.className = "diff";
          td.textContent += " ≠";
        }
        row.append(td);
      }
      $("rows").append(row);
    }
    $("download").onclick = () => {
      const link = el("a", "");
      link.download = "bolidesk-" + c.topic + ".json";
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }),
      );
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    };
  }
  $("case").onchange = () => show($("case").selectedIndex);
  $("prev").onclick = () => show($("case").selectedIndex - 1);
  $("next").onclick = () => show($("case").selectedIndex + 1);
  for (const id of ["try", "compare"])
    $(id).onclick = () => {
      for (const k of ["try", "compare"])
        $(k).setAttribute("aria-pressed", String(k === id));
      $("live").hidden = id !== "try";
      $("records").hidden = id === "try";
    };
  show(cases.findIndex((c) => c.topic === "refund_status"));
  run();
  $("status").hidden = true;
  $("desk").hidden = false;
}
fetch("./data.json")
  .then((r) => r.json())
  .then(init)
  .catch(() => {
    $("status").textContent =
      "The example index failed to load. Refresh to retry.";
  });
