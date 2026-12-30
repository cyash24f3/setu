// A sparse TF-IDF index over training messages only. Classify by weighted vote.
function terms(text) {
  const words =
    text
      .toLowerCase()
      .normalize("NFKC")
      .match(/[a-z]+/g) || [];
  const tokens = new Set(words.filter((w) => w.length >= 3));
  for (const w of words) {
    const marked = "^" + w + "$";
    for (let i = 0; i < marked.length - 2; i++)
      tokens.add("#" + marked.slice(i, i + 3));
  }
  return [...tokens];
}
export function buildIndex(examples) {
  const postings = new Map(),
    lengths = new Float64Array(examples.length);
  examples.forEach(([text], id) => {
    for (const t of terms(text)) {
      if (!postings.has(t)) postings.set(t, []);
      postings.get(t).push(id);
    }
  });
  const weights = new Map();
  for (const [t, ids] of postings) {
    const value = Math.log((examples.length + 1) / (1 + ids.length)) ** 2;
    weights.set(t, value);
    for (const id of ids) lengths[id] += value;
  }
  return (text) => {
    const scores = new Float64Array(examples.length);
    let total = 0,
      known = 0;
    for (const term of terms(text)) {
      const w = weights.get(term);
      if (w === undefined) {
        total += 16;
        continue;
      }
      if (!term.startsWith("#")) known++;
      total += w;
      for (const id of postings.get(term)) scores[id] += w;
    }
    if (!known || !total) return null;
    const ranked = Array.from(scores, (dot, id) => [
      id,
      dot / Math.sqrt(total * lengths[id]),
    ])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 9);
    if (ranked[0][1] < 0.13) return null;
    const votes = new Map();
    for (const [id, score] of ranked) {
      const key = JSON.stringify(examples[id].slice(1));
      votes.set(key, (votes.get(key) || 0) + score ** 2);
    }
    const [key] = [...votes].sort((a, b) => b[1] - a[1])[0];
    const [intent, category, issue_type] = JSON.parse(key);
    const [id, sim] = ranked.find(
      ([id]) => JSON.stringify(examples[id].slice(1)) === key,
    );
    return {
      intent,
      category,
      issue_type,
      similarity: Math.round(sim * 1000) / 1000,
      example: examples[id][0],
      ranked,
    };
  };
}

// Each secondary field gets its own vote. Never copy an ID or product from a neighbour.
export function buildExtractor(
  { examples, attributes, products, payments },
  linear,
) {
  const classify = buildIndex(examples);
  const svm = linear && linearClassifier(linear);
  const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const product = new RegExp(
    "\\b(?:" + products.map(escape).join("|") + ")\\b",
    "i",
  );
  const methods = Object.entries(payments).map(([key, aliases]) => [
    key,
    new RegExp("\\b(?:" + aliases.map(escape).join("|") + ")\\b", "i"),
  ]);
  const order =
    /(?:^|[^\w])((?:ORD\d{5,12}|IN-\d{5,6}|#\d{5,6}))\b|\b(?:order(?: ID)?|reference) (\d{6,12})\b/i;
  return (text) => {
    const result = classify(text);
    const trained = svm?.(text);
    if (svm ? !trained : !result) return null;
    const { intent, category, issue_type } = trained ?? result;
    const { ranked, similarity, example } = result ?? {};
    const vote = (i) => {
      const scores = new Map();
      for (const [id, score] of ranked) {
        const value = attributes[id][i];
        scores.set(value, (scores.get(value) || 0) + score ** 2);
      }
      return [...scores].sort((a, b) => b[1] - a[1])[0][0];
    };
    const source = ["spam", "out_of_domain"].includes(intent) ? "" : text;
    const match = source.match(order);
    const record = {
      intent,
      category,
      issue_type,
      urgency: trained?.urgency ?? vote(0),
      sentiment: trained?.sentiment ?? vote(1),
      language_mix: trained?.language_mix ?? vote(2),
      order_id: match?.[1] ?? match?.[2] ?? null,
      product_name: source.match(product)?.[0] ?? null,
      payment_method:
        methods.find(([, regex]) => regex.test(source))?.[0] ?? null,
      resolution_requested: trained?.resolution_requested ?? vote(3),
    };
    return { record, similarity, example };
  };
}

// Same sublinear TF-IDF and one-vs-rest decision functions as tools/classifiers.py.
function linearClassifier({ terms, idf, heads }) {
  const vocabulary = new Map(terms.map((t, i) => [t, i]));
  return (text) => {
    const words =
      text.toLowerCase().match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) || [];
    const counts = new Map();
    for (const term of [
      ...words,
      ...words.slice(1).map((w, i) => words[i] + " " + w),
    ]) {
      const i = vocabulary.get(term);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    if (!counts.size) return null;
    const vector = [...counts].map(([i, n]) => [i, (1 + Math.log(n)) * idf[i]]);
    const norm = Math.hypot(...vector.map(([, w]) => w));
    const result = {};
    for (const [key, { labels, weights, bias }] of Object.entries(heads)) {
      const scores = weights.map((row, k) =>
        vector.reduce((s, [i, w]) => s + (w * row[i]) / norm, bias[k]),
      );
      result[key] = labels[scores.indexOf(Math.max(...scores))];
    }
    const [intent, category, issue_type] = JSON.parse(result.route);
    delete result.route;
    return { intent, category, issue_type, ...result };
  };
}
