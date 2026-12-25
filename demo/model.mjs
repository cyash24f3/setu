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
    };
  };
}
