import { features, normalize } from "./normalize.mjs";
import { buildExtractor } from "./model.mjs";

const noCancel =
  /\b(?:cancel(?:lation|led)?(?: (?:karna|karo|kar|hona|order|please|bilkul|toh|to|ko|hi|bhi)){0,3} (?:mat|nahi|na kar)|(?:mat|dont|never|not|no|avoid|without|nahi)(?: (?:my|the|order|is|mera|please|a|an|it|ko|any|this|to|ever|want)){0,4} cancel(?:lation|led|ling)?|keep (?:my |the )?order (?:active|open))\b/;
const refundVeto =
  /\b(?:(?:dont|no|not|mat|nahi)(?: (?:need|want|a|the|issue|asking|for|my)){0,4} refund|refund (?:bilkul |toh |to )?(?:nahi chahiye|mat|nahi kar|nahi lena|nahi chaiye|na kar))\b/;
const twice =
  /\b(?:do baar|2 baar|2bar|2baar|dobaar|dobara|twice|double|duplicate|2x|two times|two debits|do dafa|do martaba)\b/;
const debit =
  /\b(?:kat(?:a|e|i)?|cut|deduct(?:ed|ion)?|charg(?:e|ed|es)|debit(?:s|ed)?|chala gaya|chale gaye|kata|katt?e|nikal gaye)\b/;
const denyDebit =
  /\b(?:(?:not|nahi|mat|never|dont|wasnt|didnt|wasn t|didn t)(?: \w+){0,2} (?:do baar|twice|double|deducted|charged|debited|kat[aie]?)|(?:twice|do baar|double|duplicate|kat[aie]?|charge|debit|deduct|cut)(?: (?:charge|kat[aie]?|debit|hua|payment|deduct|to|toh|cut|gaye|kiya|lagi)){0,2} (?:nahi|mat)|(?:sirf|only|just) (?:ek baar|once)|(?:tried|retry|koshish|attempted) (?:do baar|twice))\b/;
const cancelEvent =
  /\b(?:order (?:automatically |auto |khud |apne aap )?(?:got |was |is )?cancelled|cancel (?:ho|hua|kar diya)|cancelled (?:ho|by))\b/;
const strongRequest =
  /\b(?:refund (?:karo|chahiye|kar do|please)|money back|paise wapas (?:do|karo)|(?:want|need|initiate|issue|give|process|please)(?: me)?(?: a| my| full)? refund)\b/;
const resolved =
  /\b(?:resolved|sorted|theek ho gaya|solve ho gaya|ab sahi hai|is fine now|fixed now|mil gaya ab)\b/;

function evidence(text, model) {
  const scores = Float64Array.from(model.bias);
  let norm = 0,
    hits = 0;
  for (const term of features(text)) {
    if (!Object.hasOwn(model.terms, term)) continue;
    const [idf, weights] = model.terms[term];
    norm += idf * idf;
    for (let i = 0; i < weights.length; i += 2)
      scores[weights[i]] += idf * weights[i + 1];
    hits++;
  }
  if (!hits) return null;
  const ordered = Array.from(scores, (s, i) => [
    i,
    (s - model.bias[i]) / Math.sqrt(norm) + model.bias[i],
  ]).sort((a, b) => b[1] - a[1]);
  const [[index, top], [, next]] = ordered;
  const [intent, category, issue_type] = model.routes[index];
  return { intent, category, issue_type, margin: top - next };
}

function selectMethod(text, otherwise) {
  const methods = [
    ["upi", /\b(?:upi|phonepe|gpay|google pay|bhim)\b/],
    ["card", /\bcard\b/],
    ["wallet", /\b(?:paytm|wallet)\b/],
    ["cod", /\b(?:cod|cash on delivery)\b/],
    ["emi", /\bemi\b/],
    ["netbanking", /\bnet ?banking\b/],
  ];
  return methods.find(([, re]) => re.test(text))?.[0] ?? otherwise;
}

function vetoes(s) {
  return { cancel: noCancel.test(s), refund: refundVeto.test(s) };
}

function stripVeto(s) {
  return s.replace(noCancel, " ").replace(refundVeto, " ");
}

// A language estimate for out-of-template messages. Ignore brands, IDs and issue names.
function language(text, s, prior) {
  const hi =
    s.match(
      /\b(?:hai|hain|tha|thi|ho|hua|hui|raha|rahi|hoga|ka|ke|ki|ko|nahi|mat|karo|karna|kya|kahan|kab|kaise|kyu|aur|pe|se|bhi|tak|ab|abhi|bhai|yaar|mera|meri|mujhe|maine|gaya|gaye|aaya|mila|batao|chahiye|bhejo|aaj|h|m|k)\b/g,
    )?.length ?? 0;
  const en =
    s.match(
      /\b(?:a|the|and|should|of|to|why|what|when|where|how|will|my|it|was|am|by|from|for|you|i|me|is|can|do|did|in|on|not|only|got|has|have|still|want|need|give|please|dont|just|but|already|with)\b/g,
    )?.length ?? 0;
  if (/[\u0900-\u097f]/u.test(text) && en < 3) return "hindi_dominant";
  if (hi >= 2 && hi >= 2 * en) return "hindi_dominant";
  if (en >= 3 && hi === 0) return "english_dominant";
  if (hi && en >= 2) return "balanced";
  return prior;
}

function explicitDouble(s) {
  return (
    twice.test(s) &&
    debit.test(s) &&
    /\b(?:paise|rs|amt|amount|upi|card|wallet|phonepe|bank|account|payment|paisa|gpay|charged|debited|deducted|debits|money|rupees|transaction)\b/.test(
      s,
    )
  );
}

export function buildRouter(data, linear, model) {
  const svm = buildExtractor(data, linear),
    knn = buildExtractor(data);
  return (text, mode = "svm") => {
    const original = (mode === "knn" ? knn : svm)(text);
    const s = normalize(text),
      veto = vetoes(s);
    const clean = stripVeto(s);
    const vote = evidence(clean, model);
    let margin = vote?.margin ?? 0;
    const record = original ? { ...original.record } : null;
    const hold = (reason, draft = record) => ({
      review: true,
      reason,
      margin,
      record: draft,
      baseline: original?.record ?? null,
    });
    const greetingOnly =
      /^(?:(?:hi|hello|hey|namaste|dear|please|help|team|bhai|ji|support|yaar|mujhe|chahiye|me|need|assistance|karo|urgent|madad|kijiye|customer|sir|mam|madam|thanks|i|can|you) ?)+$/;
    if (!s || text.trim().length < 3 || greetingOnly.test(s))
      return hold("No language evidence.", null);
    const payment = selectMethod(s, record?.payment_method ?? null);
    if (
      record &&
      (!original.similarity ||
        original.similarity < 0.45 ||
        veto.cancel ||
        veto.refund)
    )
      record.language_mix = language(text, s, record.language_mix);
    if (
      /\b(?:card|upi)\b.*\b(?:card|upi)\b/.test(s) &&
      /\bcard\b/.test(s) &&
      /\bupi\b/.test(s)
    )
      return hold("Confirm the payment method for this issue.", null);
    const duplicate = explicitDouble(clean);
    const clauses = text
      .split(
        /(?:[.!?;,।\n]+|\b(?:but|lekin|magar|aur|also|plus|and|instead|actually|however)\b)/i,
      )
      .map(normalize)
      .filter(Boolean);
    if (
      duplicate &&
      /\b(?:refund (?:mil gaya|aa gaya|received)|already refunded|reversed now|reversal received)\b/.test(
        s,
      )
    )
      return hold("The debit may already have been reversed.", null);
    if (duplicate && denyDebit.test(clean))
      return hold("The message may deny a second debit.", null);
    const active = clauses.filter(
      (c) => !resolved.test(c) && !noCancel.test(c) && !refundVeto.test(c),
    );
    const problem =
      /\b(?:fail\w*|late|delay\w*|cancel\w*|nahi|missing|broken|damage\w*|pending|wrong|galat|toot\w*|stuck|kharab|locked|error|timed out|timeout|invalid|overdue|unavailable|not working|never arrived)\b/;
    const issues = active
      .filter((c) => problem.test(c))
      .map((c) => evidence(c, model))
      .filter((r) => r && r.margin >= 0.42);
    const competing = new Set(issues.map((r) => r.issue_type));
    if (
      (veto.cancel && active.some((c) => cancelEvent.test(c))) ||
      competing.size > 1
    )
      return hold(
        "Multiple active issues need a reviewer to choose the main request.",
        null,
      );
    if (
      (veto.cancel || veto.refund) &&
      !active.length &&
      !/\b(?:fail|failed|delay|delayed|kab|arrive|replacement|track|update|status|double|twice|do baar|broken|damaged|exchange|badal|return|otp)\b/.test(
        clean,
      )
    )
      return hold("Only a denied request is clear.", null);
    if (duplicate) {
      const method = selectMethod(
        s.replace(
          /\b(?:not (?:by |with |via )?|no )(?:card|upi)\b|\b(?:card|upi)(?: se)? nahi\b/g,
          "",
        ),
        null,
      );

      if (!record) return hold("Confirm a possible duplicate debit.", null);
      Object.assign(record, {
        intent: "complaint",
        category: "payments",
        issue_type:
          method === "card" ? "card_charged_twice" : "duplicate_charge",
        payment_method: method,
        sentiment: "negative",
        urgency: "high",
        resolution_requested:
          !veto.refund && strongRequest.test(s)
            ? "refund"
            : /\b(?:why|kyu|kaise|explain|reason)\b/.test(s)
              ? "information"
              : "none",
      });
      if (!record.order_id)
        record.order_id = text.match(/(?:ORD|#|IN-)\d{3,12}\b/i)?.[0] ?? null;
      return hold(
        "Possible duplicate debit. Verify the transaction before acting.",
      );
    }
    if (!vote || !original)
      return hold("Insufficient evidence for a support route.", null);
    let chosen = mode === "knn" ? original.record : vote;
    if (veto.cancel || veto.refund || resolved.test(s)) {
      const focused = active.length === 1 ? evidence(active[0], model) : vote;
      chosen = focused ?? vote;
      margin = chosen.margin;
    }
    if (
      veto.cancel &&
      (/\b(?:when|kab)\b.*\b(?:arrive|delivered|aayega|ayega|milega|pahunchega)\b/.test(
        clean,
      ) ||
        /\b(?:delivery|deliver) (?:kab|when)\b|\b(?:when|kab) (?:tak )?(?:delivery|deliver)\b/.test(
          clean,
        )) &&
      !clean.includes("refund")
    ) {
      chosen = {
        intent: "order_inquiry",
        category: "orders",
        issue_type: "expected_delivery",
      };
    }
    if (
      (veto.cancel && chosen.issue_type === "order_cancelled") ||
      ((veto.cancel || veto.refund) &&
        ["out_of_domain", "spam", "praise"].includes(chosen.intent)) ||
      (veto.refund && chosen.intent === "refund_request")
    )
      return hold(
        "The predicted action conflicts with an explicit instruction.",
        null,
      );
    if (["duplicate_charge", "card_charged_twice"].includes(chosen.issue_type))
      return hold("Confirm whether a second debit actually occurred.", null);
    if (
      chosen.issue_type === "order_cancelled" &&
      !cancelEvent.test(s) &&
      !s.includes("cancelled")
    )
      return hold("An order cancellation is not confirmed.", null);
    for (const key of ["intent", "category", "issue_type"])
      record[key] = chosen[key];
    if (["spam", "out_of_domain"].includes(record.intent)) {
      Object.assign(record, {
        payment_method: null,
        order_id: null,
        product_name: null,
        resolution_requested: "none",
      });
    } else {
      record.payment_method = payment;
      record.order_id ??= text.match(/(?:ORD|#|IN-)\d{3,12}\b/i)?.[0] ?? null;
    }
    if (
      (veto.refund ||
        veto.cancel ||
        !original.similarity ||
        original.similarity < 0.45) &&
      !["spam", "out_of_domain", "praise"].includes(record.intent)
    ) {
      if (record.intent === "complaint") record.sentiment = "negative";
      if (/\b(?:urgent|immediately|abhi|aaj hi|today itself|asap)\b/.test(s))
        record.urgency = "high";
      else if (
        record.intent === "complaint" &&
        !/\b(?:no rush|time mile)\b/.test(s)
      )
        record.urgency = "medium";
      if (!veto.refund && strongRequest.test(clean))
        record.resolution_requested = "refund";
      else if (
        /\b(?:replacement|replace|exchange|naya piece|doosra bhejo)\b/.test(
          clean,
        ) &&
        !/(?:replacement|exchange) (?:nahi|mat)/.test(clean)
      )
        record.resolution_requested = "replacement";
      else if (/\b(?:status|update|kab|kahan|where|when|track)\b/.test(clean))
        record.resolution_requested = "status_update";
      else if (/\b(?:why|kyu|kaise|reason|how|explain)\b/.test(clean))
        record.resolution_requested = "information";
      else if (record.intent === "negotiating")
        record.resolution_requested = "discount";
      else record.resolution_requested = "none";
    }
    if (veto.refund && record.resolution_requested === "refund")
      record.resolution_requested = "none";
    if (
      /\b(?:not|dont|no|nahi|mat) (?:want |a |to |any )?(?:replace|replacement|exchange|return)\b|\b(?:replace|replacement|exchange|return) (?:nahi chahiye|mat)\b/.test(
        s,
      ) &&
      (record.resolution_requested === "replacement" ||
        record.category === "returns")
    )
      return hold("A return or replacement appears to be ruled out.", null);
    if (
      veto.cancel &&
      !duplicate &&
      active.length === 0 &&
      record.category !== "payments"
    )
      return hold(
        "Confirm the request separately from the cancellation instruction.",
        null,
      );
    if (
      mode === "knn" &&
      (original.similarity < 0.32 || vote.issue_type !== record.issue_type)
    )
      return hold("The nearest examples do not support a reliable route.");
    return {
      record,
      margin,
      baseline: original.record,
      review: false,
      example: original.example,
      similarity: original.similarity,
    };
  };
}

export function decide(result, threshold) {
  if (result.review || result.margin >= threshold) return result;
  return {
    ...result,
    review: true,
    reason: "The leading routes are too close to call.",
  };
}
