// Normalization is restricted to classification features. Entity spans use the input.
const lexicon = {
  nhi: "nahi",
  ni: "nahi",
  nai: "nahi",
  nahin: "nahi",
  nhiin: "nahi",
  mt: "mat",
  krna: "karna",
  kro: "karo",
  krdo: "kardo",
  odr: "order",
  ordr: "order",
  odar: "order",
  ord: "order",
  cncl: "cancel",
  cancle: "cancel",
  cansel: "cancel",
  cnsl: "cancel",
  cancell: "cancel",
  radd: "cancel",
  rad: "cancel",
  canceled: "cancelled",
  dlyd: "delayed",
  delvry: "delivery",
  dilivery: "delivery",
  dlvry: "delivery",
  delivry: "delivery",
  pymnt: "payment",
  pymt: "payment",
  pmt: "payment",
  paymnt: "payment",
  paisa: "paise",
  pese: "paise",
  pse: "paise",
  br: "baar",
  bar: "baar",
  gye: "gaye",
  kte: "kate",
  kt: "kat",
  dbara: "dobara",
  dubara: "dobara",
  refnd: "refund",
  rfnd: "refund",
  refunnd: "refund",
  rfd: "refund",
  pndng: "pending",
  wapis: "wapas",
  vapas: "wapas",
  bdl: "badal",
  rplcmnt: "replacement",
  rtrn: "return",
  pkup: "pickup",
  trck: "track",
  trking: "tracking",
  trckng: "tracking",
  kb: "kab",
  kha: "kahan",
  khn: "kahan",
  kidhar: "kahan",
  kidhr: "kahan",
  chl: "chal",
  plz: "please",
  pls: "please",
  tuta: "toota",
  tut: "toot",
  toota: "toota",
  galat: "galat",
  glt: "galat",
  galath: "galat",
  msg: "message",
  wrnty: "warranty",
  acnt: "account",
  acct: "account",
  phn: "phone",
  nmbr: "number",
  cpn: "coupon",
  dsct: "discount",
  दो: "do",
  बार: "baar",
  कट: "kat",
  कटे: "kate",
  गए: "gaye",
  पैसे: "paise",
  पैसा: "paise",
  दोबारा: "dobara",
  नहीं: "nahi",
  मत: "mat",
  करना: "karna",
  करो: "karo",
  रद्द: "cancel",
  कैंसल: "cancel",
  ऑर्डर: "order",
  कब: "kab",
  कहाँ: "kahan",
  कहां: "kahan",
  आया: "aaya",
  आएगा: "aayega",
  गया: "gaya",
  कर: "kar",
  दिया: "diya",
  मिला: "mila",
  खराब: "kharab",
  है: "hai",
  मेरा: "mera",
  का: "ka",
  से: "se",
  वापस: "wapas",
  भेजो: "bhejo",
  अभी: "abhi",
  गलत: "galat",
  बदलो: "badlo",
  बदलना: "badalna",
  नंबर: "number",
  टूटा: "toota",
  मुझे: "mujhe",
};
export function normalize(text) {
  return (
    text
      .normalize("NFKC")
      .toLowerCase()
      .replace(/\b(?:ord|in-)?\d{5,}\b/g, " ")
      .replace(/\b(?:don['’]?t|do not)\b/g, "dont")
      .replace(/\bu[ .-]?p[ .-]?i\b/g, "upi")
      .replace(/([a-z])\1{2,}/g, "$1")
      .match(/[\p{L}\p{M}\p{N}]+/gu) ?? []
  )
    .map((w) => (Object.hasOwn(lexicon, w) ? lexicon[w] : w))
    .join(" ");
}
export function features(text) {
  const terms = new Set();
  for (const w of normalize(text).split(" ")) {
    if (!w) continue;
    terms.add(w);
    const chars = Array.from("^" + w + "$");
    for (let n = 3; n <= 4; n++)
      for (let i = 0; i <= chars.length - n; i++)
        terms.add("~" + chars.slice(i, i + n).join(""));
  }
  return [...terms];
}
