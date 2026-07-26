from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

from setu.data.io import write_jsonl
from setu.schema import (
    DatasetRecord,
    LanguageMix,
    PaymentMethod,
    RecordMetadata,
    Resolution,
    Sentiment,
    Urgency,
)
from setu.taxonomy import INTENT_TARGETS, Scenario, scenarios_for

GENERATOR_VERSION = "2.1.0"
DEFAULT_SEED = 20260724

PRODUCTS = (
    "Samsung refrigerator",
    "Nike running shoes",
    "boAt headphones",
    "Prestige pressure cooker",
    "Philips air fryer",
    "OnePlus phone",
    "Bata sandals",
    "Wildcraft backpack",
    "Lakme lipstick",
    "Voltas AC",
    "JBL earbuds",
    "Sony television",
    "Kent water purifier",
    "Levi's jeans",
    "Puma t-shirt",
    "Noise smartwatch",
    "Havells geyser",
    "Mi power bank",
    "Mamaearth face wash",
    "Amul protein shake",
)

PAYMENT_TEXT: dict[PaymentMethod, tuple[str, ...]] = {
    PaymentMethod.UPI: (
        "UPI se payment ki thi",
        "GPay payment use kiya tha",
        "PhonePe se pay kiya",
    ),
    PaymentMethod.WALLET: (
        "Paytm wallet use kiya tha",
        "wallet se payment ki",
        "Amazon Pay wallet lagaya tha",
    ),
    PaymentMethod.CARD: (
        "debit card se pay kiya tha",
        "credit card payment thi",
        "card se transaction ki",
    ),
    PaymentMethod.EMI: (
        "EMI payment select ki thi",
        "EMI option use kiya tha",
        "payment EMI par thi",
    ),
    PaymentMethod.COD: (
        "cash on delivery select kiya tha",
        "order COD par tha",
        "COD payment option tha",
    ),
    PaymentMethod.NETBANKING: (
        "net banking se payment ki thi",
        "netbanking transaction tha",
        "payment net banking se hua",
    ),
}

ORDER_PATTERNS = ("ORD{number}", "#{short}", "{number}", "IN-{short}")

OPENERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "hi team",
        "hello support",
        "bhai please help",
        "yaar ek problem hai",
        "namaste support",
        "please check karo",
        "mujhe help chahiye",
        "sunno ek issue hai",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "bhai zara dekho",
        "yaar meri madad karo",
        "namaste ji",
        "suniyega ek dikkat hai",
        "kripya jaldi dekho",
        "mujhe samajh nahi aa raha",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "hello team",
        "please help",
        "I need assistance",
        "could you check this",
        "hi customer support",
        "I have an issue",
    ),
}

CLOSERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "please check karke batao",
        "iska solution bata do",
        "jaldi response karna",
        "team please help",
        "ab kya karna chahiye",
        "proper update de do",
        "please resolve karo",
        "reply kar dena",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "jaldi se bata do kya karun",
        "kripya iska hal nikalo",
        "meri madad kar do",
        "sahi jankari de do",
        "ab aur intezar nahi ho raha",
        "iska kuch karo na",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "please look into this",
        "I need a clear update",
        "please resolve this",
        "let me know what to do",
        "I would appreciate your help",
        "please respond soon",
    ),
}

PRAISE_OPENERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "hi team bas feedback dena tha",
        "hello team ek achhi baat share karni thi",
        "aaj ka experience batana tha",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "namaste ji bas shukriya kehna tha",
        "dil se ek baat batani thi",
        "aaj bahut achha laga",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "hello team, just wanted to say",
        "thank you team",
        "I wanted to share some positive feedback",
    ),
}

PRAISE_CLOSERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "thank you team",
        "aise hi good work karte raho",
        "overall experience bahut achha raha",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "poori team ko dhanyavaad",
        "aise hi achha kaam karte rahiye",
        "mera anubhav bahut achha raha",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "keep up the good work",
        "I really appreciate it",
        "overall, I had a great experience",
    ),
}

NEGOTIATION_OPENERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "hi seller ek deal poochni thi",
        "hello team price ke baare mein baat karni hai",
        "ye item pasand aaya hai",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "namaste ji daam poochna tha",
        "ye samaan lena hai",
        "kharidne se pehle ek baat poochni hai",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "hello, I am interested in this item",
        "before I place the order",
        "I would like to discuss the price",
    ),
}

NEGOTIATION_CLOSERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: (
        "best offer bata do",
        "deal possible hai kya",
        "final price share kar do",
    ),
    LanguageMix.HINDI_DOMINANT: (
        "sabse achha daam bata dijiye",
        "kuch behtar bhaav mil sakta hai kya",
        "aakhri keemat bata do",
    ),
    LanguageMix.ENGLISH_DOMINANT: (
        "please share your best offer",
        "let me know the best final price",
        "is a better deal possible",
    ),
}

OOD_OPENERS: dict[LanguageMix, tuple[str, ...]] = {
    LanguageMix.BALANCED: ("ek quick question", "waise ek baat poochni thi", "hello"),
    LanguageMix.HINDI_DOMINANT: ("ek sawaal tha", "zara bataiye", "namaste"),
    LanguageMix.ENGLISH_DOMINANT: ("quick question", "hello", "could you tell me"),
}

PRAISE_DETAILS = (
    "five star experience raha",
    "service bahut professional thi",
    "response clear aur fast tha",
    "I felt genuinely well supported",
    "this made my day",
    "I am really impressed",
    "team appreciation deserve karti hai",
    "poora experience smooth tha",
    "no follow-up was needed",
    "issue first contact mein solve ho gaya",
    "the staff was courteous",
    "overall five out of five",
)

OOD_CONTEXT = (
    "bas general knowledge ke liye pooch raha hoon",
    "just curious",
    "ye shopping se related nahi hai",
    "short answer dena",
    "school assignment ke liye chahiye",
    "sirf ek general sawaal hai",
)

URGENCY_TEXT: dict[Urgency, tuple[str, ...]] = {
    Urgency.LOW: (
        "jab possible ho tab bata dena",
        "no rush but please check",
        "time mile toh update dena",
    ),
    Urgency.MEDIUM: (
        "aaj update mil jaye toh achha hoga",
        "kaafi time se wait kar raha hoon",
        "please isko jaldi dekhna",
        "I have already contacted support once",
    ),
    Urgency.HIGH: (
        "ye urgent hai aaj hi resolve chahiye",
        "paise ka issue hai please immediately check",
        "this needs immediate attention",
        "bahut delay ho gaya ab urgent help chahiye",
    ),
}

RESOLUTION_TEXT: dict[Resolution, tuple[str, ...]] = {
    Resolution.NONE: (),
    Resolution.INFORMATION: (
        "mujhe clear information chahiye",
        "please process explain kar do",
        "bas sahi details bata do",
    ),
    Resolution.REPLACEMENT: (
        "mujhe replacement chahiye",
        "please naya piece bhejo",
        "I want this item replaced",
    ),
    Resolution.STATUS_UPDATE: (
        "current status update bhejo",
        "please latest update share karo",
        "mujhe progress ka update chahiye",
    ),
    Resolution.REFUND: (
        "mujhe amount refund chahiye",
        "please paise wapas karo",
        "I want a full refund",
    ),
    Resolution.DISCOUNT: (
        "koi discount apply kar do",
        "please better price offer karo",
        "I am looking for a discount",
    ),
}

EMOJIS: dict[Sentiment, tuple[str, ...]] = {
    Sentiment.NEGATIVE: ("😕", "😡", "😞", "🙏", "!!!"),
    Sentiment.NEUTRAL: ("🙏", "🙂", "🤝", "👍"),
    Sentiment.POSITIVE: ("👍", "🙂", "🙏", "✨"),
}

TYPO_REPLACEMENTS = {
    "nahi": ("nhi", "ni"),
    "delivery": ("dilivery", "delivry"),
    "order": ("ordr", "odar"),
    "please": ("pls", "plz"),
    "problem": ("problm", "issue"),
    "refund": ("refnd", "refunnd"),
    "karna": ("krna", "karna"),
    "mujhe": ("muje", "mujhe"),
    "chahiye": ("chaiye", "chahie"),
}


def _pick_language(rng: random.Random) -> LanguageMix:
    return rng.choices(
        (LanguageMix.BALANCED, LanguageMix.HINDI_DOMINANT, LanguageMix.ENGLISH_DOMINANT),
        weights=(68, 17, 15),
        k=1,
    )[0]


def _pick_urgency(scenario: Scenario, rng: random.Random) -> Urgency:
    if scenario.issue_type in {"card_charged_twice", "money_not_credited", "refund_failed"}:
        weights = (12, 38, 50)
    elif scenario.intent.value in {"spam", "out_of_domain", "praise", "negotiating"}:
        return Urgency.LOW
    elif scenario.intent.value == "complaint":
        weights = (32, 48, 20)
    else:
        weights = (55, 38, 7)
    return rng.choices((Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH), weights=weights, k=1)[0]


def _pick_sentiment(scenario: Scenario, rng: random.Random) -> Sentiment:
    if scenario.intent.value == "praise":
        return Sentiment.POSITIVE
    if scenario.intent.value == "complaint":
        return rng.choices((Sentiment.NEGATIVE, Sentiment.NEUTRAL), weights=(82, 18), k=1)[0]
    if scenario.intent.value == "refund_request":
        return rng.choices((Sentiment.NEGATIVE, Sentiment.NEUTRAL), weights=(65, 35), k=1)[0]
    if scenario.intent.value == "negotiating":
        return rng.choices((Sentiment.NEUTRAL, Sentiment.POSITIVE), weights=(85, 15), k=1)[0]
    return Sentiment.NEUTRAL


def _make_order_id(rng: random.Random) -> str:
    number = rng.randint(100000, 999999999999)
    short = rng.randint(10000, 999999)
    return rng.choice(ORDER_PATTERNS).format(number=number, short=short)


def _apply_noise(
    text: str,
    sentiment: Sentiment,
    rng: random.Random,
    allow_emoji: bool = True,
) -> tuple[str, list[str]]:
    tags: list[str] = []
    if rng.random() < 0.32:
        candidates = [word for word in TYPO_REPLACEMENTS if re.search(rf"\b{word}\b", text, re.I)]
        if candidates:
            word = rng.choice(candidates)
            replacement = rng.choice(TYPO_REPLACEMENTS[word])
            text = re.sub(rf"\b{word}\b", replacement, text, count=1, flags=re.I)
            tags.append("typo")
    if rng.random() < 0.12:
        text = text.upper()
        tags.append("uppercase")
    elif rng.random() < 0.12:
        text = text.capitalize()
        tags.append("sentence_case")
    if allow_emoji and rng.random() < 0.3:
        text = f"{text} {rng.choice(EMOJIS[sentiment])}"
        tags.append("emoji")
    if rng.random() < 0.15:
        text = re.sub(r"\s+", "  ", text, count=1)
        tags.append("spacing")
    return text.strip(), tags


def _compose_record(
    scenario: Scenario,
    sequence: int,
    rng: random.Random,
    seen: set[str],
) -> DatasetRecord:
    for attempt in range(100):
        language = _pick_language(rng)
        urgency = _pick_urgency(scenario, rng)
        sentiment = _pick_sentiment(scenario, rng)
        resolution = rng.choice(scenario.resolutions)

        if language == LanguageMix.ENGLISH_DOMINANT:
            clause_index = 2
        else:
            clause_index = rng.randrange(min(2, len(scenario.clauses)))
        clause = scenario.clauses[clause_index]

        structure = rng.randrange(6)
        opener = rng.choice(OPENERS[language])
        closer = rng.choice(CLOSERS[language])
        if scenario.intent.value == "praise":
            opener = rng.choice(PRAISE_OPENERS[language])
            closer = rng.choice(PRAISE_CLOSERS[language])
        elif scenario.intent.value == "negotiating":
            opener = rng.choice(NEGOTIATION_OPENERS[language])
            closer = rng.choice(NEGOTIATION_CLOSERS[language])
        elif scenario.intent.value == "out_of_domain":
            opener = rng.choice(OOD_OPENERS[language])
            closer = ""
        elif scenario.intent.value == "spam":
            opener = ""
            closer = ""

        if structure == 0:
            text = f"{opener}, {clause}. {closer}"
        elif structure == 1:
            text = f"{clause}, {closer}"
        elif structure == 2:
            text = f"{opener} — {clause}"
        elif structure == 3:
            text = f"{clause}. {opener}"
        elif structure == 4:
            text = f"{opener}. {clause}. {closer}"
        else:
            text = f"{clause}; {closer}"
        text = text.strip(" ,.—;")
        text, noise_tags = _apply_noise(
            text,
            sentiment,
            rng,
            allow_emoji=scenario.intent.value != "spam",
        )

        order_id = None
        product_name = None
        payment_method = None
        details: list[str] = []

        if scenario.intent.value == "spam":
            if scenario.issue_type == "click_link":
                details.append(f"https://offer.example/claim-{rng.randint(10000, 999999)}")
            elif scenario.issue_type == "call_now":
                details.append(f"contact {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}")
            else:
                details.append(
                    rng.choice(
                        (
                            f"daily {rng.choice((1500, 2500, 5000, 9000))} rupaye guaranteed",
                            f"only {rng.choice((5, 10, 25, 50))} seats left",
                            f"join batch {rng.randint(100, 9999)} today",
                        )
                    )
                )
        elif scenario.intent.value == "praise":
            details.append(rng.choice(PRAISE_DETAILS))
        elif scenario.intent.value == "out_of_domain":
            details.append(rng.choice(OOD_CONTEXT))

        if rng.random() < scenario.product_probability:
            product_name = rng.choice(PRODUCTS)
            details.append(
                rng.choice(
                    (
                        f"product {product_name} hai",
                        f"item is {product_name}",
                        f"{product_name} ke liye",
                    )
                )
            )

        if rng.random() < scenario.order_probability:
            order_id = _make_order_id(rng)
            details.append(
                rng.choice(
                    (f"order ID {order_id}", f"mera order {order_id}", f"reference {order_id}")
                )
            )

        if rng.random() < scenario.payment_probability:
            if scenario.issue_type == "cod_issue":
                payment_method = PaymentMethod.COD
            elif scenario.issue_type == "emi_issue":
                payment_method = PaymentMethod.EMI
            elif scenario.issue_type == "upi_failed":
                payment_method = PaymentMethod.UPI
            elif scenario.issue_type == "wallet_issue":
                payment_method = PaymentMethod.WALLET
            elif scenario.issue_type == "card_charged_twice":
                payment_method = PaymentMethod.CARD
            else:
                payment_method = rng.choice(tuple(PaymentMethod))
            details.append(rng.choice(PAYMENT_TEXT[payment_method]))

        if resolution != Resolution.NONE:
            details.append(rng.choice(RESOLUTION_TEXT[resolution]))

        if scenario.intent.value not in {
            "praise",
            "negotiating",
            "spam",
            "out_of_domain",
        } and (urgency != Urgency.LOW or rng.random() < 0.22):
            details.append(rng.choice(URGENCY_TEXT[urgency]))

        rng.shuffle(details)
        if details:
            separator = rng.choice((". ", ", ", " — "))
            text = f"{text}{separator}{'. '.join(details)}"

        text = re.sub(r"\s+", " ", text).strip()
        normalized = re.sub(r"\W+", " ", text.casefold()).strip()
        if normalized in seen:
            rng.seed(rng.randint(0, 2**31 - 1) + attempt + sequence)
            continue
        seen.add(normalized)

        family = f"{scenario.id}:c{clause_index}:s{structure}:{language.value}"
        metadata = RecordMetadata(
            source="setu_compositional_generator",
            generator_version=GENERATOR_VERSION,
            scenario_id=scenario.id,
            template_family=family,
            style=language.value,
            noise_tags=noise_tags,
            split_group=family,
        )
        return DatasetRecord(
            id=f"setu-{sequence:06d}",
            text=text,
            intent=scenario.intent,
            category=scenario.category,
            issue_type=scenario.issue_type,
            urgency=urgency,
            sentiment=sentiment,
            language_mix=language,
            order_id=order_id,
            product_name=product_name,
            payment_method=payment_method,
            resolution_requested=resolution,
            metadata=metadata,
        )
    raise RuntimeError(f"could not generate a unique record for {scenario.id}")


def generate_dataset(size: int = 6000, seed: int = DEFAULT_SEED) -> list[DatasetRecord]:
    if size != sum(INTENT_TARGETS.values()):
        raise ValueError(
            f"default intent targets require exactly {sum(INTENT_TARGETS.values())} rows"
        )

    rng = random.Random(seed)
    seen: set[str] = set()
    records: list[DatasetRecord] = []
    sequence = 1

    for intent, target in INTENT_TARGETS.items():
        scenarios = list(scenarios_for(intent))
        rng.shuffle(scenarios)
        for index in range(target):
            scenario = scenarios[index % len(scenarios)]
            records.append(_compose_record(scenario, sequence, rng, seen))
            sequence += 1

    rng.shuffle(records)
    return [
        record.model_copy(update={"id": f"setu-{index:06d}"})
        for index, record in enumerate(records, 1)
    ]


def distribution(records: list[DatasetRecord], field: str) -> Counter[str]:
    return Counter(str(getattr(record, field)) for record in records)


def generate_to_path(path: Path, size: int = 6000, seed: int = DEFAULT_SEED) -> int:
    return write_jsonl(path, generate_dataset(size=size, seed=seed))
