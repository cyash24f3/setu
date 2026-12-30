# Annotation guide

This guide is the single source of truth for reviewing or creating SETU
labels. Annotate only what the message supports. Do not infer hidden order
details or the user’s preferred action.

## Decision order

1. Read the full message once without labeling.
2. Decide whether it is spam or outside e-commerce support. Stop if either
   applies.
3. Identify the main user goal and choose `intent`.
4. Choose the broad `category`.
5. Choose the specific `issue_type`.
6. Judge urgency, sentiment, and language independently.
7. Copy only explicitly present entities.
8. Label the explicitly requested resolution. Use `none` when no action is
   requested.
9. Validate the complete object, not individual fields in isolation.

When a message contains several problems, label the problem tied to the
strongest explicit request. Add a reviewer note if the primary issue is truly
ambiguous.

## Fields

### `intent`

| Label | Use when |
|---|---|
| `complaint` | The user reports a failure, defect, delay, wrong item, access problem, or poor service. |
| `order_inquiry` | The main goal is information about order status, tracking, or expected delivery. |
| `refund_request` | The user requests or checks return of money. |
| `praise` | The main content is positive feedback without a request for support. |
| `negotiating` | The user requests a lower price, coupon, deal, or better offer. |
| `spam` | Unsolicited promotional, fraudulent, click, call, earning, or recruitment content. |
| `out_of_domain` | A genuine request unrelated to e-commerce support. |

A delayed delivery asking for status remains `complaint` when the failure is
central. A neutral “where is my order?” is `order_inquiry`. “The item is bad,
refund me” is normally `complaint` if the defect is central; a message about
missing refund money is `refund_request`.

### `category`

Use one of `orders`, `refunds`, `payments`, `products`, `returns`, `account`,
`offers`, `spam`, or `ood`. Spam must use `spam`; out-of-domain must use `ood`.

### `issue_type`

Choose the specific scenario encoded by the message. Current families cover:

- Orders: status, delayed delivery, cancellation, wrong address, tracking,
  expected delivery.
- Refunds: status, failed, money not credited, pending, partial refund.
- Payments: wallet, timeout, COD, EMI, duplicate card charge, UPI.
- Products: warranty, defective item, installation, counterfeit item, missing
  accessories.
- Returns: exchange, replacement, return pickup, damaged item, size mismatch.
- Account: address, phone, profile or email update, login and OTP.
- Offers: cashback, negotiation, discount, coupon request and price match.
- Praise: use a null issue and the orders, products or refunds category.
  General praise for support takes a null category as well.
- Spam and OOD: the matching generator scenario.

Use the exact snake-case value from `taxonomy.py`. Never create a synonym such
as `payment`, `product_quality`, or `customer_support`.

### `urgency`

- `high`: explicit immediate need, same-day demand, severe monetary impact, or
  repeated prolonged failure.
- `medium`: asks for prompt action, mentions waiting, or indicates meaningful
  inconvenience.
- `low`: informational, appreciative, no-rush, promotional, or no time
  pressure.

Anger is not automatically high urgency. Keep sentiment and urgency separate.

### `sentiment`

- `negative`: dissatisfaction, frustration, accusation, or an adverse outcome.
- `neutral`: factual request without clear emotion.
- `positive`: praise, gratitude, or clear satisfaction.

### `language_mix`

- `hindi_dominant`: most meaning-bearing content is Hindi/Hinglish grammar.
- `english_dominant`: most meaning-bearing content is English.
- `balanced`: both languages make substantial contributions.

Judge the message, not the customer identity. Brand names and interface terms
such as “refund” do not by themselves make a message English-dominant.

### Entities

`order_id`, `product_name`, and `payment_method` are nullable extraction
fields. Copy the visible surface value for IDs and products. Normalize payment
aliases to `upi`, `wallet`, `card`, `emi`, `cod`, or `netbanking`.

Never infer an order ID from an ordinary phone number. Never infer payment
method merely from an issue such as “payment failed.” Spam and OOD rows must
have all three entity fields set to null.

### `resolution_requested`

| Label | Meaning |
|---|---|
| `none` | No explicit action is requested. |
| `information` | Explanation, instructions, eligibility, or general details. |
| `replacement` | A new item or exchanged piece. |
| `status_update` | Current progress or tracking update. |
| `refund` | Money returned. |
| `discount` | Coupon, lower price, cashback deal, or offer. |

Do not turn the likely operational outcome into a requested resolution. A
defective item with no stated request can be `none`.

## Routing and negation

A request to keep an order active is evidence against `order_cancelled`. A message that says the shopper did not cancel but the shop already cancelled describes an actual cancellation. Distinguish a disallowed action from a reported event.

Use `complaint / payments / duplicate_charge` when the customer says the same payment was debited twice without an explicit card charge. Copy a stated payment method, including UPI. Use `card_charged_twice` for a card. Two attempts alone do not establish two debits. “Please check” alone does not request a refund. Treat a reported double debit as high urgency for verification.

For multiple issues, separate resolved background from the current request. When the message explicitly rejects a refund or replacement, do not select it as the requested resolution. Review unclear primary issues independently and document disagreements.

The [150-case blind review](routing.md#independent-review) is separate from original message collection.

## Review queue procedure

Open `data/review/review_queue.csv` in a spreadsheet. For each row, compare the
message with all ten labels.

Use `accept` when every field is correct, `edit` when the message is usable but
one or more labels need correction, and `reject` when the text is unnatural,
ambiguous, contradictory, or unsafe. Explain every edit or rejection in
`reviewer_notes`.

Review in at least two passes. The first pass checks meaning and naturalness.
The second pass checks consistency against earlier decisions. Do not change the
taxonomy midway through a pass; record proposed taxonomy changes separately,
then regenerate the data if the contract changes.

## Adjudication and quality reporting

Ask a second fluent Hinglish speaker to
independently review a subset. Compare exact agreement and per-field agreement.
Resolve disagreements using this guide and record the decision. Only then
change `review_status` from `synthetic_validated` to a human-review status.

Do not report automated Pydantic validity as human annotation accuracy. They
measure different things.
