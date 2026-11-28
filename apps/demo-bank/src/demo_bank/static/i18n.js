// UI texts that come from guard/core as codes -> short English. Unknown codes fall back to the
// text guard sent (or the code itself).
"use strict";

const REASONS = {
  AMOUNT_X_P95: "Much bigger than your usual payments",
  INSTANT_PAYMENT: "Instant transfer: money leaves in seconds",
  SUSPICIOUS_REFERENCE: "The payment reference looks like a known scam",
  UNUSUAL_BEHAVIOUR: "This doesn't look like how you usually pay",
  NEW_PAYEE: "You haven't paid this person before",
  REPEAT_GROWING_PAYEE: "Payments to this payee keep growing",
  CRYPTO_OR_EMI_PAYEE: "The payee is a crypto exchange or payment app",
  FIRST_FOREIGN_TRANSFER: "Your first transfer abroad",
  VOP_MISMATCH_OVERRIDDEN: "The name doesn't match the account holder",
  PAYEE_MANY_SENDERS: "Many different people have paid this account lately",
  PAYEE_MULE_SCORE: "The receiving account looks like a money-mule account",
  VULNERABILITY: "Extra protection is on for your account",
  SAVINGS_DRAINED: "Savings were moved out recently",
  NEW_LOAN: "A new loan or overdraft was taken recently",
  SPLIT_PAYMENTS: "Several payments to new payees today",
  NEW_DEVICE_24H: "Sent from a new device",
  ON_ACTIVE_CALL: "You're on a phone call while paying",
  REMOTE_ACCESS: "Remote access or screen sharing is on",
  LIMIT_RAISED: "Your transfer limit was raised recently",
  BANK_FRAUD_SCORE: "The bank's fraud system flagged it",
  SENDER_MULE_SCORE: "The sending account looks like a money-mule account",
  MANY_NEW_SENDERS_48H: "Many new senders in 48 hours",
  PASSTHROUGH_FLOW: "Money moves straight out again",
  VICTIM_INFLOWS: "Incoming payments look like they came from scam victims",
  NEW_ACCOUNT: "New or long-dormant account",
  REPORTED_FRAUD: "Fraud was already reported on this account",
  TURNOVER_KYC_MISMATCH: "Turnover doesn't match declared income",
  SHARED_DEVICE: "Device used by several customers",
  MULE_NETWORK: "Linked to known mule accounts",
  ACCOUNT_TAKEOVER: "Contacts or device changed recently",
  PAYEE_ON_WATCHLIST: "The payee is on the confirmed mule list",
  SUPPLIER_IBAN_CHANGED: "This supplier's bank details have changed",
  CUSTOMER_ANSWER: "One of your answers matches a scam pattern",
};

// Reason from guard: {code, text} (client) or {code, weight, text} (operator). Translated by code;
// an unknown code shows the core's text as is.
function reasonInfo(r) {
  const code = r && r.code ? String(r.code) : null;
  const text = (code && REASONS[code]) || (r && r.text) || code || "";
  return { code, text, weight: r && r.weight };
}

const QUESTIONS = {
  called_by: "Did someone call and ask you to send this money?",
  purpose: "What is this payment for?",
  helper: "Is anyone helping you make this payment?",
  met_payee: "Have you met the payee in person?",
  details_source: "Where did you get these payment details?",
};
const OPTIONS = {
  no: "No",
  yes: "Yes",
  bank_police_support: "Yes — the bank, police or support",
  other_person: "Yes — someone else",
  purchase: "Buying something",
  family: "Family or friends",
  safe_or_new_account: "Moving money to a safe or new account",
  own_account: "To my own account",
  promised_income_or_recovery: "Investment, promised returns or getting lost money back",
  other: "Something else",
  relative: "A relative",
  remote_access: "Someone with access to my screen or phone",
  online_only: "No, only online",
  contract_or_known: "Contract or a payee I know",
  new_details_by_message: "New details sent by email or message",
};

const STATUS = {
  ALLOWED: "Sent",
  WARNED: "Warning shown",
  AWAITING_ANSWERS: "Waiting for answers",
  COOLING_OFF: "Paused",
  READY_TO_CONFIRM: "Ready to confirm",
  HOLD: "Held for review",
  CONFIRMED: "Confirmed",
  CANCELLED: "Cancelled",
  EXPIRED: "Expired",
  REJECTED: "Rejected",
  PASSED_UNSCREENED: "Sent — passed without screening",
};
const ACTIONS = { ALLOW: "Allow", WARN: "Warn", CHALLENGE: "Ask questions", COOLING_OFF: "Pause", HOLD: "Hold" };
const CASE_KINDS = {
  PAYMENT_HOLD: "Held payment",
  ALARMING_ANSWER: "Alarming answer",
  REVIEW_REQUEST: "Speed-up request",
  MULE_ALERT: "Mule alert",
};
const CASE_STATUS = { OPEN: "Open", IN_PROGRESS: "In progress", RESOLVED: "Resolved" };
const DECISIONS = {
  release: "Release — client can send now",
  keep: "Keep the pause",
  hold: "Hold the payment",
  fraud_confirmed: "Fraud — reject payment, payee to watchlist",
  honest_confirmed: "Genuine — release",
  mule_confirmed: "Mule account — add to watchlist",
  not_mule: "Not a mule",
};
const DECISIONS_BY_KIND = {
  PAYMENT_HOLD: ["release", "keep", "hold", "fraud_confirmed", "honest_confirmed"],
  ALARMING_ANSWER: ["release", "keep", "hold", "fraud_confirmed", "honest_confirmed"],
  REVIEW_REQUEST: ["release", "keep", "hold"],
  MULE_ALERT: ["mule_confirmed", "not_mule"],
};
const SCAM_TYPES = {
  SAFE_ACCOUNT: "Safe-account scam", INVESTMENT: "Investment scam", ROMANCE: "Romance scam",
  INVOICE: "Invoice change", PURCHASE: "Purchase scam", OTHER: "Other", UNKNOWN: "Unknown",
};
const EVENTS = {
  opened: "Core decision applied",
  answered: "Client answered the questions",
  raised_by_answers: "Answers raised the decision",
  operator_release: "Operator released",
  operator_hold: "Operator put on hold",
  operator_reject: "Operator rejected",
  confirmed: "Client confirmed",
  cancelled: "Client cancelled",
  expired: "Deadline passed",
};
const LOG_ACTIONS = {
  create: "created", assign: "took", resolve: "resolved", takeover: "took over", close: "closed",
  expire_due: "checked deadlines", core_rejected: "core rejected a delivery for",
  unscreened: "let a payment pass without screening",
};
// Core down, guard fail-open (GUARD_FAIL_MODE=open): the payment passes without fraud checks.
const UNSCREENED = {
  banner: "Fraud checks unavailable — payments pass unscreened",
  count: (n) => `${n} passed unscreened since guard start`,
  badge: (n) => `Unscreened: ${n}`,
  list: (n) => `Passed without screening (${n})`,
  empty: "No payments passed without screening.",
  result: "passed without screening",
  outcomePending: "outcome not yet sent to the core",
  outcomeSent: "outcome sent to the core",
  reasons: {
    core_unavailable: "core not answering",
    core_not_ready: "core has no models",
    core_timeout: "core timed out",
  },
  // The client sees an ordinary successful transfer.
  clientTitle: "Transfer approved",
  clientText: "Your transfer is on its way.",
};
const CORE_DOWN_STATES = new Set(["core_unavailable", "core_not_ready", "core_timeout"]);
const ERRORS = {
  core_unavailable: "Payment checks are unavailable right now. Please try again.",
  guard_unavailable: "The bank service isn't answering. Please try again.",
  conflict: "That isn't possible right now.",
  not_found: "Not found.",
  unauthorized: "Access denied.",
  validation: "Some fields look wrong.",
  core_rejected: "The bank couldn't process this request.",
};

const t = (dict, key) => (key == null ? "—" : dict[key] || String(key));
