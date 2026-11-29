// UI texts that come from guard/core as codes -> short English. Unknown codes fall back to the
// text guard sent (or the code itself).
"use strict";

const REASONS = {
  AMOUNT_X_P95: "Larger than your usual payments",
  INSTANT_PAYMENT: "Instant transfer: money leaves in seconds",
  SUSPICIOUS_REFERENCE: "The payment reference needs a closer look",
  UNUSUAL_BEHAVIOUR: "Different from how you usually pay",
  NEW_PAYEE: "First payment to this recipient",
  REPEAT_GROWING_PAYEE: "Payments to this recipient have been increasing",
  CRYPTO_OR_EMI_PAYEE: "Recipient is a crypto or e-money platform",
  FIRST_FOREIGN_TRANSFER: "Your first international transfer",
  VOP_MISMATCH_OVERRIDDEN: "Recipient name doesn't match the account",
  PAYEE_MANY_SENDERS: "This account has recently been paid by many different people",
  PAYEE_MULE_SCORE: "The receiving account shows unusual activity",
  VULNERABILITY: "Additional protection is active on your account",
  SAVINGS_DRAINED: "Savings were moved recently",
  NEW_LOAN: "A loan or overdraft was opened recently",
  SPLIT_PAYMENTS: "Payments to several new recipients today",
  NEW_DEVICE_24H: "Sent from a new device",
  ON_ACTIVE_CALL: "You're on a call while making this payment",
  REMOTE_ACCESS: "Screen sharing or remote access is active",
  LIMIT_RAISED: "Your transfer limit was increased recently",
  BANK_FRAUD_SCORE: "Flagged by the bank's security checks",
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
  PAYEE_ON_WATCHLIST: "The receiving account has been reported to us",
  SUPPLIER_IBAN_CHANGED: "This supplier's bank details have changed",
  CUSTOMER_ANSWER: "Your answers suggest this payment needs a review",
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
// Operator toolbar: the two quiet buttons that open the side drawer.
const OP_UI = { activity: "Activity", activityTitle: "Operator activity", unscreened: "Unscreened" };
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
  // guard's outcome_not_sent values (NOT_SENT_* in guard/api/app.py); anything else is shown as is
  notSent: {
    "not sent: core never saw this payment": "not sent — core never saw this payment",
    "not sent: core has no decision for this payment": "not sent — core has no decision for this payment",
  },
  reasons: {
    core_unavailable: "core not answering",
    core_not_ready: "core has no models",
    core_timeout: "core timed out",
  },
  // The client sees an ordinary successful transfer.
  clientTitle: "Transfer approved",
  clientText: "Your transfer is on its way.",
};
// Demo controls (presenter only, outside the phone).
const DEMO = {
  title: "Demo controls",
  titleShort: "Demo",
  more: "More tools",
  moreHint: "all customers, payee, profile, log, advanced",
  reset: {
    button: "Reset history",
    short: "Reset",
    confirm: "Reset all demo history? Decisions, cases and watchlist will be cleared.",
    ok: "Reset", cancel: "Cancel", done: "History cleared",
    playing: "Not available while the demo plays",
  },
  scenarios: "Scenarios",
  scenariosHint: "Filled from this customer's history",
  // what a scenario makes suspicious, from the signals it sets (the payee is known or new from the customer's data)
  flags: {
    on_active_call: "on a phone call",
    remote_access_active: "screen shared",
    iban_pasted: "IBAN pasted",
  },
  known: (n) => `Known payee · paid ${n} time${n === 1 ? "" : "s"}`,
  knownShort: "Known payee",
  newPayee: "New payee",
  newPayeeLong: "New payee · never paid by this customer",
  payeeLine: "Payee in the form",
  noPayee: "No IBAN in the form yet",
  idle: "Pick a scenario or fill the form, then Continue on the phone",
  search: "Search by name, occupation, retail / SME",
  pinned: "Pinned",
  allCustomers: "All customers",
  ofTotal: (n) => `${n} in the bank`,
  segment: (s) => ({ RETAIL: "Retail", SME: "SME" }[s] || s || ""),
  payeesN: (n) => `${n} payee${n === 1 ? "" : "s"}`,
  // "who is this": the selected customer as a payer, from the bank's data
  who: {
    title: "Customer profile",
    usual: "Usual amount",
    perMonth: "Payments",
    perMonthVal: (m, n) => `${m} a month (${n} in history)`,
    payments: "Payments",
    channel: "Pays via",
    none: "No payments in the bank's data",
  },
  channels: { MOBILE: "Mobile app", WEB: "Web", BRANCH: "Branch", API: "API", ATM: "ATM", PHONE: "Phone" },
  platforms: { IOS: "iPhone", ANDROID: "Android", WEB: "Browser" },
  np: {
    title: "New random payee", foldHint: "pick a country",
    country: "Country",
    kind: "Payee type",
    kinds: { person: "Person", company: "Company", crypto: "Crypto / EMI" },
    generate: "Generate",
    done: (name, it) => `New payee: ${name}` + (it && it !== "BANK" ? ` (${it})` : ""),
  },
  countries: { CY: "Cyprus", LT: "Lithuania", GR: "Greece", DE: "Germany", GB: "United Kingdom", MT: "Malta",
    EE: "Estonia", BG: "Bulgaria" },
  feed: { title: "This session", hint: "every attempt, newest first", clear: "Clear" },
  shown: (n, total) => `${n} of ${total} — search to find others`,
  noCustomers: "No customers match",
  noBalance: "Balance unknown",
  noAccount: "This customer has no account in the bank's data",
  payments: (n) => (n ? `paid ${n}×` : "saved, never paid"),
  sync: {
    loaded: (n, at) => `Service loaded ${n} customers · ${at}`,
    never: "Service has not connected yet",
    off: "Export to the service is off (DEMO_EXPORT_KEY not set)",
    skipped: "Fake guard: no service, sync skipped",
  },
  pausedFor: (d) => `Paused for ${d}`,
  // the core's decision in plain words; the raw code is in the unfolded details
  core: (code) => "core: " + ({ ALLOW: "Allow", WARN: "Warning", CHALLENGE: "Questions", COOLING_OFF: "Pause",
    HOLD: "Hold for review" }[code] || code),
  coreUnscreened: "core unavailable — passed unscreened",
  details: { decision: "Core decision", screening: "Screening", bank: "Bank" },
  shadowNote: " (shadow: logged only)",
  advanced: "Advanced",
  advancedHint: "signals, name check",
  customer: "Customer",
  signals: "Device signals",
  signalNames: {
    payee_added_in_session: "Payee added just now",
    on_active_call: "On a phone call",
    remote_access_active: "Remote access / screen sharing",
    iban_pasted: "IBAN pasted",
  },
  autoHint: "“Payee added just now” follows the payee: on for one this customer has never paid. Switch it by hand to override.",
  vop: "Name check (VoP)",
  vopHint: "Verification of Payee: does the payee name match the IBAN owner?",
  vopOptions: [["MATCH", "Match"], ["CLOSE_MATCH", "Close"], ["NO_MATCH", "No match"], ["NOT_AVAILABLE", "N/A"]],
  fake: "Force the decision (fake guard)",
  fakeOptions: [["", "Auto"], ["ALLOW", "Allow"], ["WARN", "Warn"], ["CHALLENGE", "Ask"], ["COOLING_OFF", "Pause"], ["HOLD", "Hold"],
    ["CORE_DOWN", "Core down"]],
  clear: "Clear the form",
  // "▶ Play demo": the story played by the app itself on the live stand (presenter's captions, plain words allowed)
  play: {
    title: "Play demo",
    start: "▶ Play demo",
    stop: "■ Stop",
    stopping: "Stopping…",
    startHint: "Play the whole story on the live stand: real requests, with pauses to read each screen",
    stopHint: "Stop after the request in flight",
    pause: "❚❚ Pause",
    resume: "▶ Resume",
    pauseHint: "Hold the walkthrough before its next action (Space)",
    paused: "Paused",
    speedHint: "Playback speed: 0.5× doubles every pause in the walkthrough",
    introTitle: "Live demo — 5 steps, about a minute",
    intro: "A usual payment, a scam call, the operator's decision, and how it protects the next customer.",
    dismiss: "Hide",
    step: (n, total, title) => `Step ${n} of ${total} — ${title}`,
    t1: "Usual payment",
    s1: "A usual payment to a payee the customer knows goes through without friction.",
    t2: "“Safe account” call",
    s2: "A large transfer to a brand-new payee during a phone call: the service pauses it, and no money leaves.",
    t3: "Questions",
    s3: "The customer answers as a caller posing as the bank told them to: the payment goes to the fraud team.",
    s3held: "No questions needed: the service sent the payment straight to the fraud team.",
    s3none: "The service asked no questions this time.",
    t4: "Operator decision",
    s4: "The operator confirms fraud: the payment is rejected and the payee's account goes on the watchlist.",
    t5: "Another customer",
    s5: "Network effect: another customer pays the same account, with nothing unusual about the payment, and is protected at once.",
    s5fake: "The fake guard keeps no watchlist: on the live service the second customer would be stopped here.",
    doneTitle: "Demo complete",
    done: "One pause, one operator decision — and every customer of the bank is now protected from this account.",
    doneFake: "One pause and one operator decision stopped the scam; the watchlist step needs the live service.",
    stoppedTitle: "Demo stopped",
    stopped: "Stopped by the presenter. Everything stays as it is on the screens.",
    errorTitle: "Demo stopped",
    comment: "Played demo: client was on a call with someone posing as the bank.",
    loading: "Loading the customer",
    newPayee: "New payee",
    findCase: "Finding the case",
    take: "Take case",
    save: "Save decision",
    busy: "Wait for the current request to finish, then press Play again.",
    timeout: (s) => `no result within ${s} s`,
    failed: (what, msg) => `${what} failed: ${msg}`,
    noDecision: "the service returned no decision (see the message on the screen)",
    seeToast: "see the message on the screen",
    needPinned: "The story needs two pinned customers (DEMO_PINNED_CUSTOMERS).",
    noCustomer: (id) => `Can't load the customer ${id}.`,
    noTemplate: (label, who, why) => `The “${label}” scenario isn't available for ${who}` + (why ? `: ${why}` : "."),
    formNotReady: (who) => `The form for ${who} isn't ready to send (payee, amount or balance).`,
    usualStopped: (s) => `The usual payment was not approved (${s}) — check the service mode and thresholds.`,
    letThrough: "The service let this payment through — the demo story needs a pause here; check the service mode and thresholds.",
    notHeld: (s) => `The payment is not held for review (${s}), so the operator has no case — the story stops here.`,
    secondPassed: "The second customer's payment went through — the payee is not on the watchlist; check that the operator's decision reached the service.",
    notWatchlist: (s) => `The second payment was stopped (${s}), but not by the watchlist — check that the operator's decision reached the service.`,
  },
};
const CORE_DOWN_STATES =new Set(["core_unavailable", "core_not_ready", "core_timeout"]);
const ERRORS = {
  core_unavailable: "Payment checks are unavailable right now. Please try again.",
  cannot_generate: "No data to make a payee of this kind for this country.",
  guard_unavailable: "The bank service isn't answering. Please try again.",
  conflict: "That isn't possible right now.",
  not_found: "Not found.",
  unauthorized: "Access denied.",
  validation: "Some fields look wrong.",
  core_rejected: "The bank couldn't process this request.",
};

const t = (dict, key) => (key == null ? "—" : dict[key] || String(key));
