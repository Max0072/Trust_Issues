// UI texts that come from guard/core as codes (or as core's Russian texts) -> short English.
// Unknown values are shown as they are.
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
  CUSTOMER_ANSWER: "One of your answers matches a scam pattern",
};

// guard sends client reasons as the core's Russian texts (ti.contracts.reasons); map them back to codes.
const REASON_TEXT_RU = [
  [/^Сумма (в .* больше обычной|намного больше обычной|на уровне самых крупных)/, "AMOUNT_X_P95"],
  [/^Мгновенный перевод/, "INSTANT_PAYMENT"],
  [/^Назначение платежа типично/, "SUSPICIOUS_REFERENCE"],
  [/^Необычное для клиента поведение/, "UNUSUAL_BEHAVIOUR"],
  [/^Новый получатель$/, "NEW_PAYEE"],
  [/^Растущие переводы/, "REPEAT_GROWING_PAYEE"],
  [/^Получатель — криптобиржа/, "CRYPTO_OR_EMI_PAYEE"],
  [/^Первый перевод за рубеж/, "FIRST_FOREIGN_TRANSFER"],
  [/^Имя получателя не совпало/, "VOP_MISMATCH_OVERRIDDEN"],
  [/^Этому получателю/, "PAYEE_MANY_SENDERS"],
  [/^Счёт получателя похож на счёт-дроп/, "PAYEE_MULE_SCORE"],
  [/^Клиент в группе повышенного риска/, "VULNERABILITY"],
  [/(Недавно переведены сбережения|со сбережений переведено)/, "SAVINGS_DRAINED"],
  [/^Недавно получен кредит/, "NEW_LOAN"],
  [/(Несколько переводов новым получателям|перевода новым получателям за сутки)/, "SPLIT_PAYMENTS"],
  [/^Перевод с нового устройства/, "NEW_DEVICE_24H"],
  [/^Перевод во время телефонного звонка/, "ON_ACTIVE_CALL"],
  [/^Активен удалённый доступ/, "REMOTE_ACCESS"],
  [/^Лимит переводов недавно поднят/, "LIMIT_RAISED"],
  [/^Высокая оценка фрод-системы/, "BANK_FRAUD_SCORE"],
  [/^Счёт отправителя похож/, "SENDER_MULE_SCORE"],
  [/новых отправителей за 48 часов/, "MANY_NEW_SENDERS_48H"],
  [/(Деньги быстро уходят|входящих ушло дальше)/, "PASSTHROUGH_FLOW"],
  [/^Входящие похожи на переводы жертв/, "VICTIM_INFLOWS"],
  [/^(Новый или долго не активный счёт|Счёт открыт)/, "NEW_ACCOUNT"],
  [/^На счёт уже поступали жалобы/, "REPORTED_FRAUD"],
  [/^Оборот не соответствует/, "TURNOVER_KYC_MISMATCH"],
  [/^Устройство используется несколькими/, "SHARED_DEVICE"],
  [/^Счёт связан с известными дропами/, "MULE_NETWORK"],
  [/^Недавно сменились контакты/, "ACCOUNT_TAKEOVER"],
  [/^Получатель в списке подтверждённых дропов/, "PAYEE_ON_WATCHLIST"],
  [/^Тревожный ответ клиента/, "CUSTOMER_ANSWER"],
];

// Reason may be a code, the core's text, or {code, text}. Returns {code, text}.
function reasonInfo(r) {
  if (r && typeof r === "object") {
    const code = r.code || reasonCode(r.text);
    return { code, text: REASONS[code] || r.text || String(code), weight: r.weight };
  }
  const s = String(r ?? "");
  const code = REASONS[s] ? s : reasonCode(s);
  return { code, text: code ? REASONS[code] : s };
}
function reasonCode(text) {
  if (!text) return null;
  for (const [re, code] of REASON_TEXT_RU) if (re.test(text)) return code;
  return null;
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
  fraud_confirmed: "Fraud — reject payment",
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
const LOG_ACTIONS = { create: "created", assign: "took", resolve: "resolved" };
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
