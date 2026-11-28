// Demo bank UI: client (mobile) and operator (wide) screens.
// The client screen talks to /api/bank/* (guard bank routes) and /bank/* (execution in the bank);
// the operator screen talks to /api/operator/* (guard operator routes). The server picks the keys.
"use strict";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Build DOM without innerHTML: h("div", {class: "x", onclick: fn}, "text", child, [children])
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  const add = (c) => {
    if (c == null || c === false) return;
    if (Array.isArray(c)) c.forEach(add);
    else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  };
  children.forEach(add);
  return el;
}
const $ = (sel) => document.querySelector(sel);

let toastTimer;
function toast(msg, isError) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast" + (isError ? " error" : "");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 4000);
}

class ApiError extends Error {
  constructor(status, body) {
    super((body && ERRORS[body.error]) || `Request failed (${status})`);
    this.status = status;
    this.code = body && body.error;
  }
}

async function call(url, method, body, extraHeaders) {
  const headers = { Accept: "application/json", ...(extraHeaders || {}) };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const r = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  let data = null;
  try { data = await r.json(); } catch { /* empty */ }
  if (!r.ok) throw new ApiError(r.status, data);
  return data;
}
// Client screen: guard bank routes only. Operator screen: guard operator routes only.
const bankApi = (method, path, body, extraHeaders) => call("/api/bank" + path, method, body, extraHeaders);
const opApi = (method, path, body) => call("/api/operator" + path, method, body);

const money = (amount, ccy) =>
  amount == null ? "—" : new Intl.NumberFormat("en-IE", { style: "currency", currency: ccy || "EUR" }).format(amount);
const uid = (p) => p + "_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const fmtTime = (iso) => (iso ? new Date(iso).toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) : "—");
function ago(iso) {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}
function left(iso) {
  const ms = new Date(iso).getTime() - Date.now();
  if (!(ms > 0)) return "00:00";
  const s = Math.floor(ms / 1000);
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  const p = (n) => String(n).padStart(2, "0");
  return hh > 0 ? `${hh}:${p(mm)}:${p(ss)}` : `${p(mm)}:${p(ss)}`;
}
const countdown = (iso, cls, onZero) => h("span", { class: cls, "data-until": iso, "data-zero": onZero || "" }, left(iso));

// One ticker for every countdown on the page.
const zeroHandlers = {};
setInterval(() => {
  document.querySelectorAll("[data-until]").forEach((el) => {
    el.textContent = left(el.dataset.until);
    if (new Date(el.dataset.until).getTime() <= Date.now() && el.dataset.zero && !el.dataset.fired) {
      el.dataset.fired = "1";
      (zeroHandlers[el.dataset.zero] || (() => {}))();
    }
  });
  const c = $("#phone-clock");
  if (c) c.textContent = new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}, 1000);

const FINAL = new Set(["ALLOWED", "CONFIRMED", "CANCELLED", "EXPIRED", "REJECTED"]);

// ---------------------------------------------------------------------------
// Config and view switch
// ---------------------------------------------------------------------------

const app = { fake: false, personas: [], mode: null, operator: "demo.operator", sandbox: false };

// Core mode (SHADOW / LIVE): from guard's /healthz (mode of the last decision) and from payment views.
function setMode(mode) {
  if (mode !== "SHADOW" && mode !== "LIVE") return;
  app.mode = mode;
  const badge = $("#mode-badge");
  badge.textContent = "Core: " + mode;
  badge.className = "badge " + (mode === "SHADOW" ? "badge-amber" : "badge-green");
  badge.hidden = false;
  $("#shadow-banner").hidden = mode !== "SHADOW";
}
async function pollHealth() {
  try {
    const hz = await call("/api/healthz", "GET");
    if (hz && hz.core_mode) setMode(hz.core_mode);
  } catch { /* guard down: keep the last known mode */ }
  setTimeout(pollHealth, 10000);
}

function setView() {
  const view = (location.hash || "#client").slice(1);
  const v = ["client", "operator", "both"].includes(view) ? view : "client";
  $("#layout").className = "layout view-" + v;
  document.querySelectorAll(".switch a").forEach((a) => a.classList.toggle("active", a.dataset.view === v));
  operator.active = v !== "client";
  if (operator.active) operator.refresh();
}

// ---------------------------------------------------------------------------
// Client screen
// ---------------------------------------------------------------------------

const PRESETS = [
  { label: "Rent", persona: "andreas", name: "Elena Georgiou", iban: "CY17 0020 0128 0000 0012 0052 7600", amount: 450,
    ref: "Rent, November", signals: {} },
  { label: "Concert tickets", persona: "student", name: "Ticket Point Ltd", iban: "DE89 3704 0044 0532 0130 00", amount: 850,
    ref: "Tickets x2", signals: { payee_added_in_session: true } },
  { label: "Supplier invoice", persona: "andreas", name: "Kypros Supplies Ltd", iban: "GR16 0110 1250 0000 0001 2300 695",
    amount: 4200, ref: "Invoice 2026-118, new bank details", signals: { payee_added_in_session: true, iban_pasted: true } },
  { label: "Investment", persona: "maria", name: "CoinVault Markets", iban: "LT12 1000 0111 0100 1000", amount: 15000,
    ref: "Deposit to trading account", signals: { payee_added_in_session: true } },
  { label: "“Safe account” call", persona: "maria", name: "Secure Account Services", iban: "LT60 3250 0974 4372 9471",
    amount: 48000, ref: "Move savings to safe account", signals: { payee_added_in_session: true, on_active_call: true, iban_pasted: true } },
];

const client = {
  personaKey: "maria",
  form: { name: "", iban: "", amount: "", ref: "", type: "SEPA_INSTANT", vop: "MATCH",
    signals: { payee_added_in_session: true, on_active_call: false, remote_access_active: false, iban_pasted: false },
    scenario: "" },
  payment: null,
  sent: null,
  answers: {},
  busy: false,
  pollTimer: null,

  persona() { return app.personas.find((p) => p.key === this.personaKey) || app.personas[0]; },

  render() {
    const root = $("#client");
    root.replaceChildren(this.header(), h("div", { class: "app-main" }, this.payment ? this.stateView() : this.formView()));
  },

  header() {
    const p = this.persona();
    return h("div", { class: "app-head" },
      h("div", { class: "hello" }, "Good afternoon"),
      h("h1", {}, p ? p.name : "—"),
      h("div", { class: "balance" },
        h("div", { class: "acc" }, "Current account · " + (p ? p.account_id : "")),
        h("div", { class: "amt" }, "€" + (p ? p.balance : "0.00"))));
  },

  formView() {
    const f = this.form;
    const set = (k) => (e) => { f[k] = e.target.value; };
    const sig = (k, label) => h("label", { class: "check" },
      h("input", { type: "checkbox", checked: f.signals[k], onchange: (e) => { f.signals[k] = e.target.checked; } }), label);
    const presets = h("div", { class: "chips" }, PRESETS.map((pr) =>
      h("button", { class: "chip", type: "button", onclick: () => this.applyPreset(pr) }, pr.label)));
    return h("form", { class: "sheet", onsubmit: (e) => { e.preventDefault(); this.send(); } },
      h("h2", {}, "New transfer"),
      h("div", { class: "label", style: "margin-bottom:6px" }, "Try a scenario"),
      presets,
      h("div", { class: "field" }, h("label", { for: "f-from" }, "From"),
        h("select", { id: "f-from", onchange: (e) => { this.personaKey = e.target.value; this.render(); } },
          app.personas.map((p) => h("option", { value: p.key, selected: p.key === this.personaKey ? "selected" : null },
            `${p.name} (${p.note}) · ${p.account_id}`)))),
      h("div", { class: "field" }, h("label", { for: "f-name" }, "Payee name"),
        h("input", { id: "f-name", required: true, maxlength: 140, value: f.name, oninput: set("name"), autocomplete: "off" })),
      h("div", { class: "field" }, h("label", { for: "f-iban" }, "IBAN"),
        h("input", { id: "f-iban", required: true, maxlength: 42, value: f.iban, oninput: set("iban"), autocomplete: "off",
          placeholder: "CY17 0020 0128 …", pattern: "[A-Za-z]{2}[0-9]{2}[A-Za-z0-9 ]{8,38}" })),
      h("div", { class: "field" }, h("label", { for: "f-amount" }, "Amount, EUR"),
        h("input", { id: "f-amount", class: "amount-input", required: true, type: "number", min: "0.01", step: "0.01",
          value: f.amount, oninput: set("amount"), inputmode: "decimal" })),
      h("div", { class: "field" }, h("label", { for: "f-ref" }, "Reference"),
        h("input", { id: "f-ref", maxlength: 140, value: f.ref, oninput: set("ref") })),
      h("div", { class: "field" }, h("label", { for: "f-type" }, "Speed"),
        h("select", { id: "f-type", onchange: set("type") },
          h("option", { value: "SEPA_INSTANT", selected: f.type === "SEPA_INSTANT" ? "selected" : null }, "Instant (seconds)"),
          h("option", { value: "SEPA_CT", selected: f.type === "SEPA_CT" ? "selected" : null }, "Standard (next business day)"))),
      h("button", { class: "btn", type: "submit", disabled: this.busy }, this.busy ? "Checking…" : "Continue"),
      h("details", { class: "signals" },
        h("summary", {}, "Demo: session signals"),
        h("p", { class: "muted small" }, "What a real banking app would detect on the device."),
        sig("payee_added_in_session", "Payee added just now"),
        sig("on_active_call", "On a phone call"),
        sig("remote_access_active", "Remote access / screen sharing"),
        sig("iban_pasted", "IBAN pasted"),
        h("div", { class: "field", style: "margin-top:8px" }, h("label", { for: "f-vop" }, "Name check (VoP)"),
          h("select", { id: "f-vop", onchange: set("vop") },
            ["MATCH", "CLOSE_MATCH", "NO_MATCH", "NOT_AVAILABLE"].map((v) =>
              h("option", { value: v, selected: f.vop === v ? "selected" : null }, v.replace("_", " ").toLowerCase())))),
        app.fake ? h("div", { class: "field" }, h("label", { for: "f-sc" }, "Fake guard decision"),
          h("select", { id: "f-sc", onchange: set("scenario") },
            h("option", { value: "" }, "Auto (by amount)"),
            ["ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD"].map((a) =>
              h("option", { value: a, selected: f.scenario === a ? "selected" : null }, a)))) : null));
  },

  applyPreset(pr) {
    this.personaKey = pr.persona;
    Object.assign(this.form, { name: pr.name, iban: pr.iban, amount: String(pr.amount), ref: pr.ref });
    this.form.signals = { payee_added_in_session: false, on_active_call: false, remote_access_active: false, iban_pasted: false, ...pr.signals };
    this.render();
  },

  buildRequest() {
    const p = this.persona(), f = this.form, now = new Date();
    return {
      payment_id: uid("demo"),
      customer_id: p.customer_id,
      debtor_account_id: p.account_id,
      amount: Number(f.amount),
      currency: "EUR",
      creditor_iban: f.iban.replace(/\s+/g, "").toUpperCase(),
      creditor_name: f.name.trim(),
      remittance_info: f.ref.trim() || null,
      payment_type: f.type,
      vop_result: f.vop,
      vop_overridden: f.vop === "NO_MATCH" || f.vop === "CLOSE_MATCH",
      channel: "MOBILE",
      device_id: p.device_id,
      session: {
        session_id: uid("ses"),
        login_at: new Date(now.getTime() - 4 * 60000).toISOString(),
        payee_added_in_session: !!f.signals.payee_added_in_session,
        iban_pasted: !!f.signals.iban_pasted,
        on_active_call: !!f.signals.on_active_call,
        remote_access_active: !!f.signals.remote_access_active,
        screen_sharing_active: !!f.signals.remote_access_active,
        session_duration_s: 240,
      },
      requested_at: now.toISOString(),
    };
  },

  async send() {
    const req = this.buildRequest();
    this.busy = true;
    this.render();
    try {
      const headers = app.fake && this.form.scenario ? { "X-Demo-Scenario": this.form.scenario } : undefined;
      const view = await bankApi("POST", "/v1/payments", req, headers);
      this.sent = { amount: req.amount, currency: req.currency, name: req.creditor_name };
      this.answers = {};
      this.setPayment(view);
    } catch (e) {
      toast(e.message, true);
    } finally {
      this.busy = false;
      this.render();
    }
  },

  setPayment(view) {
    this.payment = view;
    if (view && view.mode) setMode(view.mode);
    this.render();
    this.schedulePoll();
  },

  schedulePoll() {
    clearTimeout(this.pollTimer);
    const p = this.payment;
    if (!p) return;
    if (FINAL.has(p.status)) { if (executionPending(p)) this.pollExecution(); return; }
    const id = p.payment_id;
    this.pollTimer = setTimeout(async () => {
      if (!this.payment || this.payment.payment_id !== id) return;
      try {
        const v = await bankApi("GET", "/v1/payments/" + encodeURIComponent(id));
        if (this.payment && this.payment.payment_id === id) {
          const changed = JSON.stringify(v) !== JSON.stringify(this.payment);
          this.payment = v;
          if (changed && !this.busy) this.render();
        }
      } catch (e) { /* keep polling; transient */ }
      this.schedulePoll();
    }, 3000);
  },

  // After guard let the payment pass, the bank executes it: wait for the client's approval in the bank.
  pollExecution() {
    const id = this.payment.payment_id;
    this.pollTimer = setTimeout(async () => {
      if (!this.payment || this.payment.payment_id !== id) return;
      try {
        const ex = await call("/bank/payments/" + encodeURIComponent(id) + "/execution", "GET");
        if (this.payment && this.payment.payment_id === id) {
          const changed = JSON.stringify(ex) !== JSON.stringify(this.payment.execution);
          this.payment = { ...this.payment, execution: ex };
          if (changed && !this.busy) this.render();
        }
      } catch (e) { /* keep polling; transient */ }
      this.schedulePoll();
    }, 3000);
  },

  async act(op) {
    const id = this.payment.payment_id;
    this.busy = true;
    this.render();
    try {
      if (op === "review") {
        const r = await bankApi("POST", `/v1/payments/${encodeURIComponent(id)}/review-request`);
        toast(r.created ? "Request sent to the bank's support queue." : "Your request is already in the support queue.");
        this.payment = r.payment;
      } else if (op === "answers") {
        const qs = (this.payment.show && this.payment.show.questions) || [];
        const missing = qs.filter((q) => !this.answers[q.question_id]);
        if (missing.length) { toast("Please answer every question.", true); return; }
        const at = new Date().toISOString();
        this.payment = await bankApi("POST", `/v1/payments/${encodeURIComponent(id)}/answers`, {
          answers: qs.map((q) => ({ question_id: q.question_id, value: this.answers[q.question_id], answered_at: at })),
        });
      } else {
        this.payment = await bankApi("POST", `/v1/payments/${encodeURIComponent(id)}/${op}`);
      }
    } catch (e) {
      toast(e.message, true);
      if (e.status === 409) this.refreshNow();
    } finally {
      this.busy = false;
      this.render();
      this.schedulePoll();
    }
  },

  async refreshNow() {
    if (!this.payment || this.payment.status === "ALLOWED") return;
    try { this.payment = await bankApi("GET", "/v1/payments/" + encodeURIComponent(this.payment.payment_id)); this.render(); }
    catch { /* ignore */ }
  },

  reset() {
    clearTimeout(this.pollTimer);
    this.payment = null;
    this.sent = null;
    this.render();
  },

  stateView() {
    const p = this.payment, s = p.show || {}, sent = this.sent || {};
    const reasons = (s.reasons || []).map(reasonInfo);
    const reasonList = () => reasons.length
      ? h("ul", { class: "reasons" }, reasons.map((r) => h("li", { title: r.code || "" }, r.text))) : null;
    const summary = h("div", { class: "summary" },
      h("span", { class: "muted" }, "To " + (sent.name || "payee")), h("span", { class: "amt" }, money(sent.amount, sent.currency)));
    const btn = (label, op, cls) => h("button", { class: "btn " + (cls || ""), disabled: this.busy, onclick: () => this.act(op) }, label);
    const newBtn = h("button", { class: "btn btn-ghost", onclick: () => this.reset() }, "New transfer");
    const state = (tone, icon, title, text, ...rest) =>
      h("div", { class: "sheet tone-" + tone },
        h("div", { class: "state" }, h("div", { class: "state-icon" }, icon), h("h2", {}, title), text ? h("p", {}, text) : null),
        ...rest);
    const questions = p.can_answer && (s.questions || []).length ? this.questionsView(s.questions) : null;
    const shadowNote = p.mode === "SHADOW" && p.decision && p.decision !== "ALLOW"
      ? h("div", { class: "note", style: "margin-top:12px" },
          `Shadow mode: the check chose “${t(ACTIONS, p.decision)}”. It was only logged; the transfer was not stopped.`)
      : null;

    switch (p.status) {
      case "ALLOWED":
        return state("green", "✓", "Transfer approved", "Checks passed.", summary,
          shadowNote, executionView(p), h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
      case "CONFIRMED":
        return state("green", "✓", "Transfer confirmed", "You confirmed it.", summary,
          executionView(p), h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
      case "WARNED":
        return state("amber", "!", "Check before you send", "This transfer has signs we often see in scams.",
          reasonList(), summary, h("div", { class: "note", style: "margin-top:12px" },
            "A bank will never ask you to move money to keep it safe."),
          h("div", { class: "stack", style: "margin-top:16px" }, btn("Send anyway", "confirm", "btn-amber"), btn("Cancel transfer", "cancel", "btn-danger")));
      case "AWAITING_ANSWERS":
        return state("amber", "?", "A few quick questions", "Answer honestly. Nobody from the bank will tell you what to pick.",
          reasonList(), summary,
          s.expires_at ? h("p", { class: "muted small", style: "text-align:center;margin-top:10px" },
            "Answer within ", countdown(s.expires_at, "", "client-refresh")) : null,
          questions || h("p", { class: "muted small" }, "No questions available."),
          h("div", { class: "stack", style: "margin-top:16px" },
            questions ? btn("Submit answers", "answers") : null, btn("Cancel transfer", "cancel", "btn-danger")));
      case "COOLING_OFF":
        return state("blue", "⏸", "We paused this transfer", "Scammers rush you. A short pause protects your money.",
          h("div", { class: "state" }, h("div", { class: "muted small" }, "You can confirm in"),
            s.confirm_from ? h("div", { class: "countdown" }, countdown(s.confirm_from, "", "client-refresh")) : h("div", { class: "countdown" }, "—"),
            s.confirm_from ? h("div", { class: "muted small" }, "from " + fmtTime(s.confirm_from)) : null),
          reasonList(), summary, questions,
          p.review_case_id
            ? h("div", { class: "note note-green", style: "margin-top:12px" },
                "Your request is in the support queue. The pause stays until support finishes the check or the timer runs out.")
            : null,
          h("div", { class: "stack", style: "margin-top:16px" },
            questions ? btn("Submit answers", "answers") : null,
            p.can_request_review && !p.review_case_id ? btn("Contact support to speed this up", "review", "btn-ghost") : null,
            btn("Cancel transfer", "cancel", "btn-danger")));
      case "READY_TO_CONFIRM":
        return state("blue", "✓", "You can send it now", "Still sure? Only send money to people you know and trust.",
          reasonList(), summary, questions,
          s.expires_at ? h("p", { class: "muted small", style: "text-align:center;margin-top:10px" },
            "Confirm before " + fmtTime(s.expires_at)) : null,
          h("div", { class: "stack", style: "margin-top:16px" }, btn("Send money", "confirm"), btn("Cancel transfer", "cancel", "btn-danger")));
      case "HOLD":
        return state("red", "⏸", "On hold until the bank checks it",
          "The bank's fraud team will review it. Don't share codes or move money elsewhere while you wait.",
          reasonList(), summary,
          h("div", { class: "stack", style: "margin-top:16px" }, btn("Cancel transfer", "cancel", "btn-danger")));
      case "CANCELLED":
        return state("grey", "✕", "Transfer cancelled", "No money left your account.", summary, h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
      case "EXPIRED":
        return state("grey", "✕", "Transfer expired", "It wasn't confirmed in time, so it was cancelled. No money left your account.",
          summary, h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
      case "REJECTED":
        return state("red", "✕", "Transfer stopped", "The bank stopped this transfer to protect you. No money left your account.",
          summary, h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
      default:
        return state("grey", "?", String(p.status), "", summary, h("div", { class: "stack", style: "margin-top:16px" }, newBtn));
    }
  },

  questionsView(questions) {
    return h("div", {}, questions.map((q) => h("fieldset", { class: "question", style: "border:0;padding:0;margin:14px 0 0" },
      h("legend", { class: "q" }, QUESTIONS[q.question_id] || q.text),
      (q.options || []).map((o) => h("label", { class: "option" },
        h("input", { type: "radio", name: "q_" + q.question_id, value: o, checked: this.answers[q.question_id] === o,
          onchange: () => { this.answers[q.question_id] = o; } }),
        OPTIONS[o] || o)))));
  },
};
zeroHandlers["client-refresh"] = () => client.refreshNow();

// Execution in the bank (demo_bank.bank): shown once guard let the payment pass.
const executionPending = (p) => !!(p && p.execution && (!p.execution.status || p.execution.status === "AWAITING_CONSENT"));
function executionView(p) {
  const ex = p.execution;
  if (!ex) return h("p", { class: "muted small", style: "margin-top:12px" }, "Not sent to the bank from this screen.");
  const box = (cls, ...kids) => h("div", { class: "note " + cls, style: "margin-top:12px" }, ...kids);
  switch (ex.status) {
    case "SIMULATED":
      return box("", ex.text);
    case "AWAITING_CONSENT":
      return box("", h("div", {}, ex.text),
        ex.consent_url ? h("a", { class: "btn", style: "display:block;text-align:center;margin-top:10px;text-decoration:none",
          href: ex.consent_url, target: "_blank", rel: "noopener noreferrer" }, "Approve in the bank") : null,
        h("div", { class: "small muted", style: "margin-top:6px" }, "Opens the bank's page in a new tab. This screen updates by itself."));
    case "EXECUTED":
      return box("note-green", ex.text, ex.bank_reference ? h("div", { class: "small" }, "Bank reference: " + ex.bank_reference) : null);
    case "FAILED": case "NOT_AUTHORISED": case "EXPIRED":
      return box("note-red", ex.text + ". No money left your account.");
    default:
      return box("", "Sending to the bank…");
  }
}

// ---------------------------------------------------------------------------
// Operator screen
// ---------------------------------------------------------------------------

const operator = {
  active: false,
  get name() { return app.operator; },
  filters: { status: "", kind: "", mine: false },
  cases: [], total: 0,
  selectedId: null,
  detail: null, caseLog: [], log: [],
  decision: null, comment: "",
  busy: false, timer: null, lastCard: "", lastList: "",

  async refresh() {
    clearTimeout(this.timer);
    if (!this.active) return;
    try {
      const q = new URLSearchParams({ limit: "100" });
      if (this.filters.status) q.set("status", this.filters.status);
      if (this.filters.kind) q.set("kind", this.filters.kind);
      if (this.filters.mine) q.set("assignee", this.name);
      const [page, log] = await Promise.all([
        opApi("GET", "/v1/cases?" + q),
        opApi("GET", "/v1/operator-log?limit=50"),
      ]);
      this.cases = page.items; this.total = page.total;
      this.log = log.items;
      if (this.selectedId) await this.loadCard(this.selectedId, true);
      this.err = null;
    } catch (e) {
      this.err = e.message;
    }
    this.render();
    this.timer = setTimeout(() => this.refresh(), 4000);
  },

  async loadCard(id, quiet) {
    try {
      const [d, log] = await Promise.all([
        opApi("GET", "/v1/cases/" + encodeURIComponent(id)),
        opApi("GET", "/v1/operator-log?limit=100&case_id=" + encodeURIComponent(id)),
      ]);
      this.detail = d; this.caseLog = log.items;
      if (d.card && d.card.mode) setMode(d.card.mode);
    } catch (e) {
      if (!quiet) toast(e.message, true);
    }
  },

  async select(id) {
    if (this.selectedId !== id) { this.decision = null; this.comment = ""; }
    this.selectedId = id;
    await this.loadCard(id);
    this.render(true);
  },

  async assign() {
    await this.run(() => opApi("POST", `/v1/cases/${encodeURIComponent(this.selectedId)}/assign`, { assignee: this.name }),
      "Case is yours.");
  },

  async resolve() {
    if (!this.decision) { toast("Pick a decision first.", true); return; }
    const body = { decision: this.decision, comment: this.comment.trim() };
    await this.run(async () => {
      const r = await opApi("POST", `/v1/cases/${encodeURIComponent(this.selectedId)}/resolve`, body);
      this.decision = null; this.comment = "";
      const sent = [r.sent && r.sent.label ? "label " + r.sent.label : null, r.sent && r.sent.watchlist ? "watchlist entry" : null]
        .filter(Boolean);
      return sent.length ? "Decision saved. Sent to the core: " + sent.join(", ") + "." : "Decision saved.";
    });
  },

  async run(fn, okMsg) {
    this.busy = true; this.render(true);
    try { const msg = await fn(); toast(typeof msg === "string" ? msg : okMsg); }
    catch (e) { toast(e.message, true); }
    finally { this.busy = false; await this.refresh(); this.render(true); }
  },

  render(force) {
    const root = $("#operator");
    const listKey = JSON.stringify([this.cases, this.log, this.filters, this.selectedId, this.err, this.name]);
    const cardKey = JSON.stringify([this.detail, this.caseLog, this.busy, this.decision]);
    const typing = document.activeElement && root.contains(document.activeElement) &&
      ["TEXTAREA", "INPUT"].includes(document.activeElement.tagName);
    if (!force && listKey === this.lastList && cardKey === this.lastCard) return;
    if (!force && typing) return; // don't wipe what the operator is typing; next tick will catch up
    this.lastList = listKey; this.lastCard = cardKey;
    root.replaceChildren(this.head(), h("div", { class: "console-body" }, this.queue(), this.card()), this.foot());
  },

  head() {
    const sel = (k, opts) => h("select", { onchange: (e) => { this.filters[k] = e.target.value; this.refresh(); } },
      opts.map(([v, l]) => h("option", { value: v, selected: this.filters[k] === v ? "selected" : null }, l)));
    return h("div", { class: "console-head" },
      h("h1", {}, "Fraud operations"),
      h("div", { class: "field" }, h("span", { class: "label" }, "Status"),
        sel("status", [["", "All"], ["OPEN", "Open"], ["IN_PROGRESS", "In progress"], ["RESOLVED", "Resolved"]])),
      h("div", { class: "field" }, h("span", { class: "label" }, "Type"),
        sel("kind", [["", "All"], ...Object.entries(CASE_KINDS)])),
      h("label", { class: "check small" }, h("input", { type: "checkbox", checked: this.filters.mine,
        onchange: (e) => { this.filters.mine = e.target.checked; this.refresh(); } }), "Mine only"),
      h("div", { class: "field", style: "margin-left:auto" }, h("span", { class: "label" }, "Signed in as"),
        h("strong", { title: "Set on the server (DEMO_OPERATOR_NAME)" }, this.name)),
      this.err ? h("span", { class: "badge badge-red" }, this.err) : null);
  },

  queue() {
    if (!this.cases.length) return h("div", { class: "queue" }, h("div", { class: "queue-empty" }, "No cases. Send a risky transfer from the client screen."));
    return h("div", { class: "queue" }, this.cases.map((c) =>
      h("div", { class: "queue-item" + (c.case_id === this.selectedId ? " selected" : "") + (c.status === "RESOLVED" ? " resolved" : ""),
        onclick: () => this.select(c.case_id), role: "button", tabindex: "0",
        onkeydown: (e) => { if (e.key === "Enter") this.select(c.case_id); } },
        h("span", { class: "title" }, t(CASE_KINDS, c.kind)),
        h("span", {}, kindBadge(c)),
        h("span", { class: "meta" }, caseLine(c)),
        h("span", { class: "meta" }, [`P${c.priority}`, t(CASE_STATUS, c.status), c.assignee ? "· " + c.assignee : "", "· " + ago(c.created_at)].join(" ")))));
  },

  card() {
    if (!this.detail || !this.selectedId) return h("div", { class: "card" }, h("div", { class: "card-empty" }, "Pick a case from the queue."));
    const c = this.detail.case, p = this.detail.payment, card = this.detail.card;
    const resolved = c.status === "RESOLVED";
    const kv = (pairs) => h("div", { class: "kv" }, pairs.filter(Boolean).map(([k, v]) => h("div", {}, h("div", { class: "k" }, k), h("div", { class: "v" }, v ?? "—"))));
    const reasons = ((card && card.reasons) || c.reasons || []).map(reasonInfo);
    const maxW = Math.max(0.0001, ...reasons.map((r) => Math.abs(r.weight || 0)));

    const parts = [
      h("div", { class: "card-head" },
        h("div", {}, h("h2", {}, t(CASE_KINDS, c.kind) + " · " + c.case_id), h("div", { class: "muted small" }, caseLine(c))),
        h("div", {}, kindBadge(c), " ", statusBadge(c.status))),
      h("h3", {}, "Case"),
      kv([["Priority", "P" + c.priority], ["Status", t(CASE_STATUS, c.status)], ["Assignee", c.assignee || "nobody"],
        ["Opened", fmtTime(c.created_at)], ["Event time", fmtTime(c.event_time)],
        c.scam_type_guess ? ["Likely scam", t(SCAM_TYPES, c.scam_type_guess)] : null,
        c.risk_score != null ? ["Risk score", c.risk_score.toFixed(2)] : null,
        c.mule_score != null ? ["Mule score", c.mule_score.toFixed(2)] : null]),
    ];
    if (c.subject === "PAYMENT") {
      const payee = card && card.creditor_name
        ? [card.creditor_name, card.creditor_country, card.creditor_iban_masked].filter(Boolean).join(" · ") : null;
      parts.push(h("h3", {}, "Payment"));
      parts.push(kv([
        ["Payment", h("span", { class: "mono" }, c.payment_id)],
        ["Amount", card ? money(card.amount, card.currency) : money(c.amount, c.currency)],
        card ? ["Customer", h("span", { class: "mono" }, card.customer_id)] : null,
        card ? ["Payee", payee] : null,
        p ? ["Status now", statusBadge(p.status)] : null,
        card ? ["Core decision", t(ACTIONS, card.core_decision)] : (c.core_decision ? ["Core decision", t(ACTIONS, c.core_decision)] : null),
        card ? ["Applied", t(ACTIONS, card.applied_action) + (card.mode === "SHADOW" ? " (shadow)" : "")] : null,
        card && card.confirm_from ? ["Can confirm from", fmtTime(card.confirm_from)] : null,
        card && card.expires_at ? ["Deadline", fmtTime(card.expires_at)] : null,
      ]));
      if (card && card.notify_trusted_contact) parts.push(h("p", { class: "note", style: "margin-top:8px" },
        "The core suggests contacting the client's trusted contact. Nobody has been notified automatically."));
    } else {
      parts.push(h("h3", {}, "Account"));
      parts.push(kv([["Account", h("span", { class: "mono" }, c.account_id)], ["Alert", h("span", { class: "mono" }, c.alert_id)],
        ["Recommended", c.recommended_action], ["Linked victim payments", (c.linked_victims || []).length]]));
    }
    parts.push(h("h3", {}, "Why the core flagged it"));
    parts.push(reasons.length ? h("ul", { class: "rlist" }, reasons.map((r) => h("li", {},
      h("div", {}, h("div", {}, r.text), h("div", { class: "code" }, r.code || "")),
      h("div", { class: "bar", title: r.weight != null ? `weight ${r.weight.toFixed(2)}` : "" },
        h("span", { style: `width:${Math.round((Math.abs(r.weight || 0) / maxW) * 100)}%` })))))
      : h("p", { class: "muted" }, "No reasons."));

    if (card) {
      parts.push(h("h3", {}, "Client answers"));
      const qText = (id) => QUESTIONS[id] || ((card.questions || []).find((q) => q.question_id === id) || {}).text || id;
      parts.push((card.answers || []).length
        ? h("ul", { class: "rlist" }, card.answers.map((a) => h("li", { style: "grid-template-columns:1fr auto" },
            h("div", {}, qText(a.question_id)), h("strong", {}, OPTIONS[a.value] || a.value))))
        : h("p", { class: "muted small" }, card.flow_id ? "No answers yet." : "No questions were asked."));
      parts.push(h("h3", {}, "Payment history"));
      parts.push((card.history || []).length
        ? h("ul", { class: "loglist" }, card.history.map((e) => h("li", {},
            h("span", { class: "when" }, fmtTime(e.at)),
            h("span", {}, EVENTS[e.event] || e.event, e.operator ? [" · ", h("strong", {}, e.operator)] : null,
              " → ", statusBadge(e.status)))))
        : h("p", { class: "muted small" }, "Nothing yet."));
    }

    parts.push(h("h3", {}, "Decision"));
    if (resolved) {
      const r = c.resolution || {};
      parts.push(h("div", { class: "note note-green" }, `${t(DECISIONS, r.decision)} — by ${r.operator || "?"}, ${fmtTime(r.at)}`,
        r.comment ? h("div", { class: "small", style: "margin-top:4px" }, "“" + r.comment + "”") : null));
    } else {
      const mine = c.assignee === this.name;
      if (!mine) parts.push(h("div", { style: "margin-bottom:10px" },
        h("button", { class: "btn btn-sm", disabled: this.busy, onclick: () => this.assign() }, c.assignee ? `Take over from ${c.assignee}` : "Take case")));
      parts.push(h("div", { class: "decisions" }, (DECISIONS_BY_KIND[c.kind] || []).map((d) =>
        h("button", { class: "decision" + (this.decision === d ? " active" : ""), type: "button",
          onclick: () => { this.decision = d; this.render(true); } }, t(DECISIONS, d)))));
      if (c.kind === "REVIEW_REQUEST") parts.push(h("p", { class: "muted small" },
        "Call the client first. Scammers coach victims to push support — never release just because they insist."));
      parts.push(h("div", { class: "field" },
        h("textarea", { rows: 3, maxlength: 2000, placeholder: "Comment (what you checked, who you spoke to)",
          oninput: (e) => { this.comment = e.target.value; } }, this.comment)));
      parts.push(h("button", { class: "btn btn-sm", disabled: this.busy || !this.decision, onclick: () => this.resolve() }, "Save decision"));
    }

    parts.push(h("h3", {}, "Case activity"));
    parts.push(logList(this.caseLog, false));
    return h("div", { class: "card" }, parts);
  },

  foot() {
    const d = h("details", { class: "console-foot" }, h("summary", {}, `Operator log (${this.log.length})`), logList(this.log, true));
    if (this.footOpen) d.open = true;
    d.addEventListener("toggle", () => { this.footOpen = d.open; });
    return d;
  },
};

function logList(items, withCase) {
  if (!items || !items.length) return h("p", { class: "muted small" }, "Nothing yet.");
  return h("ul", { class: "loglist" }, items.map((e) => h("li", {},
    h("span", { class: "when" }, fmtTime(e.at)),
    h("span", {}, h("strong", {}, e.operator), " ", LOG_ACTIONS[e.action] || e.action,
      withCase ? [" ", h("span", { class: "mono" }, e.case_id)] : null,
      e.decision ? [": ", t(DECISIONS, e.decision)] : null,
      e.action === "resolve" && e.comment ? h("div", { class: "muted small" }, "“" + e.comment + "”") : null))));
}

function caseLine(c) {
  if (c.kind === "MULE_ALERT") return `Account ${c.account_id || "?"}` + (c.mule_score != null ? ` · mule score ${c.mule_score.toFixed(2)}` : "");
  const bits = [money(c.amount, c.currency)];
  if (c.scam_type_guess && c.scam_type_guess !== "UNKNOWN") bits.push(t(SCAM_TYPES, c.scam_type_guess));
  bits.push(c.payment_id);
  return bits.join(" · ");
}
function kindBadge(c) {
  const cls = { PAYMENT_HOLD: "badge-red", ALARMING_ANSWER: "badge-red", REVIEW_REQUEST: "badge-blue", MULE_ALERT: "badge-amber" }[c.kind] || "";
  return h("span", { class: "badge " + cls }, `P${c.priority}`);
}
function statusBadge(s) {
  const cls = { OPEN: "badge-amber", IN_PROGRESS: "badge-blue", RESOLVED: "badge-green", HOLD: "badge-red",
    CONFIRMED: "badge-green", REJECTED: "badge-red", COOLING_OFF: "badge-blue", READY_TO_CONFIRM: "badge-blue",
    AWAITING_ANSWERS: "badge-amber", WARNED: "badge-amber" }[s] || "";
  return h("span", { class: "badge " + cls }, t(CASE_STATUS, s) !== s ? t(CASE_STATUS, s) : t(STATUS, s));
}

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

(async function start() {
  try {
    const cfg = await (await fetch("/demo/config")).json();
    app.fake = !!cfg.fake;
    app.personas = cfg.personas || [];
    app.operator = cfg.operator || app.operator;
    app.sandbox = !!cfg.bank_sandbox;
  } catch { toast("Can't load demo config.", true); }
  $("#fake-badge").hidden = !app.fake;
  pollHealth();
  client.render();
  window.addEventListener("hashchange", setView);
  setView();
})();
