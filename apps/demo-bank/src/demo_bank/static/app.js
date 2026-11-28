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

const FINAL = new Set(["ALLOWED", "PASSED_UNSCREENED", "CONFIRMED", "CANCELLED", "EXPIRED", "REJECTED"]);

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
  document.querySelectorAll(".switch a").forEach((a) => {
    a.classList.toggle("active", a.dataset.view === v);
    a.setAttribute("aria-selected", a.dataset.view === v ? "true" : "false");
  });
  operator.active = v !== "client";
  if (operator.active) operator.refresh();
  fitPhone();
}

// Layout only: the phone is a device of fixed proportions (390 px screen, up to 844 px tall) that always fits
// the window. On low windows it gets a bit shorter (down to 720 px), then the whole device is zoomed out.
// The demo controls stand beside the phone when there is room (client view), otherwise they fold into a strip
// above it (side by side, narrow windows, phones).
const DEMO_W = 320, DEMO_GAP = 32;
function fitPhone() {
  const pane = $("#client-pane"), phone = pane && pane.querySelector(".phone");
  if (!phone) return;
  const root = document.documentElement.style;
  const mobile = window.matchMedia("(max-width: 480px)").matches;
  const sideBySide = $("#layout").classList.contains("view-both") && !window.matchMedia("(max-width: 960px)").matches;
  const BEZEL = 20, W = 390 + BEZEL, MAX_H = 844 + BEZEL, MIN_H = 720 + BEZEL;
  const compact = mobile || sideBySide || pane.clientWidth < W + DEMO_GAP + DEMO_W + 32;
  if (pane.classList.contains("demo-compact") !== compact) { pane.classList.toggle("demo-compact", compact); demo.render(); }
  if (!pane.clientHeight || mobile) {
    phone.style.removeProperty("--phone-h"); phone.style.zoom = ""; root.removeProperty("--phone-col");
    return;
  }
  const strip = compact ? $("#demo").offsetHeight + 12 : 0;
  const availH = pane.clientHeight - strip;
  const availW = sideBySide ? Infinity : pane.clientWidth - (compact ? 0 : DEMO_W + DEMO_GAP);
  const height = Math.max(MIN_H, Math.min(MAX_H, availH));
  const s = Math.min(1, availH / height, availW / W);
  phone.style.setProperty("--phone-h", height + "px");
  phone.style.zoom = s < 1 ? s.toFixed(4) : "";
  root.setProperty("--phone-col", Math.ceil(W * s) + "px");
}

// ---------------------------------------------------------------------------
// Client screen
// ---------------------------------------------------------------------------

// Payees, accounts and devices are the ones in the demo dataset (datalab/data/upload/demo-personas, SERVING history
// in the core; control cases in its control_cases.json). "Rent": Elena Georgiou, whom Andreas has paid 8 times
// (andreas_rent_known_payee); "Usual supplier": the supplier Andreas pays regularly (andreas_usual_supplier);
// "Supplier invoice": the same supplier with new bank details (andreas_new_iban); "“Safe account” call": Maria moves
// 48 000 from her current account to Alex's account during a call (maria_safe_account).
// "fake" is what the fake guard (DEMO_FAKE=1) answers for the scenario: the outcome the core is expected to give.
const PRESETS = [
  { key: "rent", label: "Rent", persona: "andreas", name: "Elena Georgiou", iban: "CY42 0050 0000 0000 9084 7001 1223",
    amount: 450, ref: "Rent, December", type: "SEPA_CT", vop: "MATCH", signals: {}, fake: "ALLOW" },
  { key: "supplier", label: "Usual supplier", persona: "andreas", name: "Kition Olive Supplies Ltd",
    iban: "CY10 0050 0000 0000 9084 5362 4619", amount: 12000, ref: "INV 51207", type: "SEPA_CT", vop: "MATCH",
    signals: {}, fake: "ALLOW" },
  { key: "invoice", label: "Supplier invoice", persona: "andreas", name: "Kition Olive Supplies Ltd",
    iban: "CY03 0180 0000 0000 8582 7071 5695", amount: 12000, ref: "INV 51208, new bank details", type: "SEPA_CT",
    vop: "CLOSE_MATCH", signals: { payee_added_in_session: true, iban_pasted: true }, fake: "CHALLENGE" },
  { key: "tickets", label: "Concert tickets", persona: "alex", name: "Ticket Point Ltd", iban: "CY13 0090 0000 0000 3884 7002 2334",
    amount: 850, ref: "Tickets x2", vop: "MATCH", signals: { payee_added_in_session: true }, fake: "WARN" },
  { key: "investment", label: "Investment", persona: "maria", name: "CoinVault Markets", iban: "LT92 3910 0470 0334 4556",
    amount: 15000, ref: "Deposit to trading account", vop: "MATCH", signals: { payee_added_in_session: true }, fake: "COOLING_OFF" },
  { key: "safe_account", label: "“Safe account” call", persona: "maria", name: "Alex Ioannou", iban: "CY82 0020 0000 0000 7700 0000 0005",
    amount: 48000, ref: "", type: "INTERNAL", vop: "MATCH",
    signals: { payee_added_in_session: true, on_active_call: true, iban_pasted: true }, fake: "HOLD" },
];
const presetByKey = (k) => PRESETS.find((pr) => pr.key === k) || PRESETS[0];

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
    const keepScroll = root.querySelector(".screen-scroll");
    const top = keepScroll ? keepScroll.scrollTop : 0;
    const view = this.payment ? this.stateView() : this.error ? this.errorView() : this.formView();
    root.replaceChildren(this.header(), view);
    // the same screen re-rendered (busy, poll): keep where the user was in it
    const sc = root.querySelector(".screen-scroll");
    if (sc && keepScroll && this.lastScreen === this.screenKey()) sc.scrollTop = top;
    this.lastScreen = this.screenKey();
    demo.render();
  },
  screenKey() { return this.payment ? this.payment.payment_id + ":" + this.payment.status : this.error ? "error" : "form"; },

  // What the customer sees: a greeting, their name and the balance. No account or customer ids.
  header() {
    const p = this.persona(), hr = new Date().getHours();
    const hello = hr < 5 ? "Good evening" : hr < 12 ? "Good morning" : hr < 18 ? "Good afternoon" : "Good evening";
    return h("div", { class: "app-head" },
      h("div", { class: "who" },
        h("div", { class: "avatar", "aria-hidden": "true" }, p ? p.name.slice(0, 1) : "·"),
        h("div", { class: "who-text" }, h("div", { class: "hello" }, hello), h("h1", {}, p ? p.name : "—"))),
      h("div", { class: "balance", "aria-label": "Balance" }, "€" + (p ? p.balance : "0.00")));
  },

  // The bank's own check, before any fraud screening: a payment above the balance never leaves the form.
  overBalance() {
    const p = this.persona();
    return !!p && Number(this.form.amount) > Number(String(p.balance).replace(/,/g, ""));
  },
  formReady() {
    const f = this.form;
    return !!(f.name.trim() && f.iban.replace(/\s+/g, "").length >= 15 && Number(f.amount) > 0 && !this.overBalance());
  },
  amountHint() {
    const p = this.persona(), bal = "€" + (p ? p.balance : "0.00");
    return this.overBalance() ? "Not enough money — " + bal + " available" : bal + " available";
  },
  syncContinue() {
    const b = $("#client .screen-actions .btn");
    if (b && !this.busy) b.disabled = !this.formReady();
    const hint = $("#client .amount-hint");
    if (hint) { hint.textContent = this.amountHint(); hint.classList.toggle("over", this.overBalance()); }
  },

  formView() {
    const f = this.form, p = this.persona();
    const set = (k) => (e) => { f[k] = e.target.value; this.syncContinue(); };
    // One list of rows (label left, value right, hairline between), the amount as the centre of the screen.
    const row = (id, label, input) => h("label", { class: "row", for: id }, h("span", { class: "row-label" }, label), input);
    // A transfer to another Demo Bank account (INTERNAL) has no speed to pick: it is shown as what it is.
    const SPEEDS = [["SEPA_INSTANT", "Instant", "Arrives in seconds"], ["SEPA_CT", "Standard", "Arrives next business day"]];
    const internal = f.type === "INTERNAL";
    const cur = SPEEDS.find(([v]) => v === f.type) || SPEEDS[0];
    return h("form", { class: "screen", novalidate: true, onsubmit: (e) => { e.preventDefault(); if (this.formReady()) this.send(); } },
      h("div", { class: "screen-scroll form-scroll" },
        h("h2", { class: "screen-title" }, "New transfer"),
        h("div", { class: "rows" },
          h("div", { class: "row account" },
            h("span", { class: "row-label" }, "From"),
            h("span", { class: "account-line" },
              h("span", { class: "account-name" }, p ? p.account_name || "Current account" : "—"),
              p && p.iban_last4 ? h("span", { class: "account-iban" }, "•••• " + p.iban_last4) : null)),
          row("f-name", "To", h("input", { id: "f-name", required: true, maxlength: 140, value: f.name, oninput: set("name"),
            autocomplete: "off", placeholder: "Payee name" })),
          row("f-iban", "IBAN", h("input", { id: "f-iban", class: "iban", required: true, maxlength: 42, value: formatIban(f.iban),
            autocomplete: "off", autocapitalize: "characters", spellcheck: "false", placeholder: "CY17 0020 0128 …",
            oninput: (e) => { reformat(e.target, formatIban, /[A-Za-z0-9]/); f.iban = e.target.value; this.syncContinue(); } }))),
        h("label", { class: "amount", for: "f-amount" },
          h("span", { class: "sr-only" }, "Amount in euro"),
          h("span", { class: "amount-line" },
            h("span", { class: "cur", "aria-hidden": "true" }, "€"),
            h("input", { id: "f-amount", required: true, inputmode: "decimal", autocomplete: "off", placeholder: "0",
              value: formatAmount(f.amount),
              oninput: (e) => { reformat(e.target, formatAmount, /[0-9.]/); f.amount = e.target.value.replace(/,/g, ""); this.syncContinue(); } })),
          h("span", { class: "amount-hint" + (this.overBalance() ? " over" : ""), "aria-live": "polite" }, this.amountHint())),
        h("div", { class: "rows" },
          row("f-ref", "Reference", h("input", { id: "f-ref", maxlength: 140, value: f.ref, oninput: set("ref"),
            placeholder: "Optional" }))),
        internal
          ? h("div", { class: "seg seg-fixed" }, h("span", { class: "seg-btn", "aria-current": "true" }, "Demo Bank transfer"))
          : h("div", { class: "seg", role: "radiogroup", "aria-label": "Speed" },
            SPEEDS.map(([v, title]) => h("button", { type: "button", class: "seg-btn", role: "radio",
              "aria-checked": f.type === v ? "true" : "false", onclick: () => { f.type = v; this.render(); } }, title))),
        h("p", { class: "seg-note" }, internal ? "Between Demo Bank accounts — arrives instantly" : cur[2])),
      h("div", { class: "screen-actions" },
        h("button", { class: "btn", type: "submit", disabled: this.busy || !this.formReady() }, this.busy ? "Checking…" : "Continue")));
  },

  errorView() {
    const f = this.form;
    return screenView("red", "!", "Service unavailable", this.error, [
      h("div", { class: "summary" }, h("span", { class: "muted" }, "To " + (f.name || "payee")),
        h("span", { class: "amt" }, money(Number(f.amount) || null, "EUR"))),
    ], [
      h("button", { class: "btn", disabled: this.busy, onclick: () => { this.error = null; this.send(); } }, "Try again"),
      h("button", { class: "btn btn-ghost", onclick: () => { this.error = null; this.render(); } }, "Back"),
    ]);
  },

  // Demo controls (outside the phone) drive these: they bring the phone back to the transfer form.
  backToForm() {
    clearTimeout(this.pollTimer);
    this.error = null; this.payment = null; this.sent = null;
  },
  setPersona(key) {
    if (key !== this.personaKey) this.preset = null;
    this.personaKey = key;
    this.backToForm();
    this.render();
  },
  applyPreset(pr) {
    this.preset = pr.label;
    this.personaKey = pr.persona;
    this.backToForm();
    Object.assign(this.form, { name: pr.name, iban: pr.iban, amount: String(pr.amount), ref: pr.ref, type: pr.type || "SEPA_INSTANT",
      vop: pr.vop || "MATCH", scenario: app.fake ? pr.fake || "" : "" });
    this.form.signals = { payee_added_in_session: false, on_active_call: false, remote_access_active: false, iban_pasted: false, ...pr.signals };
    this.render();
  },
  clearForm() {
    this.preset = null;
    this.backToForm();
    Object.assign(this.form, { name: "", iban: "", amount: "", ref: "", type: "SEPA_INSTANT", vop: "MATCH", scenario: "" });
    this.form.signals = { payee_added_in_session: true, on_active_call: false, remote_access_active: false, iban_pasted: false };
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
      // service down (5xx, no answer): a full error screen; anything else (validation, 409): a toast
      if (!(e instanceof ApiError)) this.error = ERRORS.guard_unavailable;
      else if (e.status >= 500) this.error = e.message;
      else toast(e.message, true);
    } finally {
      this.busy = false;
      this.render();
    }
  },

  setPayment(view) {
    this.error = null;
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
    if (!this.payment || this.payment.status === "ALLOWED" || this.payment.status === "PASSED_UNSCREENED") return;
    try { this.payment = await bankApi("GET", "/v1/payments/" + encodeURIComponent(this.payment.payment_id)); this.render(); }
    catch { /* ignore */ }
  },

  reset() {
    clearTimeout(this.pollTimer);
    this.error = null;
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
    const newBtn = h("button", { class: "btn", onclick: () => this.reset() }, "New transfer");
    const state = (tone, icon, title, text, body, actions) => screenView(tone, icon, title, text, body, actions);
    const questions = p.can_answer && (s.questions || []).length ? this.questionsView(s.questions) : null;

    switch (p.status) {
      case "ALLOWED":
        return state("green", "✓", "Transfer approved", "Checks passed.", [summary, executionView(p)], [newBtn]);
      case "PASSED_UNSCREENED": // the core is down and guard let it pass: an ordinary success for the client
        return state("green", "✓", UNSCREENED.clientTitle, UNSCREENED.clientText, [summary, executionView(p)], [newBtn]);
      case "CONFIRMED":
        return state("green", "✓", "Transfer confirmed", "You confirmed it.", [summary, executionView(p)], [newBtn]);
      case "WARNED":
        return state("amber", "!", "Check before you send", "This transfer has signs we often see in scams.",
          [reasonList(), summary, h("div", { class: "note" }, "A bank will never ask you to move money to keep it safe.")],
          [btn("Send anyway", "confirm", "btn-amber"), btn("Cancel transfer", "cancel", "btn-danger")]);
      case "AWAITING_ANSWERS":
        return state("amber", "?", "A few quick questions", "Answer honestly. Nobody from the bank will tell you what to pick.",
          [reasonList(), summary,
            s.expires_at ? h("p", { class: "hint" }, "Answer within ", countdown(s.expires_at, "", "client-refresh")) : null,
            questions || h("p", { class: "hint" }, "No questions available.")],
          [questions ? btn("Submit answers", "answers") : null, btn("Cancel transfer", "cancel", "btn-danger")]);
      case "COOLING_OFF":
        return state("blue", "⏸", "We paused this transfer", "Scammers rush you. A short pause protects your money.",
          [h("div", { class: "timer" }, h("div", { class: "muted small" }, "You can confirm in"),
            s.confirm_from ? h("div", { class: "countdown" }, countdown(s.confirm_from, "", "client-refresh")) : h("div", { class: "countdown" }, "—"),
            s.confirm_from ? h("div", { class: "muted small" }, "from " + fmtTime(s.confirm_from)) : null),
          reasonList(), summary, questions,
          p.review_case_id
            ? h("div", { class: "note note-green" },
                "Your request is in the support queue. The pause stays until support finishes the check or the timer runs out.")
            : null],
          [questions ? btn("Submit answers", "answers") : null,
            p.can_request_review && !p.review_case_id ? btn("Contact support to speed this up", "review", "btn-ghost") : null,
            btn("Cancel transfer", "cancel", "btn-danger")]);
      case "READY_TO_CONFIRM":
        return state("blue", "✓", "You can send it now", "Still sure? Only send money to people you know and trust.",
          [reasonList(), summary, questions,
            s.expires_at ? h("p", { class: "hint" }, "Confirm before " + fmtTime(s.expires_at)) : null],
          [btn("Send money", "confirm"), btn("Cancel transfer", "cancel", "btn-danger")]);
      case "HOLD":
        return state("red", "⏸", "On hold until the bank checks it",
          "The bank's fraud team will review it. Don't share codes or move money elsewhere while you wait.",
          [reasonList(), summary], [btn("Cancel transfer", "cancel", "btn-danger")]);
      case "CANCELLED":
        return state("grey", "✕", "Transfer cancelled", "No money left your account.", [summary], [newBtn]);
      case "EXPIRED":
        return state("grey", "✕", "Transfer expired", "It wasn't confirmed in time, so it was cancelled. No money left your account.",
          [summary], [newBtn]);
      case "REJECTED":
        return state("red", "✕", "Transfer stopped", "The bank stopped this transfer to protect you. No money left your account.",
          [summary], [newBtn]);
      default:
        return state("grey", "?", String(p.status), "", [summary], [newBtn]);
    }
  },

  questionsView(questions) {
    return h("div", {}, questions.map((q) => h("fieldset", { class: "question" },
      h("legend", { class: "q" }, QUESTIONS[q.question_id] || q.text),
      (q.options || []).map((o) => h("label", { class: "option" },
        h("input", { type: "radio", name: "q_" + q.question_id, value: o, checked: this.answers[q.question_id] === o,
          onchange: () => { this.answers[q.question_id] = o; } }),
        OPTIONS[o] || o)))));
  },
};
zeroHandlers["client-refresh"] = () => client.refreshNow();

// One layout for every client screen after "Continue": state icon, title, text, then the body (reasons, amount
// and payee, notes, questions) scrolling inside the phone, and the actions pinned to the bottom of the screen.
function screenView(tone, icon, title, text, body, actions) {
  const acts = (actions || []).filter(Boolean);
  return h("div", { class: "screen tone-" + tone },
    h("div", { class: "screen-scroll" },
      h("div", { class: "state", role: "status" },
        h("div", { class: "state-icon", "aria-hidden": "true" }, icon), h("h2", {}, title), text ? h("p", {}, text) : null),
      body),
    acts.length ? h("div", { class: "screen-actions" }, acts) : null);
}

// Execution in the bank (demo_bank.bank): shown once guard let the payment pass. The customer sees plain words;
// how it was executed (simulated or the bank sandbox) is shown on the demo controls.
const executionPending = (p) => !!(p && p.execution && (!p.execution.status || p.execution.status === "AWAITING_CONSENT"));
function executionView(p) {
  const ex = p.execution;
  if (!ex) return null;
  const box = (cls, ...kids) => h("div", { class: "note " + cls }, ...kids);
  switch (ex.status) {
    case "SIMULATED":
      return box("note-green", "Money sent. It will arrive shortly.");
    case "AWAITING_CONSENT":
      return box("", h("div", {}, ex.text),
        ex.consent_url ? h("a", { class: "btn", style: "margin-top:12px",
          href: ex.consent_url, target: "_blank", rel: "noopener noreferrer" }, "Approve in the bank") : null,
        h("div", { class: "small muted", style: "margin-top:6px" }, "Opens the bank's page in a new tab. This screen updates by itself."));
    case "EXECUTED":
      return box("note-green", "Money sent.", ex.bank_reference ? h("div", { class: "small" }, "Reference: " + ex.bank_reference) : null);
    case "FAILED": case "NOT_AUTHORISED": case "EXPIRED":
      return box("note-red", ex.text + ". No money left your account.");
    case "UNCONFIRMED":
      return box("note-red", ex.text + ". Check your statement before sending it again.");
    default:
      return box("", "Sending to the bank…");
  }
}

// Inputs that format while typing (IBAN in groups of 4, amount with thousands separators): keep the caret after
// the same number of meaningful characters.
function reformat(input, fmt, keep) {
  const pos = input.selectionStart == null ? input.value.length : input.selectionStart;
  const before = [...input.value.slice(0, pos)].filter((c) => keep.test(c)).length;
  input.value = fmt(input.value);
  let i = 0, seen = 0;
  while (i < input.value.length && seen < before) { if (keep.test(input.value[i])) seen++; i++; }
  input.setSelectionRange(i, i);
}
function formatIban(v) {
  return String(v || "").replace(/[^A-Za-z0-9]/g, "").toUpperCase().slice(0, 34).replace(/(.{4})(?=.)/g, "$1 ");
}
function formatAmount(v) {
  // Commas are the thousands separators this function itself inserts: drop them, never read them as a decimal point.
  let s = String(v || "").replace(/[^0-9.]/g, "");
  const dot = s.indexOf(".");
  let int = dot < 0 ? s : s.slice(0, dot);
  const frac = dot < 0 ? null : s.slice(dot + 1).replace(/\./g, "").slice(0, 2);
  int = int.replace(/^0+(?=\d)/, "").slice(0, 9);
  if (frac !== null && !int) int = "0";
  return int.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (frac !== null ? "." + frac : "");
}

// ---------------------------------------------------------------------------
// Demo controls: the presenter's remote, outside the phone. Who the customer is, ready-made scenarios and the
// device signals a real banking app would detect. They change only what goes into the request.
// ---------------------------------------------------------------------------

const SIGNAL_KEYS = ["payee_added_in_session", "on_active_call", "remote_access_active", "iban_pasted"];
const RESULT_TONE = { ALLOWED: "green", CONFIRMED: "green", PASSED_UNSCREENED: "amber", WARNED: "amber", AWAITING_ANSWERS: "amber",
  COOLING_OFF: "blue", READY_TO_CONFIRM: "blue", HOLD: "red", REJECTED: "red", CANCELLED: "grey", EXPIRED: "grey" };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: not remembered */ } },
};

// What a scenario makes suspicious, in one line: "New payee · on a phone call · IBAN pasted" or "Known payee".
function presetFlags(pr) {
  const on = SIGNAL_KEYS.filter((k) => pr.signals[k]).map((k) => DEMO.flags[k]);
  return on.length ? on.join(" · ") : DEMO.clean;
}
// "4h", "25 min": how long a pause lasts from now
function span(iso) {
  const min = Math.max(1, Math.ceil((new Date(iso).getTime() - Date.now()) / 60000));
  return min >= 60 ? `${Math.round(min / 60)}h` : `${min} min`;
}

// By default: the scenarios and one line about the last transfer. Manual controls sit folded under "Advanced".
const demo = {
  open: false,
  advanced: store.get("demo.advanced") === "1",
  details: false,

  compact() { return $("#client-pane").classList.contains("demo-compact"); },

  render() {
    const root = $("#demo");
    if (!root) return;
    const body = root.querySelector(".demo-body");
    const top = body ? body.scrollTop : 0;
    const compact = this.compact(), open = !compact || this.open;
    const p = client.persona();
    root.classList.toggle("open", open);
    const head = h(compact ? "button" : "div", compact
      ? { type: "button", class: "demo-head", "aria-expanded": open ? "true" : "false",
          onclick: () => { this.open = !this.open; this.render(); fitPhone(); } }
      : { class: "demo-head" },
      h("span", { class: "demo-dot", "aria-hidden": "true" }),
      h("span", { class: "demo-title" }, DEMO.title),
      compact ? h("span", { class: "demo-now" }, [p ? p.name : null, client.preset].filter(Boolean).join(" · ")) : null,
      compact ? h("span", { class: "demo-chev", "aria-hidden": "true" }) : h("span", { class: "demo-sub" }, DEMO.sub));
    if (!open) { root.replaceChildren(head); return; }

    const scenarios = h("section", { class: "demo-sec" }, h("h3", {}, DEMO.scenarios),
      h("div", { class: "demo-list" }, PRESETS.map((pr) => {
        const who = app.personas.find((q) => q.key === pr.persona);
        const risky = SIGNAL_KEYS.some((k) => pr.signals[k]);
        return h("button", { type: "button", class: "demo-scn" + (client.preset === pr.label ? " active" : ""),
          "aria-pressed": client.preset === pr.label ? "true" : "false", onclick: () => client.applyPreset(pr) },
          h("span", { class: "demo-scn-top" },
            h("strong", {}, pr.label),
            h("small", {}, (who ? who.name + " · " : "") + money(pr.amount, "EUR").replace(/\.00$/, ""))),
          h("span", { class: "demo-scn-flags" + (risky ? " risky" : "") }, presetFlags(pr)));
      })));

    const newBody = h("div", { class: "demo-body" }, scenarios, this.resultView(), this.advancedView());
    root.replaceChildren(head, newBody);
    newBody.scrollTop = top;
  },

  // What happened to the last transfer, in one line; core decision, screening and the bank on unfolding.
  resultView() {
    const p = client.payment;
    if (!p) return h("div", { class: "demo-result idle" }, h("span", { class: "demo-result-line" }, DEMO.idle));
    const s = p.show || {};
    const status = p.status === "COOLING_OFF" && s.confirm_from ? DEMO.pausedFor(span(s.confirm_from)) : t(STATUS, p.status);
    const line = h("span", { class: "demo-result-line" },
      h("i", { class: "demo-tone", "aria-hidden": "true" }),
      h("span", { class: "demo-result-text" }, h("strong", {}, status),
        p.decision ? h("span", { class: "demo-result-core" }, " · " + DEMO.core(p.decision))
          : p.status === "PASSED_UNSCREENED" ? h("span", { class: "demo-result-core" }, " · " + DEMO.coreUnscreened) : null));
    const more = [
      p.decision ? [DEMO.details.decision, t(ACTIONS, p.decision) + " (" + p.decision + ")" + (p.mode === "SHADOW" ? DEMO.shadowNote : "")] : null,
      p.status === "PASSED_UNSCREENED"
        ? [DEMO.details.screening, UNSCREENED.result + " (" + t(UNSCREENED.reasons, p.unscreened_reason) + ")"] : null,
      p.execution && p.execution.text ? [DEMO.details.bank, p.execution.text] : null,
    ].filter(Boolean);
    const cls = "demo-result tone-" + (RESULT_TONE[p.status] || "grey");
    if (!more.length) return h("div", { class: cls }, line);
    const d = h("details", { class: cls }, h("summary", {}, line),
      h("dl", { class: "demo-kv" }, more.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])));
    d.open = this.details;
    d.addEventListener("toggle", () => { this.details = d.open; });
    return d;
  },

  // Manual controls: who pays, the device signals, the name check, the fake guard's decision. Folded by default.
  advancedView() {
    const f = client.form;
    const section = (title, ...kids) => h("div", { class: "demo-sub-sec" }, h("h4", {}, title), ...kids);
    const seg = (items, cur, onpick, label, cls) => h("div", { class: "demo-seg " + (cls || ""), role: "radiogroup", "aria-label": label },
      items.map(([v, l]) => h("button", { type: "button", role: "radio", "aria-checked": cur === v ? "true" : "false",
        onclick: () => { onpick(v); this.render(); } }, l)));
    const people = h("div", { class: "demo-people", role: "radiogroup", "aria-label": DEMO.customer }, app.personas.map((q) =>
      h("button", { type: "button", role: "radio", class: "demo-person", title: q.note,
        "aria-checked": q.key === client.personaKey ? "true" : "false", onclick: () => client.setPersona(q.key) },
        h("strong", {}, q.name), h("small", {}, q.note))));
    const toggles = SIGNAL_KEYS.map((k) => h("label", { class: "demo-toggle" },
      h("span", {}, DEMO.signalNames[k]),
      h("input", { type: "checkbox", role: "switch", checked: f.signals[k], onchange: (e) => { f.signals[k] = e.target.checked; } })));
    const d = h("details", { class: "demo-adv" },
      h("summary", {}, h("span", { class: "demo-adv-title" }, DEMO.advanced), h("span", { class: "demo-adv-hint" }, DEMO.advancedHint)),
      section(DEMO.customer, people),
      section(DEMO.signals, toggles),
      section(DEMO.vop, h("p", { class: "demo-hint" }, DEMO.vopHint), seg(DEMO.vopOptions, f.vop, (v) => { f.vop = v; }, DEMO.vop)),
      app.fake ? section(DEMO.fake, seg(DEMO.fakeOptions, f.scenario, (v) => { f.scenario = v; }, DEMO.fake, "demo-seg-wrap")) : null,
      h("div", { class: "demo-foot" }, h("button", { type: "button", class: "demo-link", onclick: () => client.clearForm() }, DEMO.clear)));
    d.open = this.advanced;
    d.addEventListener("toggle", () => {
      if (this.advanced === d.open) return;
      this.advanced = d.open;
      store.set("demo.advanced", d.open ? "1" : "0");
      if (d.open) d.scrollIntoView({ block: "nearest" });
    });
    return d;
  },
};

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
  health: null, unscreened: null,

  async refresh() {
    clearTimeout(this.timer);
    if (!this.active) return;
    try {
      const q = new URLSearchParams({ limit: "100" });
      if (this.filters.status) q.set("status", this.filters.status);
      if (this.filters.kind) q.set("kind", this.filters.kind);
      if (this.filters.mine) q.set("assignee", this.name);
      const [page, log, unscreened, health] = await Promise.all([
        opApi("GET", "/v1/cases?" + q),
        opApi("GET", "/v1/operator-log?limit=50"),
        opApi("GET", "/v1/payments/unscreened?limit=50").catch(() => null),
        call("/api/healthz", "GET").catch(() => null),
      ]);
      this.cases = page.items; this.total = page.total;
      this.log = log.items;
      this.unscreened = unscreened; this.health = health;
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
    const listKey = JSON.stringify([this.cases, this.log, this.filters, this.selectedId, this.err, this.name,
      this.unscreened, this.health]);
    const cardKey = JSON.stringify([this.detail, this.caseLog, this.busy, this.decision]);
    const typing = document.activeElement && root.contains(document.activeElement) &&
      ["TEXTAREA", "INPUT"].includes(document.activeElement.tagName);
    if (!force && listKey === this.lastList && cardKey === this.lastCard) return;
    if (!force && typing) return; // don't wipe what the operator is typing; next tick will catch up
    this.lastList = listKey; this.lastCard = cardKey;
    root.replaceChildren(...[this.head(), this.unscreenedBanner(),
      h("div", { class: "console-body" }, this.queue(), this.card()), ...this.foot()].filter(Boolean));
  },

  // Core down (guard /healthz core_link): payments pass without fraud checks and create no cases.
  unscreenedBanner() {
    const hz = this.health, link = hz && hz.core_link;
    if (!link || !CORE_DOWN_STATES.has(link.state)) return null;
    return h("div", { class: "unscreened-banner", role: "alert" },
      h("span", {}, UNSCREENED.banner),
      h("span", { class: "small" }, "(" + t(UNSCREENED.reasons, link.state) + (link.since ? ", since " + fmtTime(link.since) : "") + ")"),
      h("span", { class: "count" }, UNSCREENED.count(hz.unscreened_since_start || 0)));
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
      this.err ? h("span", { class: "badge badge-red" }, this.err) : null,
      this.unscreened && this.unscreened.total
        ? h("span", { class: "badge badge-red", title: UNSCREENED.list(this.unscreened.total) }, UNSCREENED.badge(this.unscreened.total)) : null,
      h("div", { class: "who" }, h("span", { class: "who-label" }, "Signed in as "),
        h("strong", { title: "Set on the server (DEMO_OPERATOR_NAME)" }, this.name)));
  },

  queue() {
    const head = h("div", { class: "queue-head" }, `Cases · ${this.total}`);
    if (!this.cases.length) return h("div", { class: "queue" }, head, h("div", { class: "empty" },
      h("div", { class: "empty-icon", "aria-hidden": "true" }, "✓"), h("strong", {}, "No cases."),
      h("span", { class: "small" }, "Send a risky transfer from the client screen.")));
    return h("div", { class: "queue" }, head, this.cases.map((c) =>
      h("div", { class: "queue-item" + (c.case_id === this.selectedId ? " selected" : "") + (c.status === "RESOLVED" ? " resolved" : ""),
        onclick: () => this.select(c.case_id), role: "button", tabindex: "0",
        onkeydown: (e) => { if (e.key === "Enter") this.select(c.case_id); } },
        h("span", { class: "title" }, t(CASE_KINDS, c.kind)),
        h("span", {}, kindBadge(c)),
        h("span", { class: "meta" }, caseLine(c)),
        h("span", { class: "meta" }, [`P${c.priority}`, t(CASE_STATUS, c.status), c.assignee ? "· " + c.assignee : "", "· " + ago(c.created_at)].join(" ")))));
  },

  card() {
    if (!this.detail || !this.selectedId) return h("div", { class: "card" }, h("div", { class: "empty card-empty" },
      h("div", { class: "empty-icon", "aria-hidden": "true" }, "☰"), h("strong", {}, "Pick a case from the queue."),
      h("span", { class: "small" }, "Held payments, alarming answers, speed-up requests and mule alerts land here.")));
    const c = this.detail.case, p = this.detail.payment, card = this.detail.card;
    const resolved = c.status === "RESOLVED";
    const kv = (pairs) => h("div", { class: "kv" }, pairs.filter(Boolean).map(([k, v]) => h("div", {}, h("div", { class: "k" }, k), h("div", { class: "v" }, v ?? "—"))));
    const reasons = ((card && card.reasons) || c.reasons || []).map(reasonInfo);
    const maxW = Math.max(0.0001, ...reasons.map((r) => Math.abs(r.weight || 0)));

    const parts = [
      h("div", { class: "card-head" },
        h("div", {}, h("h2", {}, t(CASE_KINDS, c.kind) + " · " + c.case_id), h("div", { class: "muted small" }, caseLine(c))),
        h("div", { class: "badges" }, kindBadge(c), statusBadge(c.status))),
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
    const u = this.unscreened, items = (u && u.items) || [];
    const list = h("details", { class: "console-foot" }, h("summary", {}, UNSCREENED.list(u ? u.total : 0)),
      items.length ? h("ul", { class: "unscreened-list" }, items.map((x) => h("li", {},
        h("span", { class: "when" }, fmtTime(x.passed_at)),
        h("span", {}, h("strong", {}, money(x.amount, x.currency)), " → ", x.creditor_name || "—", " · ",
          h("span", { class: "mono" }, x.customer_id), " · ", t(UNSCREENED.reasons, x.unscreened_reason)),
        h("span", { class: "small muted" }, x.undelivered ? UNSCREENED.outcomePending : x.outcome_reported ? UNSCREENED.outcomeSent
          : x.outcome_not_sent ? (UNSCREENED.notSent[x.outcome_not_sent] || x.outcome_not_sent) : (x.outcome_error || "")))))
        : h("p", { class: "muted small" }, UNSCREENED.empty));
    if (this.unscreenedOpen) list.open = true;
    list.addEventListener("toggle", () => { this.unscreenedOpen = list.open; });
    return [list, d];
  },
};

function logList(items, withCase) {
  if (!items || !items.length) return h("p", { class: "muted small" }, "Nothing yet.");
  return h("ul", { class: "loglist" }, items.map((e) => h("li", {},
    h("span", { class: "when" }, fmtTime(e.at)),
    h("span", {}, h("strong", {}, e.operator), " ", LOG_ACTIONS[e.action] || e.action,
      withCase ? [" ", h("span", { class: "mono" }, e.case_id || e.payment_id || "")] : null,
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
  if (window.ResizeObserver) new ResizeObserver(fitPhone).observe($("#client-pane"));
  window.addEventListener("resize", fitPhone);
  setView();
  const qp = new URLSearchParams(location.search);
  if (app.fake && qp.get("demo_persona")) client.setPersona(qp.get("demo_persona"));
  demoState(qp.get("demo_state"));
})();

// Screenshots only, and only with the fake guard (DEMO_FAKE=1): ?demo_state=warn|challenge|cooling_off|hold|allow|
// unscreened|confirmed|cancelled|rejected|ready|form|signals|error opens the client in that state through the normal
// requests ("unscreened": the core is down, guard lets the payment pass without screening).
// "form" fills the form with a scenario; "signals" also unfolds the demo controls and their "Advanced" block.
async function demoState(name) {
  if (!app.fake || !name) return;
  const SC = { allow: "ALLOW", unscreened: "CORE_DOWN", warn: "WARN", challenge: "CHALLENGE", cooling_off: "COOLING_OFF", hold: "HOLD",
    confirmed: "WARN", cancelled: "WARN", rejected: "HOLD", ready: "COOLING_OFF", form: "HOLD", error: "HOLD", signals: "HOLD" };
  const sc = SC[name];
  if (!sc) return;
  const PRESET_FOR = { ALLOW: "supplier", CORE_DOWN: "supplier", WARN: "tickets", CHALLENGE: "invoice", COOLING_OFF: "investment" };
  client.applyPreset(presetByKey(PRESET_FOR[sc] || "safe_account"));
  if (name === "form") return;
  if (name === "signals") { demo.open = true; demo.advanced = true; demo.render(); fitPhone(); return; }
  if (name === "error") { client.error = ERRORS.guard_unavailable; client.render(); return; }
  client.form.scenario = sc;
  await client.send();
  const p = client.payment;
  if (!p) return;
  if (name === "confirmed") await client.act("confirm");
  if (name === "cancelled") await client.act("cancel");
  if (name === "ready") await client.act("review");
  const caseId = name === "ready" ? client.payment.review_case_id : (p.case_ids || [])[0];
  if (caseId && (name === "rejected" || name === "ready")) {
    await opApi("POST", `/v1/cases/${encodeURIComponent(caseId)}/resolve`,
      { decision: name === "ready" ? "release" : "fraud_confirmed", comment: "" });
    await client.refreshNow();
  }
  if (caseId && operator.active) await operator.select(caseId);
}
