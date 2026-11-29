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

// Motion. The screens are rebuilt from scratch on every render (polls, busy flags), so an entrance must not replay
// on each rebuild: an element animates only when the key of its slot changed (a new screen, a new case, another
// pick). A rebuild inside the animation window gets the class again with --elapsed, a negative delay that resumes
// the animation where the previous node left it; after the window a rebuild is static.
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const motion = {
  keys: {}, at: {},
  // ms since the slot's key last changed; Infinity when it did not change (or, quiet, on its first sighting)
  age(slot, key, quiet) {
    const now = performance.now();
    if (!(slot in this.keys)) { this.keys[slot] = key; this.at[slot] = quiet ? -Infinity : now; }
    else if (this.keys[slot] !== key) { this.keys[slot] = key; this.at[slot] = now; }
    return now - this.at[slot];
  },
  // the value changed without a render that should show it (typing): remember it, no animation
  note(slot, key) { if (slot in this.keys && this.keys[slot] !== key) { this.keys[slot] = key; this.at[slot] = -Infinity; } },
  enter(el, slot, key, opts) {
    const o = opts || {}, dt = this.age(slot, key, o.quiet);
    if (el && !reducedMotion.matches && dt < (o.window || 800)) {
      el.classList.add(o.cls || "enter");
      el.style.setProperty("--elapsed", Math.round(dt) + "ms");
    }
    return el;
  },
  // the picked one of a group (customer, scenario, speed, decision): it takes its highlight with a short fade
  pick(el, slot, key, on) { return on ? this.enter(el, slot, key, { quiet: true, cls: "picked", window: 300 }) : el; },
  // replay a one-off animation on a node that stays (amount filled by a shortcut)
  replay(el, cls) {
    if (!el || reducedMotion.matches) return;
    el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls);
  },
  scroll(el, block) { if (el) el.scrollIntoView({ block: block || "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" }); },
};
const pick = (el, slot, key, on) => motion.pick(el, slot, key, on);

let toastTimer;
function toast(msg, isError) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast" + (isError ? " error" : "");
  if (el.hidden) { el.hidden = false; void el.offsetWidth; }
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.classList.remove("show");
    toastTimer = setTimeout(() => (el.hidden = true), 240);
  }, 4000);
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

const app = { fake: false, customersTotal: 0, mode: null, operator: "demo.operator", sandbox: false, sync: null };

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

let currentView = null;
function setView() {
  const view = (location.hash || "#client").slice(1);
  const v = ["client", "operator", "both"].includes(view) ? view : "client";
  const prev = currentView;
  currentView = v;
  const apply = () => {
    $("#layout").className = "layout view-" + v;
    document.querySelectorAll(".switch a").forEach((a) => {
      a.classList.toggle("active", a.dataset.view === v);
      a.setAttribute("aria-selected", a.dataset.view === v ? "true" : "false");
    });
    operator.active = v !== "client";
    if (operator.active) operator.refresh();
    fitPhone();
  };
  if (!prev || prev === v) { apply(); return; }
  // the phone stays on screen (client ↔ side by side): it glides to its new place; a pane that appears fades in
  if (prev !== "operator" && v !== "operator") flipPhone(apply); else apply();
  const shown = { client: ["#client-pane"], operator: ["#operator-pane"], both: ["#client-pane", "#operator-pane"] };
  shown[v].filter((s) => !shown[prev].includes(s)).forEach((s) => motion.replay($(s), "pane-in"));
}

// FLIP: measure the device, change the layout, then play the device from where it was to where it is now
// (transform only). Same proportions → one scale; only the height changed → it slides, centre to centre.
function flipPhone(change) {
  const dev = $("#client-pane .device");
  const visible = dev && dev.offsetParent && !reducedMotion.matches && !window.matchMedia("(max-width: 480px)").matches;
  const a = visible ? dev.getBoundingClientRect() : null;
  if (dev) dev.getAnimations().forEach((x) => x.cancel());
  change();
  if (!a || !dev.offsetParent) return;
  const b = dev.getBoundingClientRect();
  if (!b.width || !b.height) return;
  const sx = a.width / b.width, sy = a.height / b.height;
  let from;
  if (Math.abs(sx - sy) < 0.02) {
    if (Math.abs(a.left - b.left) < 1 && Math.abs(a.top - b.top) < 1 && Math.abs(sx - 1) < 0.005) return;
    from = `translate(${a.left - b.left}px, ${a.top - b.top}px) scale(${sx})`;
  } else {
    const dx = (a.left + a.width / 2) - (b.left + b.width / 2), dy = (a.top + a.height / 2) - (b.top + b.height / 2);
    if (Math.abs(dx) < 1 && Math.abs(dy) < 1) return;
    from = `translate(${dx}px, ${dy}px)`;
  }
  dev.style.transformOrigin = "0 0";
  dev.animate([{ transform: from }, { transform: "none" }], { duration: 300, easing: "cubic-bezier(.2, .7, .2, 1)" });
}
const fitPhoneSmooth = () => flipPhone(fitPhone);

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

// Customers, accounts, balances, payees and scenario templates come from the bank's own database (demo_bank.bankdb,
// GET /demo/customers and /demo/customers/{id}); nothing about customers is written here. A template is applied to
// the selected customer; whether the payee is known is worked out from that customer's payees for the IBAN that is
// in the form right now (also when it is typed by hand or the customer changes).
const SIGNALS_OFF = { payee_added_in_session: false, on_active_call: false, remote_access_active: false, iban_pasted: false };
const normIban = (v) => String(v || "").replace(/\s+/g, "").toUpperCase();

const client = {
  customerId: null,
  profile: null,
  form: { name: "", iban: "", amount: "", ref: "", type: "SEPA_INSTANT", vop: "MATCH", signals: { ...SIGNALS_OFF },
    scenario: "" },
  manual: {},
  templateKey: null,
  picker: false,
  payment: null,
  sent: null,
  answers: {},
  busy: false,
  pollTimer: null,

  persona() { return this.profile; },
  balance() { const a = this.profile && this.profile.account; return a && a.balance != null ? Number(a.balance) : null; },
  balanceText() { const b = this.balance(); return b == null ? "—" : money(b, (this.profile.account || {}).currency); },

  // The customer's payee for this IBAN (from the bank's data), or null.
  payeeFor(iban) {
    const n = normIban(iban);
    return n && this.profile ? (this.profile.payees || []).find((p) => p.iban === n) || null : null;
  },
  payeeStatus(iban) {
    const p = this.payeeFor(iban);
    return { known: !!(p && p.payments > 0), payments: p ? p.payments : 0 };
  },
  // "Payee added just now" follows the payee unless the presenter switched it by hand.
  syncPayeeSignal() {
    if (!this.manual.payee_added_in_session) this.form.signals.payee_added_in_session = !this.payeeStatus(this.form.iban).known;
  },

  render() {
    const root = $("#client");
    const keepScroll = root.querySelector(".screen-scroll");
    const top = keepScroll ? keepScroll.scrollTop : 0;
    if (this.payment) demo.track(this.payment);
    const view = this.payment ? this.stateView() : this.error ? this.errorView()
      : this.picker ? this.pickerView() : this.formView();
    // a new screen (another state, the form of another customer) comes in; the same one re-rendered stays still
    motion.enter(view, "screen", this.screenKey() + "|" + this.customerId);
    root.replaceChildren(motion.enter(this.header(), "head", this.customerId, { quiet: true }), view);
    // the same screen re-rendered (busy, poll): keep where the user was in it
    const sc = root.querySelector(".screen-scroll");
    if (sc && keepScroll && this.lastScreen === this.screenKey()) sc.scrollTop = top;
    this.lastScreen = this.screenKey();
    demo.render();
  },
  screenKey() { return this.payment ? this.payment.payment_id + ":" + this.payment.status : this.error ? "error" : this.picker ? "picker" : "form"; },

  // The customer's payees (not own accounts) from the bank's data. Recent: the ones paid, the last paid first.
  otherPayees() { return ((this.profile && this.profile.payees) || []).filter((q) => !q.own_account); },
  recentPayees(n) {
    return this.otherPayees().filter((q) => q.payments > 0 && q.last_paid_at)
      .sort((a, b) => (a.last_paid_at < b.last_paid_at ? 1 : -1)).slice(0, n);
  },
  // Put a payee into the form (a tap on a payee, or a new random one from the demo controls). A new one generated by
  // the presenter is "added in this session"; a payee picked from the list follows the payee again.
  fillPayee(name, iban, added) {
    const f = this.form;
    this.backToForm();
    this.picker = false;
    this.detachTemplate(iban);
    this.templateKey = null;
    f.name = name; f.iban = iban;
    if (f.type === "INTERNAL") f.type = "SEPA_INSTANT";
    if (added) { f.signals.payee_added_in_session = true; this.manual.payee_added_in_session = true; }
    else this.manual.payee_added_in_session = false;
    this.syncPayeeSignal();
    this.render();
  },
  payeeMeta(q) {
    return [[q.country, q.bank_bic].filter(Boolean).join(" · "),
      q.payments ? [q.last_amount != null ? money(q.last_amount, "EUR") : null, ago(q.last_paid_at)].filter(Boolean).join(" · ")
        : DEMO.payments(0)].filter(Boolean).join(" — ");
  },
  payeeButton(q, cls) {
    return h("button", { type: "button", class: cls, onclick: () => this.fillPayee(q.name, q.iban, false) },
      h("span", { class: "payee-av", "aria-hidden": "true" }, q.name.slice(0, 1)),
      h("span", { class: "payee-text" }, h("strong", {}, q.name), h("small", {}, this.payeeMeta(q))));
  },

  // "All payees": the full list with search, inside the phone. Filtering does not re-render the screen.
  pickerView() {
    const all = this.otherPayees().slice().sort((a, b) => (b.payments - a.payments) || a.name.localeCompare(b.name));
    const list = h("div", { class: "payee-list" });
    const fill = (q) => {
      const s = q.trim().toLowerCase();
      const items = all.filter((x) => !s || x.name.toLowerCase().includes(s) || x.iban.toLowerCase().includes(s.replace(/\s+/g, "")));
      list.replaceChildren(...(items.length ? items.map((x) => this.payeeButton(x, "payee-item")) : [h("p", { class: "hint" }, "No payees match")]));
    };
    fill("");
    return h("div", { class: "screen" },
      h("div", { class: "screen-scroll form-scroll" },
        h("div", { class: "picker-head" },
          h("button", { type: "button", class: "back-link", onclick: () => { this.picker = false; this.render(); } }, "‹ Back"),
          h("h2", { class: "screen-title" }, "Payees")),
        h("input", { id: "payee-search", class: "payee-search", type: "search", placeholder: "Search name or IBAN",
          autocomplete: "off", "aria-label": "Search payees", oninput: (e) => fill(e.target.value) }),
        all.length ? list : h("p", { class: "hint" }, "No saved payees yet")));
  },

  // Amount shortcuts from the customer's data (profile.quick_amounts): usual (median), large (≈ p95 × 3), almost all
  // (≈ 90 % of the balance). The balance check stays: a shortcut above the balance shows "Not enough money".
  quickAmounts() {
    const qa = (this.profile && this.profile.quick_amounts) || {};
    const btns = [["usual", "Usual"], ["large", "Large"], ["almost_all", "Almost all"]].filter(([k]) => qa[k] != null)
      .map(([k, label]) => h("button", { type: "button", class: "chip", onclick: () => this.setAmount(qa[k]) },
        label + " ", h("span", { class: "chip-amt" }, money(qa[k], "EUR").replace(/\.00$/, ""))));
    return btns.length ? h("div", { class: "chips", "aria-label": "Amount shortcuts" }, btns) : null;
  },
  setAmount(v) {
    this.form.amount = String(v);
    const el = $("#f-amount");
    if (el) { el.value = formatAmount(this.form.amount); motion.replay(el.closest(".amount-line"), "swap"); }
    motion.note("amount", this.form.amount);
    this.syncContinue();
  },

  // What the customer sees: a greeting, their name and the balance. No account or customer ids.
  header() {
    const p = this.persona(), hr = new Date().getHours();
    const hello = hr < 5 ? "Good evening" : hr < 12 ? "Good morning" : hr < 18 ? "Good afternoon" : "Good evening";
    return h("div", { class: "app-head" },
      h("div", { class: "who" },
        h("div", { class: "avatar", "aria-hidden": "true" }, p ? p.name.slice(0, 1) : "·"),
        h("div", { class: "who-text" }, h("div", { class: "hello" }, hello), h("h1", {}, p ? p.name : "—"))),
      h("div", { class: "balance", "aria-label": "Balance" }, this.balanceText()));
  },

  // The bank's own check, before any fraud screening: a payment above the balance never leaves the form.
  // Balance unknown (not in the bank's data) → no check here; the bank would check it when executing.
  overBalance() {
    const b = this.balance();
    return b != null && Number(this.form.amount) > b;
  },
  formReady() {
    const f = this.form;
    return !!(this.profile && this.profile.account && f.name.trim() && f.iban.replace(/\s+/g, "").length >= 15 &&
      Number(f.amount) > 0 && !this.overBalance());
  },
  amountHint() {
    if (this.balance() == null) return DEMO.noBalance;
    const bal = this.balanceText();
    return this.overBalance() ? "Not enough money — " + bal + " available" : bal + " available";
  },
  syncContinue() {
    const b = $("#client .screen-actions .btn");
    if (b && !this.busy) b.disabled = !this.formReady();
    const hint = $("#client .amount-hint");
    if (hint) { hint.textContent = this.amountHint(); hint.classList.toggle("over", this.overBalance()); }
  },

  // Typing in "To": a name of one of the customer's payees fills their IBAN (the one paid most often).
  onName(v) {
    const f = this.form;
    f.name = v;
    const match = ((this.profile && this.profile.payees) || []).find((q) => !q.own_account && q.name === v.trim());
    if (match && normIban(f.iban) !== match.iban) {
      f.iban = match.iban;
      const el = $("#f-iban");
      if (el) el.value = formatIban(match.iban);
    }
    this.onIban(f.iban);
  },
  onIban(v) {
    this.form.iban = v;
    motion.note("payee", normIban(v));
    if (this.detachTemplate(v)) {
      // the speed row may change (a "Demo Bank transfer" template): redraw, keep typing in the same field
      const focused = document.activeElement && document.activeElement.id;
      this.syncPayeeSignal();
      this.render();
      const el = focused && (focused === "f-name" || focused === "f-iban") ? document.getElementById(focused) : null;
      if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
      return;
    }
    this.syncPayeeSignal();
    this.syncContinue();
    demo.render();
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
              h("span", { class: "account-name" }, p && p.account ? p.account.name : "—"),
              p && p.account && p.account.iban_last4 ? h("span", { class: "account-iban" }, "•••• " + p.account.iban_last4) : null)),
          // "To" suggests the customer's real payees (from the bank's data): picking one fills the IBAN
          // a payee put in by a template or a tap fades in; typing does not (motion.note in onIban)
          motion.enter(row("f-name", "To", h("input", { id: "f-name", required: true, maxlength: 140, value: f.name, list: "f-payees",
            autocomplete: "off", placeholder: "Payee name", oninput: (e) => this.onName(e.target.value) })),
            "payee", normIban(f.iban), { quiet: true, cls: "swap", window: 300 }),
          h("datalist", { id: "f-payees" }, ((p && p.payees) || []).filter((q) => !q.own_account).map((q) =>
            h("option", { value: q.name, label: formatIban(q.iban) + " · " + DEMO.payments(q.payments) }))),
          motion.enter(row("f-iban", "IBAN", h("input", { id: "f-iban", class: "iban", required: true, maxlength: 42, value: formatIban(f.iban),
            autocomplete: "off", autocapitalize: "characters", spellcheck: "false", placeholder: "CY17 0020 0128 …",
            oninput: (e) => { reformat(e.target, formatIban, /[A-Za-z0-9]/); this.onIban(e.target.value); } })),
            "payee", normIban(f.iban), { cls: "swap", window: 300 })),
        this.recentView(),
        h("label", { class: "amount", for: "f-amount" },
          h("span", { class: "sr-only" }, "Amount in euro"),
          motion.enter(h("span", { class: "amount-line" },
            h("span", { class: "cur", "aria-hidden": "true" }, "€"),
            h("input", { id: "f-amount", required: true, inputmode: "decimal", autocomplete: "off", placeholder: "0",
              value: formatAmount(f.amount),
              oninput: (e) => { reformat(e.target, formatAmount, /[0-9.]/); f.amount = e.target.value.replace(/,/g, ""); motion.note("amount", f.amount); this.syncContinue(); } })),
            "amount", f.amount, { quiet: true, cls: "swap", window: 300 }),
          h("span", { class: "amount-hint" + (this.overBalance() ? " over" : ""), "aria-live": "polite" }, this.amountHint())),
        h("div", { class: "rows" },
          row("f-ref", "Reference", h("input", { id: "f-ref", maxlength: 140, value: f.ref, oninput: set("ref"),
            placeholder: "Optional" }))),
        internal
          ? h("div", { class: "seg seg-fixed" }, h("span", { class: "seg-btn", "aria-current": "true" }, "Demo Bank transfer"))
          : h("div", { class: "seg", role: "radiogroup", "aria-label": "Speed" },
            SPEEDS.map(([v, title]) => {
              const b = h("button", { type: "button", class: "seg-btn", role: "radio",
                "aria-checked": f.type === v ? "true" : "false", onclick: () => { f.type = v; this.render(); } }, title);
              return f.type === v ? motion.enter(b, "speed", v, { quiet: true, cls: "picked", window: 300 }) : b;
            })),
        h("p", { class: "seg-note" }, internal ? "Between Demo Bank accounts — arrives instantly" : cur[2])),
      h("div", { class: "screen-actions" },
        h("button", { class: "btn" + (this.busy ? " is-busy" : ""), type: "submit", disabled: this.busy || !this.formReady() },
          this.busy ? "Checking…" : "Continue")));
  },

  // Under "To": the last payees this customer paid (from the bank's data); a tap fills the name and IBAN.
  recentView() {
    const recent = this.recentPayees(3), total = this.otherPayees().length;
    if (!total) return null;
    return h("div", { class: "recent" },
      h("div", { class: "recent-head" }, h("span", {}, "Recent"),
        h("button", { type: "button", class: "link-btn", onclick: () => { this.picker = true; this.render(); const s = $("#payee-search"); if (s) s.focus(); } },
          `All payees (${total})`)),
      recent.length ? h("div", { class: "recent-list" }, recent.map((q) => this.payeeButton(q, "payee-item")))
        : h("p", { class: "hint" }, "No payments yet"));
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
    this.error = null; this.payment = null; this.sent = null; this.picker = false;
  },
  // Switch the customer: their profile comes from the bank's database. An applied template is applied again to the
  // new customer; a hand-filled form stays and its payee is re-checked against the new customer's payees.
  async setCustomer(id) {
    if (!id || this.busy) return;  // an answer in flight belongs to the current customer
    let prof;
    try { prof = await call("/demo/customers/" + encodeURIComponent(id), "GET"); }
    catch (e) { toast("Can't load the customer: " + e.message, true); return; }
    this.customerId = id; this.profile = prof;
    store.set("demo.customer", id);
    this.backToForm();
    const tpl = this.templateKey && (prof.templates || []).find((x) => x.key === this.templateKey);
    if (tpl && tpl.available) this.applyTemplate(tpl);
    else { this.templateKey = null; this.resetSignals(); this.syncPayeeSignal(); this.render(); }
  },
  template() { return this.templateKey && this.profile ? (this.profile.templates || []).find((x) => x.key === this.templateKey) : null; },
  // Device signals, speed and name check back to the defaults: they belong to the story of a template (or to the
  // previous customer), not to the payee typed in now. "Payee added just now" follows the payee again.
  resetSignals() {
    this.form.signals = { ...SIGNALS_OFF };
    this.manual = {};
    this.form.type = "SEPA_INSTANT";
    this.form.vop = "MATCH";
  },
  // A payee other than the template's put into the form by hand: the template no longer applies, its signals go.
  // Returns true when it detached a template.
  detachTemplate(iban) {
    const tpl = this.template();
    if (!tpl || normIban(iban) === normIban(tpl.form && tpl.form.iban)) return false;
    this.templateKey = null;
    this.resetSignals();
    return true;
  },
  applyTemplate(tpl) {
    if (!tpl || !tpl.available || this.busy) return;
    const fm = tpl.form;
    this.templateKey = tpl.key;
    this.backToForm();
    Object.assign(this.form, { name: fm.name, iban: fm.iban, amount: String(fm.amount), ref: fm.ref || "",
      type: fm.type || "SEPA_INSTANT", vop: fm.vop || "MATCH", scenario: "" });
    this.form.signals = { ...SIGNALS_OFF, ...(fm.signals || {}) };
    this.manual = {};
    this.syncPayeeSignal();
    this.render();
  },
  clearForm() {
    this.templateKey = null;
    this.backToForm();
    Object.assign(this.form, { name: "", iban: "", amount: "", ref: "", type: "SEPA_INSTANT", vop: "MATCH", scenario: "" });
    this.form.signals = { ...SIGNALS_OFF };
    this.manual = {};
    this.syncPayeeSignal();
    this.render();
  },

  buildRequest() {
    const p = this.persona(), f = this.form, now = new Date();
    return {
      payment_id: uid("demo"),
      customer_id: p.customer_id,
      debtor_account_id: p.account.account_id,
      amount: Number(f.amount),
      currency: "EUR",
      creditor_iban: f.iban.replace(/\s+/g, "").toUpperCase(),
      creditor_name: f.name.trim(),
      remittance_info: f.ref.trim() || null,
      payment_type: f.type,
      vop_result: f.vop,
      vop_overridden: f.vop === "NO_MATCH" || f.vop === "CLOSE_MATCH",
      channel: "MOBILE",
      device_id: p.device_id || "unknown-device",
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
    const req = this.buildRequest(), who = this.persona().name;
    this.busy = true;
    this.render();
    try {
      const headers = app.fake && this.form.scenario ? { "X-Demo-Scenario": this.form.scenario } : undefined;
      const view = await bankApi("POST", "/v1/payments", req, headers);
      this.sent = { amount: req.amount, currency: req.currency, name: req.creditor_name };
      this.answers = {};
      if (view && view.payment_id) demo.addAttempt({ id: view.payment_id, customer: who, payee: req.creditor_name,
        amount: req.amount, currency: req.currency, status: view.status || null, decision: view.decision || null });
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
    this.busyOp = op;  // which button shows the spinner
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
      this.busyOp = null;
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
    const btn = (label, op, cls) => h("button", { class: "btn " + (cls || "") + (this.busy && this.busyOp === op ? " is-busy" : ""),
      "data-op": op, disabled: this.busy, onclick: () => this.act(op) }, label);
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
        return state("amber", "!", "Review this transfer", "Some details of this payment are unusual for your account. Please check them before you continue.",
          [reasonList(), summary, h("div", { class: "note" }, "We will never ask you to move money to another account to keep it safe.")],
          [btn("Send anyway", "confirm", "btn-amber"), btn("Cancel transfer", "cancel", "btn-danger")]);
      case "AWAITING_ANSWERS":
        return state("amber", "?", "A few questions before we continue", "Your answers help us protect your account. We will never tell you what to select.",
          [reasonList(), summary,
            s.expires_at ? h("p", { class: "hint" }, "Answer within ", countdown(s.expires_at, "", "client-refresh")) : null,
            questions || h("p", { class: "hint" }, "No questions available.")],
          [questions ? btn("Submit answers", "answers") : null, btn("Cancel transfer", "cancel", "btn-danger")]);
      case "COOLING_OFF":
        return state("amber", "⏸", "This transfer is on a short pause", "For larger or unusual payments we add time to reconsider. Nothing has left your account.",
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
        return state("amber", "✓", "You can now complete this transfer", "Please confirm only if you know and trust the recipient.",
          [reasonList(), summary, questions,
            s.expires_at ? h("p", { class: "hint" }, "Confirm before " + fmtTime(s.expires_at)) : null],
          [btn("Send money", "confirm"), btn("Cancel transfer", "cancel", "btn-danger")]);
      case "HOLD":
        return state("amber", "⏸", "We're reviewing this transfer",
          "Our team is checking it and will update you here. Nothing has left your account.",
          [reasonList(), summary], [btn("Cancel transfer", "cancel", "btn-danger")]);
      case "CANCELLED":
        return state("grey", "✕", "Transfer cancelled", "No money left your account.", [summary], [newBtn]);
      case "EXPIRED":
        return state("grey", "✕", "Transfer expired", "It wasn't confirmed in time, so it was cancelled. No money left your account.",
          [summary], [newBtn]);
      case "REJECTED":
        return state("red", "✕", "This transfer was not completed", "We declined it to protect your account. No money has left your account.",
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
  const scroll = h("div", { class: "screen-scroll" },
    h("div", { class: "state", role: "status" },
      h("div", { class: "state-icon", "aria-hidden": "true" }, icon), h("h2", {}, title), text ? h("p", {}, text) : null),
    body);
  // the order things come in when the screen enters (CSS .screen.enter .rise): title and text, then each reason,
  // the amount, notes, each question; the icon has its own, slightly later, entrance
  let i = 0;
  const rise = (el) => { el.classList.add("rise"); el.style.setProperty("--i", String(Math.min(i++, 9))); };
  for (const el of scroll.children) {
    if (el.classList.contains("state")) [...el.children].filter((c) => !c.classList.contains("state-icon")).forEach(rise);
    else if (el.classList.contains("reasons")) [...el.children].forEach(rise);
    else if (el.querySelector(":scope > fieldset.question")) [...el.children].forEach(rise);
    else rise(el);
  }
  return h("div", { class: "screen tone-" + tone }, scroll,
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
  COOLING_OFF: "amber", READY_TO_CONFIRM: "amber", HOLD: "amber", REJECTED: "red", CANCELLED: "grey", EXPIRED: "grey" };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: not remembered */ } },
};

// What a scenario makes suspicious, in one line: "New payee · on a phone call · IBAN pasted" or "Known payee · paid 16
// times". Known or new — from the selected customer's payees for that IBAN.
function payeeText(iban, long) {
  const st = client.payeeStatus(iban);
  return st.known ? (long ? DEMO.known(st.payments) : DEMO.knownShort) : (long ? DEMO.newPayeeLong : DEMO.newPayee);
}
function templateFlags(tpl) {
  const fm = tpl.form || {}, sig = fm.signals || {};
  return [payeeText(fm.iban, !SIGNAL_KEYS.some((k) => k !== "payee_added_in_session" && sig[k])),
    ...SIGNAL_KEYS.filter((k) => k !== "payee_added_in_session" && sig[k]).map((k) => DEMO.flags[k])].join(" · ");
}
// "4h", "25 min": how long a pause lasts from now
function span(iso) {
  const min = Math.max(1, Math.ceil((new Date(iso).getTime() - Date.now()) / 60000));
  return min >= 60 ? `${Math.round(min / 60)}h` : `${min} min`;
}

// By default: the pinned customers, the scenarios filled from their data and one line about the last transfer.
// Everything else (search over all customers, payee tools, profile, session log, Advanced) sits under "More tools",
// closed on load; its state lives as long as the page.
const demo = {
  open: false,
  more: false,
  advanced: store.get("demo.advanced") === "1",
  details: false,
  query: "",
  page: { items: [], total: 0 },
  pinned: [],
  sync: null,

  compact() { return $("#client-pane").classList.contains("demo-compact"); },

  async loadCustomers(q) {
    this.query = q || "";
    try {
      const q0 = this.query;
      const page = await call("/demo/customers?" + new URLSearchParams({ q: q0, limit: "100" }), "GET");
      if (q0 !== this.query) return;  // a newer search is already on its way
      this.page = page;
      if (!q0) this.pinned = (page.items || []).filter((q) => q.pinned);  // a search under "More tools" keeps them
    } catch (e) { toast("Can't load customers: " + e.message, true); }
    this.render();
  },

  async pollSync() {
    try { this.sync = await call("/demo/sync", "GET"); this.render(); } catch { /* keep the last one */ }
    if (!(this.sync && this.sync.skipped)) setTimeout(() => this.pollSync(), 15000);
  },

  render() {
    const root = $("#demo");
    if (!root) return;
    const body = root.querySelector(".demo-body");
    const top = body ? body.scrollTop : 0;
    const typing = document.activeElement && document.activeElement.id === "demo-search";
    const compact = this.compact(), open = !compact || (this.open && !play.running);  // folded while Play runs: the list would cover the phone
    const p = client.persona(), tpl = client.template();
    root.classList.toggle("open", open);
    root.classList.toggle("playing", play.running);
    // "▶ Play demo" sits in the head; folded, the head is a toggle button, so the play button stands beside it.
    const playBtn = h("button", { type: "button", class: "demo-play" + (play.running ? " on" : ""),
      disabled: play.stopping, title: play.running ? DEMO.play.stopHint : DEMO.play.startHint,
      onclick: () => (play.running ? play.stop() : play.start()) },
      play.running ? (play.stopping ? DEMO.play.stopping : DEMO.play.stop) : DEMO.play.start);
    // Pause / Resume while it runs, and the speed toggle (1× ↔ 0.5×), switchable before or during the run
    const speedBtn = h("button", { type: "button", class: "demo-speed" + (play.speed < 1 ? " slow" : ""), title: DEMO.play.speedHint,
      onclick: () => play.toggleSpeed() }, play.speed < 1 ? "0.5×" : "1×");
    const pauseBtn = play.running ? h("button", { type: "button", class: "demo-pause" + (play.paused ? " on" : ""),
      disabled: play.stopping, title: DEMO.play.pauseHint, "aria-pressed": play.paused ? "true" : "false",
      onclick: () => play.togglePause() }, play.paused ? DEMO.play.resume : DEMO.play.pause) : null;
    // "Reset" (clears the demo history) stands beside Play while nothing runs; the confirm opens under the head
    const resetBtn = play.running ? null : h("button", { type: "button", class: "demo-speed demo-reset-top", disabled: this.resetting,
      title: DEMO.reset.confirm, onclick: () => { this.resetConfirm = !this.resetConfirm; this.render(); fitPhoneSmooth(); } }, DEMO.reset.short);
    const playCtl = h("span", { class: "demo-play-ctl" }, resetBtn, speedBtn, pauseBtn, playBtn);
    const toggle = h(compact ? "button" : "div", compact
      ? { type: "button", class: "demo-head", "aria-expanded": open ? "true" : "false",
          onclick: () => { if (play.running) return; this.open = !this.open; this.render(); fitPhoneSmooth(); } }
      : { class: "demo-head" },
      h("span", { class: "demo-dot", "aria-hidden": "true" }),
      h("span", { class: "demo-title" }, compact ? DEMO.titleShort : DEMO.title),
      compact && !play.running ? (() => {
        const now = [p ? p.name : null, tpl ? tpl.label : null].filter(Boolean).join(" · ");
        return motion.enter(h("span", { class: "demo-now" }, now), "demo-now", now, { quiet: true, cls: "swap", window: 300 });
      })() : null,
      compact ? (play.running ? null : h("span", { class: "demo-chev", "aria-hidden": "true" })) : h("span", { class: "demo-head-gap" }),
      compact ? null : playCtl);
    const head = compact ? h("div", { class: "demo-headrow" }, toggle, playCtl) : toggle;
    const caption = this.resetConfirm && !play.running ? this.resetView() : this.captionView();
    if (!open) { root.replaceChildren(...[head, caption].filter(Boolean)); return; }

    const oldList = root.querySelector(".demo-clist");
    const listTop = oldList ? oldList.scrollTop : null;
    // Always visible: who pays (pinned), what to try, what happened. Everything else is under "More tools".
    const newBody = h("div", { class: "demo-body" }, this.pinnedView(), this.scenariosView(), this.resultView(),
      this.moreView(
        this.customersView(),
        this.payeeView(),
        this.fold("np", DEMO.np.title, DEMO.np.foldHint, this.newPayeeView()),
        this.fold("who", DEMO.who.title, p ? p.full_name : "", this.whoView()),
        this.fold("feed", DEMO.feed.title, this.feed.length ? String(this.feed.length) : "", this.feedView()),
        this.advancedView(), this.syncView()));
    root.replaceChildren(...[head, caption, newBody].filter(Boolean));
    newBody.scrollTop = top;
    const list = root.querySelector(".demo-clist");
    if (list && listTop != null) list.scrollTop = listTop;
    if (typing) { const s = $("#demo-search"); s.focus(); s.setSelectionRange(s.value.length, s.value.length); }
  },

  // The line under the head while the demo plays: "Step 2 of 5 — …" and one sentence; after it, the outcome.
  captionView() {
    const c = play.caption;
    if (!c) return null;
    // the box stays, its words change: the new step fades in (only when the step changed, not on every render)
    return motion.enter(h("div", { class: "demo-caption tone-" + c.tone + (play.running ? " running" : ""), role: "status", "aria-live": "polite" },
      h("div", { class: "demo-caption-head" },
        h("strong", {}, c.n ? DEMO.play.step(c.n, PLAY_STEPS, c.title) : c.title),
        play.running && play.paused ? h("span", { class: "demo-paused" }, DEMO.play.paused) : null,
        play.running ? null : h("button", { type: "button", class: "demo-caption-x", "aria-label": DEMO.play.dismiss,
          onclick: () => { play.caption = null; this.render(); fitPhoneSmooth(); } }, "×")),
      h("p", {}, c.text)), "caption", [c.n, c.title, c.text, c.tone].join("|"), { window: 400 });
  },

  // A folded section of the remote: closed by default, its open state is remembered.
  fold(key, title, hint, content) {
    if (!content) return null;
    const d = h("details", { class: "demo-adv demo-fold" },
      h("summary", {}, h("span", { class: "demo-adv-title" }, title), h("span", { class: "demo-adv-hint" }, hint || "")), content);
    d.open = store.get("demo.fold." + key) === "1";
    d.addEventListener("toggle", () => store.set("demo.fold." + key, d.open ? "1" : "0"));
    return d;
  },

  // Reset history (bottom of "More tools"): an inline confirm, then POST /demo/reset and a reload of everything shown.
  resetConfirm: false,
  resetting: false,
  resetView() {
    const off = play.running || this.resetting;
    if (!this.resetConfirm) return h("div", { class: "demo-reset" },
      h("button", { type: "button", class: "demo-link", disabled: off, title: play.running ? DEMO.reset.playing : null,
        onclick: () => { this.resetConfirm = true; this.render(); } }, DEMO.reset.button));
    return h("div", { class: "demo-reset confirm", role: "alertdialog" },
      h("p", {}, DEMO.reset.confirm),
      h("div", { class: "demo-reset-row" },
        h("button", { type: "button", class: "btn btn-sm btn-danger" + (this.resetting ? " is-busy" : ""), disabled: off,
          onclick: () => this.resetHistory() }, DEMO.reset.ok),
        h("button", { type: "button", class: "demo-link", disabled: this.resetting,
          onclick: () => { this.resetConfirm = false; this.render(); fitPhoneSmooth(); } }, DEMO.reset.cancel)));
  },
  async resetHistory() {
    if (play.running || this.resetting) return;
    this.resetting = true; this.render();
    try {
      const r = await fetch("/demo/reset", { method: "POST", headers: { Accept: "application/json" } });
      let data = null;
      try { data = await r.json(); } catch { /* empty */ }
      if (!r.ok) {
        const msg = data && (typeof data.detail === "string" ? data.detail : data.message || (data.detail && data.detail.message) || data.error);
        throw new Error(msg || `Reset failed (${r.status})`);
      }
    } catch (e) {
      this.resetting = false; this.render(); toast(e.message || String(e), true); return;
    }
    this.resetting = false; this.resetConfirm = false;
    this.feed = []; this.saveFeed();
    play.caption = null;
    client.reset();
    if (client.customerId) await client.setCustomer(client.customerId);
    await this.loadCustomers(this.query);
    Object.assign(operator, { selectedId: null, detail: null, caseLog: [], decision: null, comment: "", seen: null, parties: {}, drawer: null });
    if (operator.active) await operator.refresh(); else operator.render(true);
    this.render();
    toast(DEMO.reset.done);
  },

  // "More tools": one disclosure at the bottom holding everything a live presentation doesn't need. The body is
  // rebuilt on every render, so the toggle flips the classes of the node on screen (that is what animates) and the
  // state is kept in demo.more for the next rebuild.
  moreView(...kids) {
    const open = this.more;
    const inner = h("div", { class: "demo-more-inner", id: "demo-more-inner" }, ...kids);
    const wrap = h("div", { class: "demo-more-wrap" }, inner);
    inner.inert = !open;
    const btn = h("button", { type: "button", class: "demo-more-head", "aria-expanded": open ? "true" : "false",
      "aria-controls": "demo-more-inner" }, h("span", { class: "demo-adv-title" }, DEMO.more), h("span", { class: "demo-adv-hint" }, DEMO.moreHint));
    const sec = h("section", { class: "demo-more" + (open ? " open" : "") }, btn, wrap);
    btn.addEventListener("click", () => {
      this.more = !this.more;
      sec.classList.toggle("open", this.more);
      btn.setAttribute("aria-expanded", this.more ? "true" : "false");
      inner.inert = !this.more;
      if (this.more) setTimeout(() => { if (sec.isConnected) motion.scroll(sec); }, reducedMotion.matches ? 0 : 260);
    });
    return sec;
  },

  // One customer row: name, age and occupation, segment, the main account's balance, the number of payees — all
  // from GET /demo/customers (the bank's database). Picking one switches the phone to them.
  customerRow(q) {
    return pick(h("button", { type: "button", role: "radio", class: "demo-crow" + (q.pinned ? " pinned" : ""),
      title: q.full_name + " · " + q.customer_id, "data-customer": q.customer_id,
      "aria-checked": q.customer_id === client.customerId ? "true" : "false", onclick: () => client.setCustomer(q.customer_id) },
      h("span", { class: "demo-crow-main" },
        h("strong", {}, q.full_name),
        h("small", {}, [q.age != null ? String(q.age) : null, q.occupation].filter(Boolean).join(" · ") || q.customer_id)),
      h("span", { class: "demo-crow-side" },
        h("span", { class: "demo-crow-bal" }, q.balance == null ? "—" : money(q.balance, q.currency).replace(/\.\d\d$/, "")),
        h("small", {}, h("span", { class: "demo-seg-tag" + (q.segment === "SME" ? " sme" : "") }, DEMO.segment(q.segment)),
          " · " + DEMO.payeesN(q.payees)))), "crow", q.customer_id, q.customer_id === client.customerId);
  },

  // Who pays, always in view: the pinned customers (the ones Play uses), plus the selected one when picked from the
  // full list under "More tools".
  pinnedView() {
    motion.age("crow", client.customerId, true);
    const rows = [...this.pinned];
    if (client.customerId && !rows.some((q) => q.customer_id === client.customerId)) {
      const cur = (this.page.items || []).find((q) => q.customer_id === client.customerId);
      if (cur) rows.push(cur);
    }
    const list = rows.length
      ? h("div", { class: "demo-plist", role: "radiogroup", "aria-label": DEMO.customer }, rows.map((q) => this.customerRow(q)))
      : h("p", { class: "demo-hint" }, DEMO.noCustomers);
    return h("section", { class: "demo-sec" }, h("h3", {}, DEMO.customer), list);
  },

  // Every customer of the bank, with search (under "More tools"). Without a query the pinned ones are left out:
  // they are already in view above.
  customersView() {
    const pg = this.page, items = pg.items || [];
    const search = h("input", { id: "demo-search", class: "demo-search", type: "search", placeholder: DEMO.search,
      value: this.query, "aria-label": DEMO.search, autocomplete: "off",
      oninput: (e) => { clearTimeout(this.searchTimer); const v = e.target.value; this.searchTimer = setTimeout(() => this.loadCustomers(v), 200); } });
    const shown = this.query ? items : items.filter((q) => !q.pinned);
    const list = shown.length
      ? h("div", { class: "demo-clist", role: "radiogroup", "aria-label": DEMO.allCustomers }, shown.map((q) => this.customerRow(q)))
      : h("p", { class: "demo-hint" }, DEMO.noCustomers);
    const more = pg.total > items.length ? h("p", { class: "demo-hint" }, DEMO.shown(items.length, pg.total)) : null;
    return h("section", { class: "demo-sec" },
      h("h3", {}, DEMO.allCustomers, h("span", { class: "demo-h3-hint" }, " · " + DEMO.ofTotal(app.customersTotal))), search, list, more);
  },

  // "Who is this": the selected customer as a payer, only from the bank's data (profile.payer).
  whoView() {
    const p = client.persona();
    if (!p) return null;
    const s = p.payer || {};
    const kv = [
      s.median_amount != null ? [DEMO.who.usual, money(s.median_amount, "EUR") + (s.p95_amount != null ? " · p95 " + money(s.p95_amount, "EUR") : "")] : null,
      s.per_month != null ? [DEMO.who.perMonth, DEMO.who.perMonthVal(s.per_month, s.payments)] : s.payments ? [DEMO.who.payments, String(s.payments)] : null,
      s.channel || s.device_platform ? [DEMO.who.channel, [s.channel && t(DEMO.channels, s.channel), s.device_platform && t(DEMO.platforms, s.device_platform)].filter(Boolean).join(" · ")] : null,
    ].filter(Boolean);
    return h("section", { class: "demo-who" },
      h("div", { class: "demo-who-top" }, h("strong", {}, p.full_name),
        h("small", {}, [p.age != null ? String(p.age) : null, p.occupation, DEMO.segment(p.segment)].filter(Boolean).join(" · "))),
      kv.length ? h("dl", { class: "demo-kv" }, kv.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))
        : h("p", { class: "demo-hint" }, DEMO.who.none));
  },

  // A new random payee: a plausible name and a valid IBAN of the chosen country that nobody in the bank's data has
  // (GET /demo/new-payee). Fills the form and turns "Payee added just now" on.
  np: { country: store.get("demo.np.country") || "LT", kind: store.get("demo.np.kind") || "person", busy: false },
  newPayeeView() {
    const opt = app.newPayee || { countries: [], kinds: [], unavailable: {} };
    if (!opt.countries.length) return null;
    const np = this.np, off = (opt.unavailable[np.country] || {});
    const why = off[np.kind];
    const select = h("select", { class: "demo-select", "aria-label": DEMO.np.country,
      onchange: (e) => { np.country = e.target.value; store.set("demo.np.country", np.country); this.render(); } },
      opt.countries.map((c) => { const o = h("option", { value: c }, c + " · " + (DEMO.countries[c] || c)); o.selected = c === np.country; return o; }));
    const kinds = h("div", { class: "demo-seg demo-np-kinds", role: "radiogroup", "aria-label": DEMO.np.kind },
      opt.kinds.map((k) => h("button", { type: "button", role: "radio", "aria-checked": np.kind === k ? "true" : "false",
        title: off[k] || "", class: off[k] ? "off" : "",
        onclick: () => { np.kind = k; store.set("demo.np.kind", k); this.render(); } }, DEMO.np.kinds[k] || k)));
    return h("section", { class: "demo-sec" },
      h("div", { class: "demo-np" }, select,
        h("button", { type: "button", class: "demo-btn", disabled: !!why || np.busy, onclick: () => this.generatePayee() },
          np.busy ? "…" : DEMO.np.generate)),
      kinds, why ? h("p", { class: "demo-hint demo-hint-warn" }, why) : null);
  },
  async generatePayee() {
    const np = this.np;
    np.busy = true; this.render();
    try {
      const r = await call("/demo/new-payee?" + new URLSearchParams({ country: np.country, kind: np.kind }), "GET");
      client.fillPayee(r.name, r.iban, true);
      toast(DEMO.np.done(r.name, r.institution_type));
    } catch (e) { toast(e.message, true); }
    finally { np.busy = false; this.render(); }
  },

  // What happened this session: every attempt, newest first — customer → payee, amount, the core's decision.
  feed: (() => { try { return JSON.parse(sessionStorage.getItem("demo.feed") || "[]"); } catch { return []; } })(),
  addAttempt(entry) {
    this.feed.unshift(entry);
    this.feed.length = Math.min(this.feed.length, 30);
    this.saveFeed();
  },
  track(p) {
    const e = p && this.feed.find((x) => x.id === p.payment_id);
    if (!e || (e.status === p.status && e.decision === (p.decision || null))) return;
    e.status = p.status; e.decision = p.decision || null;
    this.saveFeed();
  },
  saveFeed() { try { sessionStorage.setItem("demo.feed", JSON.stringify(this.feed)); } catch { /* not remembered */ } },
  feedView() {
    if (!this.feed.length) return null;
    return h("section", { class: "demo-sec" },
      h("h3", {}, h("span", { class: "demo-h3-hint" }, DEMO.feed.hint),
        h("button", { type: "button", class: "demo-link demo-h3-act", onclick: () => { this.feed = []; this.saveFeed(); this.render(); } }, DEMO.feed.clear)),
      h("ol", { class: "demo-feed" }, this.feed.map((e) => h("li", { class: "tone-" + (RESULT_TONE[e.status] || "grey") },
        h("i", { class: "demo-tone", "aria-hidden": "true" }),
        h("span", { class: "demo-feed-who" }, h("strong", {}, e.customer), " → " + e.payee),
        h("span", { class: "demo-feed-amt" }, money(e.amount, e.currency).replace(/\.00$/, "")),
        h("span", { class: "demo-feed-res" },
          e.decision ? DEMO.core(e.decision) : e.status === "PASSED_UNSCREENED" ? DEMO.coreUnscreened : "—",
          e.status ? " · " + t(STATUS, e.status) : "")))));
  },

  // Templates applied to the selected customer; one their data can't fill is greyed out with the reason.
  scenariosView() {
    const p = client.persona(), cur = client.templateKey;
    motion.age("scn", cur, true);  // no scenario is a state too: picking the same one again shows the pick
    const list = ((p && p.templates) || []).map((tpl) => {
      if (!tpl.available) return h("button", { type: "button", class: "demo-scn off", disabled: true, title: tpl.reason || "" },
        h("span", { class: "demo-scn-top" }, h("strong", {}, tpl.label)),
        h("span", { class: "demo-scn-flags off" }, tpl.reason || ""));
      const fm = tpl.form, sig = fm.signals || {};
      const risky = !client.payeeStatus(fm.iban).known || SIGNAL_KEYS.some((k) => k !== "payee_added_in_session" && sig[k]);
      return pick(h("button", { type: "button", class: "demo-scn" + (cur === tpl.key ? " active" : ""), "data-template": tpl.key,
        "aria-pressed": cur === tpl.key ? "true" : "false", onclick: () => client.applyTemplate(tpl) },
        h("span", { class: "demo-scn-top" },
          h("strong", {}, tpl.label),
          h("small", {}, money(fm.amount, "EUR").replace(/\.00$/, ""))),
        h("span", { class: "demo-scn-payee" }, fm.name),
        h("span", { class: "demo-scn-flags" + (risky ? " risky" : "") }, templateFlags(tpl))), "scn", tpl.key, cur === tpl.key);
    });
    const noAcc = p && !p.account ? h("p", { class: "demo-hint" }, DEMO.noAccount) : null;
    return h("section", { class: "demo-sec" }, h("h3", {}, DEMO.scenarios, h("span", { class: "demo-h3-hint" }, " · " + DEMO.scenariosHint)),
      noAcc, h("div", { class: "demo-list" }, list));
  },

  // The payee now in the form: known or new for this customer (recomputed on every change of IBAN or customer).
  payeeView() {
    const f = client.form;
    if (normIban(f.iban).length < 15) return h("div", { class: "demo-payee idle" }, DEMO.payeeLine + ": " + DEMO.noPayee);
    const st = client.payeeStatus(f.iban);
    return h("div", { class: "demo-payee " + (st.known ? "known" : "new") }, DEMO.payeeLine + ": ", h("strong", {}, payeeText(f.iban, true)));
  },

  // The bank's side of the service sync: when the service took the export.
  syncView() {
    const s = this.sync || (app.sync || null);
    if (!s) return null;
    const at = (iso) => new Date(iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
    const text = s.skipped ? DEMO.sync.skipped : !s.export ? DEMO.sync.off
      : s.loaded_at ? DEMO.sync.loaded(s.customers, at(s.loaded_at)) : DEMO.sync.never;
    return h("p", { class: "demo-sync" + (s.loaded_at ? " ok" : "") }, text);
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
    const toggles = SIGNAL_KEYS.map((k) => h("label", { class: "demo-toggle" },
      h("span", {}, DEMO.signalNames[k]),
      h("input", { type: "checkbox", role: "switch", checked: f.signals[k],
        onchange: (e) => { f.signals[k] = e.target.checked; client.manual[k] = true; } })));
    const d = h("details", { class: "demo-adv" },
      h("summary", {}, h("span", { class: "demo-adv-title" }, DEMO.advanced), h("span", { class: "demo-adv-hint" }, DEMO.advancedHint)),
      section(DEMO.signals, h("p", { class: "demo-hint" }, DEMO.autoHint), toggles),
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

// Customer names for the operator screen: the bank's own data (GET /demo/customers/{id}), fetched once per id.
const custNames = {};
function custLabel(id) {
  if (!id) return null;
  if (!(id in custNames)) {
    custNames[id] = null;
    call("/demo/customers/" + encodeURIComponent(id), "GET")
      .then((p) => { custNames[id] = (p && (p.full_name || p.name)) || null; if (custNames[id]) operator.render(true); })
      .catch(() => {});
  }
  const name = custNames[id];
  return name ? h("span", { title: id }, name) : h("span", {}, id);
}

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
    this.busyOp = "assign";
    await this.run(() => opApi("POST", `/v1/cases/${encodeURIComponent(this.selectedId)}/assign`, { assignee: this.name }),
      "Case is yours.");
  },

  async resolve() {
    if (!this.decision) { toast("Pick a decision first.", true); return; }
    const body = { decision: this.decision, comment: this.comment.trim() };
    this.busyOp = "resolve";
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
    finally { this.busy = false; this.busyOp = null; await this.refresh(); this.render(true); }
  },

  render(force) {
    const root = $("#operator");
    const listKey = JSON.stringify([this.cases, this.log, this.filters, this.selectedId, this.err, this.name,
      this.unscreened, this.health, this.drawer]);
    const cardKey = JSON.stringify([this.detail, this.caseLog, this.busy, this.decision, this.detailsOpen]);
    const typing = document.activeElement && root.contains(document.activeElement) &&
      ["TEXTAREA", "INPUT"].includes(document.activeElement.tagName);
    if (!force && listKey === this.lastList && cardKey === this.lastCard) return;
    if (!force && typing) return; // don't wipe what the operator is typing; next tick will catch up
    this.lastList = listKey; this.lastCard = cardKey;
    // a rebuild keeps where the queue and the open case were scrolled to (another case opens at its top)
    const oldQ = root.querySelector(".queue"), oldC = root.querySelector(".card"), oldD = root.querySelector(".drawer-body");
    const qTop = oldQ ? oldQ.scrollTop : 0, cTop = oldC && this.renderedId === this.selectedId ? oldC.scrollTop : 0;
    const dTop = oldD ? oldD.scrollTop : 0;
    root.replaceChildren(...[this.head(), this.unscreenedBanner(),
      h("div", { class: "console-body" }, this.queue(), this.card()), this.drawerView()].filter(Boolean));
    const q = root.querySelector(".queue"), c = root.querySelector(".card"), d = root.querySelector(".drawer-body");
    if (q) q.scrollTop = qTop;
    if (c) c.scrollTop = cTop;
    if (d) d.scrollTop = dTop;
    this.renderedId = this.selectedId;
  },

  // A case the queue has not shown before comes in with a short highlight. The queue on first load, and old cases
  // that a filter brings into view, stay still.
  seen: null,
  isNew(c) {
    if (!this.seen) return Infinity;
    if (!this.seen.has(c.case_id)) {
      const fresh = Date.now() - new Date(c.created_at).getTime() < 120000;
      this.seen.set(c.case_id, fresh ? performance.now() : -Infinity);
    }
    return performance.now() - this.seen.get(c.case_id);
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
    const un = this.unscreened && this.unscreened.total;
    return h("div", { class: "console-head" },
      h("h1", {}, "Fraud operations"),
      h("div", { class: "field" }, h("span", { class: "label" }, "Status"),
        sel("status", [["", "All"], ["OPEN", "Open"], ["IN_PROGRESS", "In progress"], ["RESOLVED", "Resolved"]])),
      h("div", { class: "field" }, h("span", { class: "label" }, "Type"),
        sel("kind", [["", "All"], ...Object.entries(CASE_KINDS)])),
      h("label", { class: "check small" }, h("input", { type: "checkbox", checked: this.filters.mine,
        onchange: (e) => { this.filters.mine = e.target.checked; this.refresh(); } }), "Mine only"),
      this.err ? h("span", { class: "badge badge-red" }, this.err) : null,
      h("div", { class: "head-tools" },
        un ? h("button", { type: "button", class: "tool-btn warn", title: UNSCREENED.list(un),
          onclick: () => this.openDrawer("unscreened") }, OP_UI.unscreened, h("span", { class: "tool-count" }, String(un))) : null,
        h("button", { type: "button", class: "tool-btn", onclick: () => this.openDrawer("activity") },
          OP_UI.activity, h("span", { class: "tool-count" }, String(this.log.length))),
        h("div", { class: "who" }, h("span", { class: "who-label" }, "Signed in as "),
          h("strong", { title: "Set on the server (DEMO_OPERATOR_NAME)" }, this.name))));
  },

  // Activity / Unscreened: a panel sliding in from the right over the work area. X, Esc or a click outside closes it.
  drawer: null,
  openDrawer(kind) { if (this.drawerClosing) return; this.drawer = kind; this.drawerFresh = true; this.render(true); },
  closeDrawer() {
    const el = $("#operator .drawer-wrap");
    if (!el || reducedMotion.matches) { this.drawer = null; this.render(true); return; }
    this.drawerClosing = true; el.classList.add("closing");
    setTimeout(() => { this.drawer = null; this.drawerClosing = false; this.render(true); }, 200);
  },
  drawerView() {
    if (!this.drawer) return null;
    let title, body;
    if (this.drawer === "activity") {
      title = OP_UI.activityTitle;
      body = logList(this.log, true);
    } else {
      const u = this.unscreened, items = (u && u.items) || [];
      title = UNSCREENED.list(u ? u.total : 0);
      body = items.length ? h("ul", { class: "unscreened-list" }, items.map((x) => h("li", {},
        h("span", { class: "when" }, fmtTime(x.passed_at)),
        h("span", {}, h("strong", {}, money(x.amount, x.currency)), " → ", x.creditor_name || "—", " · ",
          custLabel(x.customer_id), " · ", t(UNSCREENED.reasons, x.unscreened_reason),
          h("div", { class: "small muted" }, x.undelivered ? UNSCREENED.outcomePending : x.outcome_reported ? UNSCREENED.outcomeSent
            : x.outcome_not_sent ? (UNSCREENED.notSent[x.outcome_not_sent] || x.outcome_not_sent) : (x.outcome_error || ""))))))
        : h("p", { class: "muted small" }, UNSCREENED.empty);
    }
    const wrap = h("div", { class: "drawer-wrap" + (this.drawerFresh ? " opening" : "") + (this.drawerClosing ? " closing" : ""),
      onclick: (e) => { if (e.target === wrap) this.closeDrawer(); } },
      h("aside", { class: "drawer", role: "dialog", "aria-label": title },
        h("div", { class: "drawer-head" }, h("strong", {}, title),
          h("button", { type: "button", class: "drawer-x", "aria-label": "Close", onclick: () => this.closeDrawer() }, "×")),
        h("div", { class: "drawer-body" }, body)));
    this.drawerFresh = false;
    return wrap;
  },

  // Who pays whom, once a case's card has been loaded (the queue list itself carries no names).
  parties: {},
  partiesLine(c) {
    const p = this.parties[c.case_id] || {};
    const cust = c.customer_id || p.customer_id, payee = c.creditor_name || p.creditor_name;
    if (!cust && !payee) return null;
    return [cust ? custLabel(cust) : "—", " → ", payee || "—"];
  },

  queue() {
    const head = h("div", { class: "queue-head" }, "Cases", h("span", { class: "queue-count" }, String(this.total)));
    const firstLoad = !this.seen;
    if (firstLoad) this.seen = new Map(this.cases.map((c) => [c.case_id, -Infinity]));
    if (!this.cases.length) return h("div", { class: "queue" }, head, h("div", { class: "empty" },
      h("div", { class: "empty-icon", "aria-hidden": "true" }, "✓"), h("strong", {}, "No cases."),
      h("span", { class: "small" }, "Send a risky transfer from the client screen.")));
    return h("div", { class: "queue" }, head, this.cases.map((c) => {
      const mule = c.kind === "MULE_ALERT";
      const parties = mule ? null : this.partiesLine(c);
      const sub = [mule ? caseLine(c) : (c.scam_type_guess && c.scam_type_guess !== "UNKNOWN" ? t(SCAM_TYPES, c.scam_type_guess) : null),
        ago(c.created_at)].filter(Boolean).join(" · ");
      const el = h("div", { class: "queue-item" + (c.case_id === this.selectedId ? " selected" : "") + (c.status === "RESOLVED" ? " resolved" : ""),
        onclick: () => this.select(c.case_id), role: "button", tabindex: "0", "data-case": c.case_id,
        onkeydown: (e) => { if (e.key === "Enter") this.select(c.case_id); } },
        h("div", { class: "qi-row" }, kindBadge(c), h("span", { class: "title" }, t(CASE_KINDS, c.kind)),
          mule ? null : h("span", { class: "qi-amount" }, money(c.amount, c.currency))),
        parties ? h("div", { class: "qi-parties" }, parties) : null,
        h("div", { class: "qi-row qi-meta" }, h("span", { class: "meta" }, sub),
          // the status chip fades when the case moves on (Open → In progress → Resolved)
          motion.enter(statusBadge(c.status), "qstatus:" + c.case_id, c.status + "|" + (c.assignee || ""), { quiet: true, cls: "swap", window: 300 })));
      const dt = this.isNew(c);
      if (dt < 1800 && !reducedMotion.matches) { el.classList.add("arrive"); el.style.setProperty("--elapsed", Math.round(dt) + "ms"); }
      return el;
    }));
  },

  detailsOpen: false,
  card() {
    if (!this.detail || !this.selectedId) return h("div", { class: "card" }, h("div", { class: "empty card-empty" },
      h("div", { class: "empty-icon", "aria-hidden": "true" }, "☰"), h("strong", {}, "Pick a case from the queue."),
      h("span", { class: "small" }, "Held payments, alarming answers, speed-up requests and mule alerts land here.")));
    const c = this.detail.case, p = this.detail.payment, card = this.detail.card;
    if (card) this.parties[c.case_id] = { customer_id: card.customer_id, creditor_name: card.creditor_name };
    const resolved = c.status === "RESOLVED";
    const kv = (pairs) => h("dl", { class: "kv" }, pairs.filter(Boolean).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v ?? "—")]));
    const reasons = ((card && card.reasons) || c.reasons || []).map(reasonInfo);
    const maxW = Math.max(0.0001, ...reasons.map((r) => Math.abs(r.weight || 0)));
    const isPay = c.subject === "PAYMENT";

    // summary: amount + who → whom, then one quiet line; status chips on the right
    const amount = isPay ? (card ? money(card.amount, card.currency) : money(c.amount, c.currency)) : null;
    const who = isPay ? [card ? custLabel(card.customer_id) : null, card && card.creditor_name ? card.creditor_name : null] : [];
    const line2 = [
      c.scam_type_guess && c.scam_type_guess !== "UNKNOWN" ? t(SCAM_TYPES, c.scam_type_guess) : null,
      card ? (t(ACTIONS, card.applied_action) + (card.mode === "SHADOW" ? " (shadow)" : "")).toLowerCase() : null,
      fmtTime(c.created_at),
      c.assignee ? c.assignee : "unassigned",
    ].filter(Boolean).join(" · ");
    const parts = [
      h("div", { class: "card-head" },
        h("div", { class: "card-sum" },
          h("h2", {}, t(CASE_KINDS, c.kind)),
          isPay ? h("div", { class: "sum-main" }, h("span", { class: "sum-amount" }, amount),
            (who[0] || who[1]) ? h("span", { class: "sum-who" }, who[0] || "—", " → ", who[1] || "—") : null)
            : h("div", { class: "sum-main" }, h("span", { class: "sum-who" }, caseLine(c))),
          h("div", { class: "sum-line" }, line2)),
        h("div", { class: "badges" },
          motion.enter(statusBadge(c.status), "cstatus:" + c.case_id, c.status, { quiet: true, cls: "swap", window: 300 }),
          p && p.status !== c.status ? motion.enter(statusBadge(p.status), "pstatus:" + p.payment_id, p.status, { quiet: true, cls: "swap", window: 300 }) : null)),
    ];
    if (card && card.notify_trusted_contact) parts.push(h("p", { class: "note" },
      "The core suggests contacting the client's trusted contact. Nobody has been notified automatically."));

    parts.push(h("h3", {}, "Why the core flagged it"));
    parts.push(reasons.length ? h("ul", { class: "rlist" }, reasons.map((r) => h("li", {},
      h("div", {}, r.text),
      h("div", { class: "bar", title: (r.code || "") + (r.weight != null ? ` · weight ${r.weight.toFixed(2)}` : "") },
        h("span", { style: `width:${Math.round((Math.abs(r.weight || 0) / maxW) * 100)}%` })))))
      : h("p", { class: "muted small" }, "No reasons."));

    if (card && (card.answers || []).length) {
      parts.push(h("h3", {}, "Client answers"));
      const qText = (id) => QUESTIONS[id] || ((card.questions || []).find((q) => q.question_id === id) || {}).text || id;
      parts.push(h("ul", { class: "rlist" }, card.answers.map((a) => h("li", { style: "grid-template-columns:1fr auto" },
        h("div", {}, qText(a.question_id)), h("strong", {}, OPTIONS[a.value] || a.value)))));
    }

    parts.push(h("h3", {}, "Decision"));
    if (resolved) {
      const r = c.resolution || {};
      parts.push(h("div", { class: "note note-green" }, `${t(DECISIONS, r.decision)} — by ${r.operator || "?"}, ${fmtTime(r.at)}`,
        r.comment ? h("div", { class: "small", style: "margin-top:4px" }, "“" + r.comment + "”") : null));
    } else {
      const mine = c.assignee === this.name;
      const spin = (op) => (this.busy && this.busyOp === op ? " is-busy" : "");
      const box = [];
      if (!mine) box.push(h("div", { class: "take-row" },
        h("button", { class: "btn btn-sm" + spin("assign"), "data-op": "assign", disabled: this.busy, onclick: () => this.assign() },
          c.assignee ? `Take over from ${c.assignee}` : "Take case"),
        h("span", { class: "muted small" }, c.assignee ? "" : "Take the case to work on it.")));
      motion.age("decision", this.selectedId + ":" + this.decision, true);
      box.push(h("div", { class: "decisions" }, (DECISIONS_BY_KIND[c.kind] || []).map((d) =>
        pick(h("button", { class: "decision" + (this.decision === d ? " active" : ""), type: "button", "data-decision": d,
          onclick: () => { this.decision = d; this.render(true); } }, t(DECISIONS, d)), "decision", this.selectedId + ":" + d, this.decision === d))));
      if (c.kind === "REVIEW_REQUEST") box.push(h("p", { class: "muted small" },
        "Call the client first. Scammers coach victims to push support — never release just because they insist."));
      box.push(h("div", { class: "field" },
        h("textarea", { rows: 2, maxlength: 2000, placeholder: "Comment (what you checked, who you spoke to)",
          oninput: (e) => { this.comment = e.target.value; } }, this.comment)));
      box.push(h("div", {}, h("button", { class: "btn btn-sm" + spin("resolve"), "data-op": "resolve", disabled: this.busy || !this.decision,
        onclick: () => this.resolve() }, "Save decision")));
      parts.push(h("div", { class: "decision-box" }, box));
    }

    // Details: everything technical, folded by default
    const core = card ? card.core_decision : c.core_decision;
    const applied = card ? card.applied_action : null;
    const det = [];
    det.push(kv([
      ["Case", c.case_id],
      isPay ? ["Payment", c.payment_id] : null,
      ["Priority", "P" + c.priority],
      ["Assignee", c.assignee || "nobody"],
      ["Opened", fmtTime(c.created_at)],
      ["Event time", fmtTime(c.event_time)],
      c.risk_score != null ? ["Risk score", c.risk_score.toFixed(2)] : null,
      c.mule_score != null ? ["Mule score", c.mule_score.toFixed(2)] : null,
      card && card.creditor_iban_masked ? ["Payee account", [card.creditor_iban_masked, card.creditor_country].filter(Boolean).join(" · ")] : null,
      core && applied && core !== applied ? ["Core decision", t(ACTIONS, core)] : null,
      core && applied && core !== applied ? ["Applied", t(ACTIONS, applied) + (card.mode === "SHADOW" ? " (shadow)" : "")] : null,
      core && !applied ? ["Core decision", t(ACTIONS, core)] : null,
      card && card.confirm_from ? ["Can confirm from", fmtTime(card.confirm_from)] : null,
      card && card.expires_at ? ["Deadline", fmtTime(card.expires_at)] : null,
      !isPay ? ["Account", c.account_id] : null,
      !isPay ? ["Alert", c.alert_id] : null,
      !isPay ? ["Recommended", c.recommended_action] : null,
      !isPay ? ["Linked victim payments", (c.linked_victims || []).length] : null,
      card && !(card.answers || []).length ? ["Client answers", card.flow_id ? "No answers yet." : "No questions were asked."] : null,
    ]));
    if (card) {
      det.push(h("h4", {}, "Payment history"));
      det.push((card.history || []).length
        ? h("ul", { class: "loglist" }, card.history.map((e) => h("li", {},
            h("span", { class: "when" }, fmtTime(e.at)),
            h("span", {}, EVENTS[e.event] || e.event, e.operator ? [" · ", h("strong", {}, e.operator)] : null,
              " → ", statusBadge(e.status)))))
        : h("p", { class: "muted small" }, "Nothing yet."));
    }
    det.push(h("h4", {}, "Case activity"));
    det.push(logList(this.caseLog, false));
    const d = h("details", { class: "card-details" }, h("summary", {}, "Details"), ...det);
    d.open = this.detailsOpen;
    d.addEventListener("toggle", () => { this.detailsOpen = d.open; });
    parts.push(d);
    // another case opened: its content fades in; the same case re-rendered (poll, busy) stays still
    return motion.enter(h("div", { class: "card" }, parts), "card", this.selectedId, { window: 400 });
  },
};

document.addEventListener("keydown", (e) => { if (e.key === "Escape" && operator.drawer) operator.closeDrawer(); });

function logList(items, withCase) {
  if (!items || !items.length) return h("p", { class: "muted small" }, "Nothing yet.");
  return h("ul", { class: "loglist" }, items.map((e) => h("li", {},
    h("span", { class: "when" }, fmtTime(e.at)),
    h("span", {}, h("strong", {}, e.operator), " ", LOG_ACTIONS[e.action] || e.action,
      withCase && (e.case_id || e.payment_id) ? h("span", { class: "muted small" }, " · " + (e.case_id || e.payment_id)) : null,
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
// Play demo: the story played on the live stand by the app itself, through the same methods the presenter's
// clicks call (client.setCustomer, applyTemplate, send, act, operator.select / assign / resolve). Every action
// waits for its real result (at most PLAY_TIMEOUT_MS), then a pause to read the screen. Stop ends it after the
// request in flight. ?play=1 starts it after the page loads.
// ---------------------------------------------------------------------------

const PLAY_STEPS = 5;
const PLAY_READ_MS = 3400;       // to read a screen after its result (its entrance takes ~0.6 s of it)
const PLAY_QUESTIONS_MS = 5200;  // to read the questions and pick the answers one by one before submitting
const PLAY_BEAT_MS = 1200;       // between two actions on one screen (a form filled, a case opened)
const PLAY_POINT_MS = 650;       // what is about to be pressed is highlighted this long first
const PLAY_INTRO_MS = 3500;      // the intro caption, before anything is pressed
const PLAY_TIMEOUT_MS = 20000;   // one action and its result
const PLAY_PASSING = new Set(["ALLOWED", "PASSED_UNSCREENED", "CONFIRMED"]);
const PLAY_ALARMING = ["bank_police_support", "safe_or_new_account", "promised_income_or_recovery", "remote_access",
  "online_only", "new_details_by_message"];
const PLAY_ANSWERS = { called_by: "bank_police_support", purpose: "safe_or_new_account" };
class PlayStop extends Error {}
class PlayFail extends Error {}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Answers for the questions the service sent: the alarming option where the story has one (the call, the purpose),
// else the first (neutral) option; if none of those exists, an alarming option in up to two questions.
function playAnswers(qs) {
  const ans = {};
  let alarming = 0;
  for (const q of qs) {
    const opts = q.options || [], pref = PLAY_ANSWERS[q.question_id];
    if (pref && opts.includes(pref)) { ans[q.question_id] = pref; alarming++; } else if (opts.length) ans[q.question_id] = opts[0];
  }
  if (!alarming) {
    for (const q of qs) {
      if (alarming >= 2) break;
      const o = (q.options || []).find((x) => PLAY_ALARMING.includes(x));
      if (o) { ans[q.question_id] = o; alarming++; }
    }
  }
  return ans;
}

const play = {
  running: false,
  stopping: false,
  paused: false,
  speed: store.get("demo.playSpeed") === "0.5" ? 0.5 : 1,  // 0.5×: every wait of the show takes twice as long
  caption: null,  // {n, title, text, tone: run | done | info | error}

  say(n, title, text, tone) { this.caption = { n, title, text, tone: tone || "run" }; demo.render(); fitPhoneSmooth(); },
  // Presentation only: before the show presses something, the viewer sees what (a soft ring, scrolled into view).
  // Nothing waits on it; what is not on screen (a folded panel) is skipped without a pause.
  async point(el) {
    this.check();
    if (!el || !el.isConnected || !el.offsetParent) return;
    motion.scroll(el);
    el.classList.add("play-point");
    try { await this.wait(PLAY_POINT_MS); } finally { el.classList.remove("play-point"); }
  },
  stop() { if (this.running && !this.stopping) { this.stopping = true; demo.render(); } },
  check() { if (this.stopping) throw new PlayStop(); },
  togglePause() { if (this.running && !this.stopping) { this.paused = !this.paused; demo.render(); } },
  toggleSpeed() { this.speed = this.speed < 1 ? 1 : 0.5; store.set("demo.playSpeed", String(this.speed)); demo.render(); },
  // Every delay of the show goes through here: ms at 1×, doubled at 0.5× (switchable mid-wait); while paused the
  // clock does not move and it does not resolve; Stop ends it at once. wait(0) is a safe point: it holds while paused.
  async wait(ms) {
    let done = 0, last = Date.now();
    for (;;) {
      this.check();
      const now = Date.now();
      if (!this.paused) done += (now - last) * this.speed;
      last = now;
      if (done >= ms && !this.paused) return;
      await sleep(this.paused ? 120 : Math.min(120, Math.max(10, (ms - done) / this.speed)));
    }
  },
  // One action: its own errors come back as "<what> failed: …"; no result within PLAY_TIMEOUT_MS is an error too.
  async step(what, fn) {
    await this.wait(0);  // a paused show holds here, before the next request
    let timer;
    try {
      return await Promise.race([fn(), new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error(DEMO.play.timeout(PLAY_TIMEOUT_MS / 1000))), PLAY_TIMEOUT_MS);
      })]);
    } catch (e) {
      if (e instanceof PlayStop || e instanceof PlayFail) throw e;
      throw new PlayFail(DEMO.play.failed(what, e.message));
    } finally { clearTimeout(timer); }
  },
  // Poll until fn() gives something truthy; transient request errors are retried until the deadline.
  async until(fn) {
    const end = Date.now() + PLAY_TIMEOUT_MS;
    let last = null;
    while (Date.now() < end) {
      this.check();
      try { const v = await fn(); if (v) return v; } catch (e) { last = e; }
      await sleep(400);
    }
    throw new Error(last ? last.message : DEMO.play.timeout(PLAY_TIMEOUT_MS / 1000));
  },
  // Side by side when the window is wide enough, else the tab the step is about.
  show(v) {
    const target = window.matchMedia("(max-width: 960px)").matches ? v : "both";
    if (location.hash !== "#" + target) location.hash = target;
    setView();
  },

  async start() {
    if (this.running) return;
    if (client.busy || operator.busy) { toast(DEMO.play.busy, true); return; }
    this.running = true; this.stopping = false; this.paused = false;
    const saved = { hash: location.hash, filters: { ...operator.filters }, open: demo.open };
    document.body.classList.add("demo-playing");
    demo.open = false;  // folded strip: the phone stays in view
    operator.filters = { status: "", kind: "", mine: false };  // the case must be visible in the queue
    try {
      await this.story();
      this.say(0, DEMO.play.doneTitle, app.fake ? DEMO.play.doneFake : DEMO.play.done, "done");
    } catch (e) {
      if (e instanceof PlayStop) this.say(0, DEMO.play.stoppedTitle, DEMO.play.stopped, "info");
      else this.say(0, DEMO.play.errorTitle, e instanceof PlayFail ? e.message : DEMO.play.failed(DEMO.play.title, e.message), "error");
    } finally {
      this.running = false; this.stopping = false; this.paused = false;
      document.body.classList.remove("demo-playing");
      operator.filters = saved.filters;
      demo.open = saved.open;
      if (location.hash !== saved.hash) {
        if (saved.hash) location.hash = saved.hash;
        else history.replaceState(null, "", location.pathname + location.search);
      }
      setView();
      demo.render(); fitPhoneSmooth();
    }
  },

  async customer(id) {
    await this.step(DEMO.play.loading, () => this.until(() => !client.busy));
    await this.point(document.querySelector(`#demo .demo-crow[data-customer="${CSS.escape(id)}"]`));
    await this.step(DEMO.play.loading, () => client.setCustomer(id));
    if (client.customerId !== id || !client.profile) throw new PlayFail(DEMO.play.noCustomer(id));
  },
  template(key) {
    const tpl = ((client.profile && client.profile.templates) || []).find((x) => x.key === key);
    if (!tpl || !tpl.available) throw new PlayFail(DEMO.play.noTemplate(tpl ? tpl.label : key, client.profile.name, tpl && tpl.reason));
    client.applyTemplate(tpl);
    return tpl;
  },
  // "Continue" on the phone; the decision of the service is the result.
  async send(what) {
    if (!client.formReady()) throw new PlayFail(DEMO.play.formNotReady(client.profile.name));
    await this.point($("#client .screen-actions .btn[type=submit]"));
    await this.step(what, async () => {
      await client.send();
      if (!client.payment) throw new Error(client.error || DEMO.play.noDecision);
    });
    return client.payment;
  },
  // The open case of this payment: an alarming answer first, else the held payment.
  async findCase(pid) {
    const v = await bankApi("GET", "/v1/payments/" + encodeURIComponent(pid));
    let found = [];
    for (const id of (v && v.case_ids) || []) {
      try {
        const d = await opApi("GET", "/v1/cases/" + encodeURIComponent(id));
        if (d && d.case && d.case.status !== "RESOLVED") found.push(d.case);
      } catch { /* not there yet */ }
    }
    if (!found.length) {
      const page = await opApi("GET", "/v1/cases?limit=100");
      found = ((page && page.items) || []).filter((c) => c.payment_id === pid && c.status !== "RESOLVED");
    }
    const best = found.find((c) => c.kind === "ALARMING_ANSWER") || found.find((c) => c.kind === "PAYMENT_HOLD") || found[0];
    return best ? best.case_id : null;
  },

  async story() {
    const P = DEMO.play;
    const page = await this.step(P.loading, () => call("/demo/customers?" + new URLSearchParams({ q: "", limit: "100" }), "GET"));
    const pinned = ((page && page.items) || []).filter((q) => q.pinned);
    if (pinned.length < 2) throw new PlayFail(P.needPinned);

    // 0. Intro: nothing is pressed yet, the audience sees the starting screen.
    this.say(0, P.introTitle, P.intro);
    await this.wait(PLAY_INTRO_MS);

    // 1. A usual payment passes.
    this.say(1, P.t1, P.s1);
    this.show("client");
    await this.customer(pinned[0].customer_id);
    await this.point(document.querySelector('#demo .demo-scn[data-template="usual"]'));
    this.template("usual");
    await this.wait(PLAY_BEAT_MS);
    let pay = await this.send(P.t1);
    if (!PLAY_PASSING.has(pay.status)) throw new PlayFail(P.usualStopped(t(STATUS, pay.status)));
    await this.wait(PLAY_READ_MS);

    // 2. "Safe account" call to a fresh payee (a new one every run: step 4 puts the payee on the watchlist).
    this.say(2, P.t2, P.s2);
    await this.point(document.querySelector('#demo .demo-scn[data-template="safe_account"]'));
    const tpl = this.template("safe_account");
    const np = await this.step(P.newPayee, () => call("/demo/new-payee?" + new URLSearchParams({ country: "CY", kind: "person" }), "GET"));
    if (!np || !np.iban || !np.name) throw new PlayFail(P.failed(P.newPayee, P.noDecision));
    client.fillPayee(np.name, np.iban, true);
    // the template's story stays: the call and the pasted IBAN, its amount; only the payee is new
    client.form.signals = { ...SIGNALS_OFF, ...((tpl.form && tpl.form.signals) || {}), payee_added_in_session: true };
    client.form.vop = (tpl.form && tpl.form.vop) || "MATCH";
    client.manual = { payee_added_in_session: true };
    client.render();
    await this.wait(PLAY_BEAT_MS);
    pay = await this.send(P.t2);
    if (PLAY_PASSING.has(pay.status) || pay.status === "WARNED") throw new PlayFail(P.letThrough);
    await this.wait(PLAY_READ_MS);

    // 3. Questions: the answers of someone coached by the caller.
    const qs = (pay.can_answer && pay.show && pay.show.questions) || [];
    if (pay.status === "HOLD" || !qs.length) {
      this.say(3, P.t3, pay.status === "HOLD" ? P.s3held : P.s3none);
      await this.wait(PLAY_READ_MS);
    } else {
      this.say(3, P.t3, P.s3);
      // the answers are picked one by one, the way the customer would tap them; all are in before "Submit"
      // in show time (paused and slowed time does not count): what the picks took is left out of the reading pause
      const answers = playAnswers(qs), picks = 700 + Object.keys(answers).length * (PLAY_POINT_MS + 500);
      const q = document.querySelector("#client fieldset.question");
      if (q) motion.scroll(q, "start");
      await this.wait(700);
      for (const [qid, val] of Object.entries(answers)) {
        const input = document.querySelector(`#client input[name="${CSS.escape("q_" + qid)}"][value="${CSS.escape(val)}"]`);
        await this.point(input && input.closest(".option"));
        client.answers[qid] = val;
        const now = input && input.isConnected ? input
          : document.querySelector(`#client input[name="${CSS.escape("q_" + qid)}"][value="${CSS.escape(val)}"]`);
        if (now) now.checked = true;
        await this.wait(500);
      }
      client.answers = answers;
      await this.wait(Math.max(600, PLAY_QUESTIONS_MS - picks));
      await this.point($('#client .btn[data-op="answers"]'));
      await this.step(P.t3, () => client.act("answers"));
      pay = client.payment;
      if (!pay) throw new PlayFail(P.failed(P.t3, P.noDecision));
      await this.wait(PLAY_READ_MS);
    }
    if (pay.status !== "HOLD") throw new PlayFail(P.notHeld(t(STATUS, pay.status)));

    // 4. The operator confirms fraud: payment rejected, payee to the watchlist.
    this.say(4, P.t4, P.s4);
    operator.drawer = null;  // an open Activity / Unscreened drawer would cover the case
    this.show("operator");
    const pid = pay.payment_id;
    const caseId = await this.step(P.findCase, () => this.until(() => this.findCase(pid)));
    // the case may reach the queue on its next poll: give it a moment so the viewer sees it arrive and opened
    for (let i = 0; i < 20 && !document.querySelector(`#operator .queue-item[data-case="${CSS.escape(caseId)}"]`); i++) await this.wait(150);
    await this.point(document.querySelector(`#operator .queue-item[data-case="${CSS.escape(caseId)}"]`));
    await this.step(P.t4, () => operator.select(caseId));
    const opened = operator.detail && operator.detail.case;
    if (!opened || opened.case_id !== caseId) throw new PlayFail(P.failed(P.findCase, caseId));
    await this.wait(PLAY_BEAT_MS);
    if (opened.assignee !== operator.name) {
      await this.point($('#operator .btn[data-op="assign"]'));
      await this.step(P.take, () => operator.assign());
      const c = operator.detail && operator.detail.case;
      if (!c || c.case_id !== caseId || c.assignee !== operator.name) throw new PlayFail(P.failed(P.take, P.seeToast));
      await this.wait(PLAY_BEAT_MS);
    }
    await this.point(document.querySelector('#operator .decision[data-decision="fraud_confirmed"]'));
    operator.decision = "fraud_confirmed";
    operator.comment = P.comment;
    operator.render(true);
    await this.wait(PLAY_BEAT_MS);
    await this.point($('#operator .btn[data-op="resolve"]'));
    await this.step(P.save, () => operator.resolve());
    const done = operator.detail && operator.detail.case;
    if (!done || done.case_id !== caseId || done.status !== "RESOLVED") throw new PlayFail(P.failed(P.save, P.seeToast));
    await this.wait(PLAY_BEAT_MS);
    this.show("client");
    await this.step(P.t4, () => this.until(async () => {
      await client.refreshNow();
      return client.payment && client.payment.payment_id === pid && client.payment.status === "REJECTED";
    }));
    await this.wait(PLAY_READ_MS);

    // 5. Network effect: another customer pays the same account, nothing suspicious about the payment itself.
    if (app.fake) {
      this.say(5, P.t5, P.s5fake, "info");
      await this.wait(PLAY_READ_MS);
      return;
    }
    this.say(5, P.t5, P.s5);
    client.templateKey = null;  // a hand-filled form: no template is applied to the new customer
    await this.customer(pinned[1].customer_id);
    Object.assign(client.form, { name: np.name, iban: np.iban, amount: "250", ref: "", type: "SEPA_CT", vop: "MATCH", scenario: "" });
    client.form.signals = { ...SIGNALS_OFF };
    client.manual = { payee_added_in_session: true };  // no signals at all, not even "payee added just now"
    client.render();
    await this.wait(PLAY_BEAT_MS);
    pay = await this.send(P.t5);
    if (PLAY_PASSING.has(pay.status)) throw new PlayFail(P.secondPassed);
    if (!((pay.show && pay.show.reasons) || []).some((r) => r && r.code === "PAYEE_ON_WATCHLIST"))
      throw new PlayFail(P.notWatchlist(t(STATUS, pay.status)));
    await this.wait(PLAY_READ_MS);
  },
};

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

(async function start() {
  try {
    const cfg = await (await fetch("/demo/config")).json();
    app.fake = !!cfg.fake;
    app.customersTotal = cfg.customers_total || 0;
    app.defaultCustomer = cfg.default_customer;
    app.operator = cfg.operator || app.operator;
    app.sandbox = !!cfg.bank_sandbox;
    app.sync = cfg.sync || null;
    app.newPayee = cfg.new_payee || null;
  } catch { toast("Can't load demo config.", true); }
  $("#fake-badge").hidden = !app.fake;
  pollHealth();
  client.render();
  const qp = new URLSearchParams(location.search);
  await demo.loadCustomers("");
  await client.setCustomer(qp.get("demo_customer") || store.get("demo.customer") || app.defaultCustomer);
  if (!client.profile && app.defaultCustomer) await client.setCustomer(app.defaultCustomer);
  demo.pollSync();
  window.addEventListener("hashchange", setView);
  // Space pauses / resumes the Play walkthrough (not while typing)
  document.addEventListener("keydown", (e) => {
    if (!play.running || e.repeat || e.code !== "Space" || e.ctrlKey || e.metaKey || e.altKey) return;
    const a = document.activeElement;
    if (a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName))) return;
    e.preventDefault();
    play.togglePause();
  });
  if (window.ResizeObserver) new ResizeObserver(fitPhone).observe($("#client-pane"));
  window.addEventListener("resize", fitPhone);
  setView();
  await demoState(qp.get("demo_state")).catch((e) => console.error(e));
  if (qp.get("play") === "1") play.start();
})();

// Screenshots only, and only with the fake guard (DEMO_FAKE=1): ?demo_state=warn|challenge|cooling_off|hold|allow|
// unscreened|confirmed|cancelled|rejected|ready|form|signals|error opens the client in that state through the normal
// requests ("unscreened": the core is down, guard lets the payment pass without screening).
// "form" fills the form with a scenario; "signals" also unfolds the demo controls, "More tools" and its "Advanced" block.
// ?demo_customer=<customer_id> picks the customer (any mode).
async function demoState(name) {
  if (!app.fake || !name) return;
  const SC = { allow: "ALLOW", unscreened: "CORE_DOWN", warn: "WARN", challenge: "CHALLENGE", cooling_off: "COOLING_OFF", hold: "HOLD",
    confirmed: "WARN", cancelled: "WARN", rejected: "HOLD", ready: "COOLING_OFF", form: "HOLD", error: "HOLD", signals: "HOLD" };
  const sc = SC[name];
  if (!sc) return;
  const TEMPLATE_FOR = { ALLOW: "usual", CORE_DOWN: "usual", WARN: "purchase", CHALLENGE: "new_iban", COOLING_OFF: "investment" };
  const tpls = (client.profile && client.profile.templates) || [];
  client.applyTemplate(tpls.find((x) => x.key === (TEMPLATE_FOR[sc] || "safe_account") && x.available) || tpls.find((x) => x.available));
  if (name === "form") return;
  if (name === "signals") { demo.open = true; demo.more = true; demo.advanced = true; demo.render(); fitPhone(); return; }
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
