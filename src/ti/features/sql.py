"""SQL feature definitions (DuckDB). The only place where features are computed.

Every query works over named relations (registered Arrow tables):

* ``customers, accounts, devices, sessions, payees, transactions, payments, labels`` —
  entities in stored form (all schema columns, missing ones are NULL);
* ``out_all`` — customers' outgoing operations (:func:`out_all_sql`);
* ``q`` — "payment + moment" queries (:data:`PAYMENT_QUERY_COLUMNS`) or ``qa`` — "account + moment".

The offline table registers whole entities, the online snapshot a slice by customer and payee
(everything that can reach a feature), so a feature has the same value in both modes.

Moment rules: a row is visible when ``known_at <= t``; a "last N" window is ``event_time`` in
(t − N, t) for payment history (the current payment is excluded) and (t − N, t] for an account
snapshot. For the "first visible event of a pair" a running minimum of ``event_time`` ordered by
``known_at`` plus an ASOF JOIN (``known_at <= t``) is used: visibility holds without a row loop.

Payee counters across all customers (payee_boc_senders_7d/30d, payee_new_senders_48h) are
window ``count(DISTINCT)`` over the IBAN event stream ordered by ``known_at``, window
[t − N, t): an event counts once it becomes known (like the incremental PayeeStats counters).
That way a popular payee (a utility company) does not blow up the join.

Customer history over HISTORY_DAYS and supplier features also avoid joining a payment with all
of the customer's events (for a customer with thousands of payments to one payee — tax office,
social insurance — that is quadratic): history uses window functions over an "events + queries"
stream (the join remains only for payments whose customer has an "in-flight" event or an own
account in the window, :func:`_ambiguous_ctes`), supplier features use accumulation by
``known_at`` and ASOF (:func:`supplier_ctes`). The former formula is
``payment_features_sql(reference=True)``; the result matches bit for bit.
"""

from __future__ import annotations

from ti.features.definitions import (
    CALL_DETECTION_PLATFORMS,
    CRYPTO_INSTITUTIONS,
    EXCLUDED_OUTCOMES,
    HISTORY_DAYS,
    MONEY_MOVEMENT_DAYS,
    NEW_SENDERS_HOURS,
    NON_TRANSFER_CATEGORIES,
    PAYEE_GROWTH_MIN_PAYMENTS,
    PAYEE_RECORD_ESTABLISHED_DAYS,
    PAYEE_REPEAT_DAYS,
    RECENT_DAYS,
    REMITTANCE_NONE,
    SAVINGS_ACCOUNT_TYPES,
    SENDERS_SHORT_DAYS,
    SPLIT_HOURS,
    b2f,
    days_between,
    div,
    hours_between,
    income_rank_sql,
    income_upper_sql,
    minutes_between,
    nz,
    remittance_group_sql,
    sql_in,
)

NAN = "'NaN'::DOUBLE"

# Columns of the q relation (payment feature query).
PAYMENT_QUERY_COLUMNS: tuple[str, ...] = (
    "payment_id",
    "customer_id",
    "debtor_account_id",
    "amount",
    "currency",
    "amount_eur",
    "iban",
    "payee_country",
    "payee_bank_code",
    "creditor_name",
    "remittance_info",
    "payment_type",
    "vop_result",
    "vop_overridden",
    "channel",
    "device_id",
    "session_id",
    "t",
    "bank_fraud_score",
    "sup_id",
    "sup_name",
)

OUT_ALL_COLUMNS: tuple[str, ...] = (
    "src",
    "ref_id",
    "customer_id",
    "account_id",
    "event_time",
    "known_at",
    "amount_eur",
    "iban",
    "country",
    "category",
    "payment_type",
    "balance_before",
    "is_own",
    "is_transfer",
    "sup_id",
    "sup_name",
    "executed",
    "device_id",
)


def out_all_sql() -> str:
    """Customers' outgoing operations: debit postings + payment orders (except cancelled/rejected).

    An "order — its posting" pair (payments.transaction_id) enters as one row: the side that
    became known first (on equal known_at — the order). The rule does not depend on the feature
    moment: at any t a recomputation over ``filter_known(t)`` picks the same side (previously the
    posting was always excluded, even while the order was not yet known — a leak from the future).
    ``is_own`` is only what the operation itself shows (category OWN_TRANSFER); "the payee is the
    customer's own account" per accounts/payees depends on the feature moment and is checked in
    queries via :func:`own_pairs_cte` (``own_since <= t``). ``is_transfer`` — a transfer to a payee
    (not CARD, not OWN_TRANSFER / CASH_WITHDRAWAL): only such rows go into customer history.
    A posting with an empty ``payment_type`` (type unknown, statements without details) is not a
    transfer (FALSE, not NULL). An empty counterparty (``iban`` NULL) joins with nothing and is not
    counted in ``count(DISTINCT)``: different postings without details do not become "one payee".
    ``sup_id`` / ``sup_name`` — hashes of the supplier's identifier and name from the operation
    itself (a posting has only the name). ``executed`` — the money definitely left: a posting or an
    order with outcome = EXECUTED (or with a link to a posting); supplier features are computed from
    it. ``device_id`` — the operation's device, if known (device_age_hours uses it to see that the
    customer has already paid from the device).
    """
    return f"""
WITH ops AS (
    SELECT 'tx' AS src, x.transaction_id AS ref_id, a.customer_id, x.account_id, x.event_time, x.known_at,
           x.amount_eur, x.counterparty_iban_hash AS iban, x.counterparty_country AS country, x.category,
           x.payment_type, x.balance_after + x.amount_eur AS balance_before,
           (coalesce(x.payment_type <> 'CARD', FALSE)
            AND coalesce(x.category, '') NOT IN {sql_in(NON_TRANSFER_CATEGORIES)}) AS is_transfer,
           NULL::VARCHAR AS sup_id, x.supplier_name_hash AS sup_name, TRUE AS executed, x.device_id
    FROM transactions x JOIN accounts a ON a.account_id = x.account_id
    WHERE x.direction = 'DEBIT'
      AND NOT EXISTS (SELECT 1 FROM payments lp WHERE lp.transaction_id = x.transaction_id
                                                AND lp.known_at <= x.known_at)
    UNION ALL
    SELECT 'pmt', p.payment_id, p.customer_id, p.debtor_account_id, p.requested_at, p.known_at,
           p.amount_eur, p.creditor_iban_hash, p.creditor_country, NULL::VARCHAR,
           p.payment_type, NULL::DOUBLE, TRUE,
           p.supplier_id_hash, p.supplier_name_hash,
           coalesce(p.outcome = 'EXECUTED' OR p.transaction_id IS NOT NULL, FALSE), p.device_id
    FROM payments p
    WHERE (p.outcome IS NULL OR p.outcome NOT IN {sql_in(EXCLUDED_OUTCOMES)})
      AND NOT EXISTS (SELECT 1 FROM transactions lx JOIN accounts la ON la.account_id = lx.account_id
                      WHERE lx.transaction_id = p.transaction_id AND lx.direction = 'DEBIT'
                        AND lx.known_at < p.known_at)
)
SELECT o.src, o.ref_id, o.customer_id, o.account_id, o.event_time, o.known_at, o.amount_eur, o.iban,
       o.country, o.category, o.payment_type, o.balance_before,
       (coalesce(o.category, '') = 'OWN_TRANSFER') AS is_own,
       o.is_transfer, o.sup_id, o.sup_name, o.executed, o.device_id
FROM ops o
"""


def own_pairs_cte() -> str:
    """CTE ``own_pairs(customer_id, iban, own_since)``: from when an IBAN is the customer's own account.

    A customer account (accounts) — from opening (``event_time``, same as accounts visibility in
    :data:`ti.features.frames.VISIBLE_FROM`); a payee with ``is_own_account`` — from ``known_at``.
    A pair is own at moment t if ``own_since <= t``.
    """
    return """own_pairs AS (
    SELECT customer_id, iban, min(s) AS own_since FROM (
        SELECT customer_id, iban_hash AS iban, event_time AS s FROM accounts WHERE iban_hash IS NOT NULL
        UNION ALL
        SELECT customer_id, iban_hash, known_at FROM payees WHERE is_own_account AND iban_hash IS NOT NULL
    ) GROUP BY ALL
)"""


def _not_own(alias: str, t: str) -> str:
    return f"({alias}.own_since IS NULL OR {alias}.own_since > {t})"


def payment_query_from_payments_sql(as_of_filter: str = "") -> str:
    """q from the payments entity (offline)."""
    where = f"WHERE {as_of_filter}" if as_of_filter else ""
    return f"""
SELECT payment_id, customer_id, debtor_account_id, amount, currency, amount_eur,
       creditor_iban_hash AS iban, creditor_country AS payee_country, creditor_bank_code AS payee_bank_code,
       creditor_name, remittance_info, payment_type, vop_result, vop_overridden, channel,
       device_id, session_id, requested_at AS t, bank_fraud_score,
       supplier_id_hash AS sup_id, supplier_name_hash AS sup_name
FROM payments {where}
"""


def _micros(*, days: int = 0, hours: int = 0) -> int:
    return (days * 86400 + hours * 3600) * 1_000_000


def _open_frame(*, days: int = 0, hours: int = 0) -> str:
    """Window frame over ORDER BY moment: events strictly in (t − N, t) — like ``event_time > t − N AND
    event_time < t`` in a join (session in UTC, a day = 24 h, precision — one microsecond)."""
    return (f"RANGE BETWEEN INTERVAL {_micros(days=days, hours=hours) - 1} MICROSECOND PRECEDING "
            "AND INTERVAL 1 MICROSECOND PRECEDING")


def supplier_ctes(*, reference: bool = False) -> str:
    """Supplier feature CTEs (need ``q``, ``ev``, ``payees_d``, ``prow``); result — ``qsup``,
    ``sib`` (payment × IBAN: count and first event), ``sagg``, ``snow``.

    An operation's supplier identifier and name come from the operation itself, otherwise from this
    customer's payee directory row for its IBAN visible at moment ``t`` (the latest with
    ``known_at <= t``). Two operations are the same supplier if both have an identifier and it
    matches; if at least one lacks it — if the normalized names match. History is all executed
    (``executed``) customer transfers before ``t``, visible at ``t``, except own accounts.

    The computation does not join a payment with the customer's whole history (for a mass payee
    that is tens of thousands of rows per payment). Events are split into classes (customer, IBAN,
    identifier, name): all events of a class share one "same supplier" and "own account" decision
    at moment ``t``. For a "payment — candidate class" pair (identifier or name match on the event
    or on the IBAN's directory row) the event count and first ``event_time`` are taken cumulatively
    by ``known_at`` (ASOF ``known_at <= t``) minus events with ``known_at <= t <= event_time`` —
    there are few of them: ``event_time = known_at = t`` or ``event_time > known_at``. The
    correction does not change the first ``event_time``: counted events are before ``t``,
    subtracted ones are not.

    ``reference=True`` — the former formula via a join with history (for tests on small data).
    """
    qsup = """qsup AS (
    SELECT q.payment_id, coalesce(q.sup_id, prow.sup_id) AS sid, coalesce(q.sup_name, prow.sup_name) AS sname
    FROM q LEFT JOIN prow ON prow.payment_id = q.payment_id
)"""
    tail = """sagg AS (
    SELECT payment_id, sum(n) AS n_pay, min(first_et) AS first_et, count(iban) AS n_ibans,
           CASE WHEN count(iban) >= 2 THEN max(first_et) FILTER (WHERE iban IS NOT NULL) END AS changed_at
    FROM sib GROUP BY payment_id
),
snow AS (SELECT DISTINCT s.payment_id FROM sib s JOIN q ON q.payment_id = s.payment_id AND s.iban = q.iban)"""
    if reference:
        return f"{qsup},\n{_supplier_join_ctes()},\n{tail}"
    return f"""{qsup},
sup_q AS (
    SELECT q.payment_id, q.customer_id, q.t, k.sid, k.sname
    FROM q JOIN qsup k ON k.payment_id = q.payment_id WHERE k.sid IS NOT NULL OR k.sname IS NOT NULL
),
sev AS (SELECT customer_id, iban, sup_id, sup_name, own_since, event_time, known_at FROM ev WHERE executed),
scls AS (
    SELECT row_number() OVER () AS cid, *
    FROM (SELECT DISTINCT customer_id, iban, sup_id, sup_name, own_since FROM sev)
),
sevc AS (
    SELECT c.cid, e.event_time, e.known_at
    FROM sev e JOIN scls c ON c.customer_id = e.customer_id AND c.iban IS NOT DISTINCT FROM e.iban
     AND c.sup_id IS NOT DISTINCT FROM e.sup_id AND c.sup_name IS NOT DISTINCT FROM e.sup_name
),
srun AS (
    SELECT cid, known_at, count(*) OVER w AS n_run, min(event_time) OVER w AS first_run
    FROM sevc WINDOW w AS (PARTITION BY cid ORDER BY known_at RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
),
skeys AS (SELECT DISTINCT customer_id, iban_hash AS iban, r.si AS si, r.sn AS sn FROM payees_d),
scand AS (
    SELECT k.payment_id, c.cid FROM sup_q k JOIN scls c ON c.customer_id = k.customer_id AND c.sup_id = k.sid
    UNION
    SELECT k.payment_id, c.cid FROM sup_q k JOIN scls c ON c.customer_id = k.customer_id AND c.sup_name = k.sname
    UNION
    SELECT k.payment_id, c.cid FROM sup_q k JOIN skeys p ON p.customer_id = k.customer_id AND p.si = k.sid
    JOIN scls c ON c.customer_id = p.customer_id AND c.iban = p.iban
    UNION
    SELECT k.payment_id, c.cid FROM sup_q k JOIN skeys p ON p.customer_id = k.customer_id AND p.sn = k.sname
    JOIN scls c ON c.customer_id = p.customer_id AND c.iban = p.iban
),
scx AS (
    SELECT s.payment_id, k.t, k.sid AS k_sid, k.sname AS k_sname, c.cid, c.customer_id, c.iban, c.sup_id, c.sup_name
    FROM scand s JOIN sup_q k ON k.payment_id = s.payment_id JOIN scls c ON c.cid = s.cid
    WHERE {_not_own("c", "k.t")}
),
smatch AS (
    SELECT x.payment_id, x.t, x.cid, x.iban
    FROM scx x ASOF LEFT JOIN payees_d p ON p.customer_id = x.customer_id AND p.iban_hash = x.iban AND p.known_at <= x.t
    WHERE CASE WHEN x.k_sid IS NOT NULL AND coalesce(x.sup_id, p.r.si) IS NOT NULL
               THEN coalesce(x.sup_id, p.r.si) = x.k_sid
               ELSE x.k_sname IS NOT NULL AND coalesce(x.sup_name, p.r.sn) = x.k_sname END
),
sknown AS (
    SELECT m.payment_id, m.cid, m.iban, r.n_run, r.first_run
    FROM smatch m ASOF JOIN srun r ON r.cid = m.cid AND r.known_at <= m.t
),
scorr AS (
    SELECT payment_id, cid, sum(n) AS n FROM (
        SELECT m.payment_id, m.cid, count(*) AS n
        FROM smatch m JOIN sevc e ON e.cid = m.cid AND e.event_time = m.t AND e.known_at = m.t GROUP BY ALL
        UNION ALL
        SELECT m.payment_id, m.cid, count(*)
        FROM smatch m JOIN sevc e ON e.cid = m.cid AND e.event_time > e.known_at
         AND e.known_at <= m.t AND e.event_time >= m.t GROUP BY ALL
    ) GROUP BY ALL
),
scnt AS (
    SELECT s.payment_id, s.iban, s.first_run, s.n_run - coalesce(c.n, 0) AS n
    FROM sknown s LEFT JOIN scorr c ON c.payment_id = s.payment_id AND c.cid = s.cid
),
sib AS (SELECT payment_id, iban, min(first_run) AS first_et, sum(n) AS n FROM scnt WHERE n > 0 GROUP BY ALL),
{tail}"""


def _supplier_join_ctes() -> str:
    """Former ``sib`` computation: payment × all customer history events (reference for tests)."""
    return f"""SE AS (
    SELECT q.payment_id, q.customer_id, q.t, e.iban, e.event_time, e.sup_id, e.sup_name
    FROM q JOIN qsup k ON k.payment_id = q.payment_id AND (k.sid IS NOT NULL OR k.sname IS NOT NULL)
    JOIN ev e ON e.customer_id = q.customer_id
     AND e.event_time < q.t AND e.known_at <= q.t AND e.ref_id <> q.payment_id AND e.executed
     AND {_not_own("e", "q.t")}
),
se_ib AS (SELECT DISTINCT payment_id, customer_id, iban, t FROM SE WHERE iban IS NOT NULL),
se_pr AS (
    SELECT x.payment_id, x.iban, p.r.si AS sid, p.r.sn AS sname
    FROM se_ib x ASOF JOIN payees_d p ON p.customer_id = x.customer_id AND p.iban_hash = x.iban AND p.known_at <= x.t
),
SM AS (
    SELECT s.payment_id, s.iban, s.event_time
    FROM SE s JOIN qsup k ON k.payment_id = s.payment_id
    LEFT JOIN se_pr r ON r.payment_id = s.payment_id AND r.iban = s.iban
    WHERE CASE WHEN k.sid IS NOT NULL AND coalesce(s.sup_id, r.sid) IS NOT NULL
               THEN coalesce(s.sup_id, r.sid) = k.sid
               ELSE k.sname IS NOT NULL AND coalesce(s.sup_name, r.sname) = k.sname END
),
sib AS (SELECT payment_id, iban, min(event_time) AS first_et, count(*) AS n FROM SM GROUP BY ALL)"""


def supplier_select() -> str:
    """Supplier feature columns (order as in the registry). No key → NaN in all of them."""
    undefined = "(qsup.sid IS NULL AND qsup.sname IS NULL)"
    n_pay = "coalesce(sagg.n_pay, 0)"
    return f"""(CASE WHEN {undefined} THEN {NAN} WHEN {n_pay} > 0 THEN 1.0 ELSE 0.0 END) AS supplier_known,
    (CASE WHEN {undefined} THEN {NAN} ELSE {n_pay}::DOUBLE END) AS supplier_prior_payments_count,
    (CASE WHEN {undefined} THEN {NAN} ELSE {days_between("q.t", "sagg.first_et")} END) AS supplier_days_since_first_payment,
    (CASE WHEN {undefined} THEN {NAN} ELSE coalesce(sagg.n_ibans, 0)::DOUBLE END) AS supplier_distinct_ibans_count,
    (CASE WHEN {undefined} OR q.iban IS NULL THEN {NAN} WHEN {n_pay} = 0 THEN 0.0
          WHEN snow.payment_id IS NULL THEN 1.0 ELSE 0.0 END) AS iban_new_for_known_supplier,
    (CASE WHEN {undefined} THEN {NAN} ELSE {days_between("q.t", "sagg.changed_at")} END) AS supplier_iban_changed_days_ago,"""


def _ambiguous_ctes(*, reference: bool) -> str:
    """CTE ``amb(payment_id)``: payments whose HISTORY_DAYS history is computed by the ``H`` join.

    For the other payments the visible history is exactly the customer's events with
    ``event_time`` in the window (t − N, t), and features are computed with window functions
    (:func:`_window_history_ctes`). This holds if the customer has no "in-flight" event
    (``event_time < t < known_at``, of any age: it is not visible but the window would take it, and
    the pair's first event would then not be global) and the window has no event of a pair that
    became an own account by ``t``. Both conditions are checked with accumulation and ASOF without
    joining history. ``reference=True`` — all payments (the former formula)."""
    if reference:
        return "amb AS (SELECT payment_id FROM q)"
    H = HISTORY_DAYS
    return f"""ev_mk AS (
    SELECT customer_id, event_time,
           max(known_at) OVER (PARTITION BY customer_id ORDER BY event_time
                               RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS mk
    FROM ev
),
amb_flight AS (
    SELECT q.payment_id FROM q ASOF JOIN ev_mk m ON m.customer_id = q.customer_id AND q.t > m.event_time
    WHERE m.mk > q.t
),
own_ev AS (SELECT customer_id, iban, own_since, event_time FROM ev WHERE own_since IS NOT NULL),
own_q AS (
    SELECT q.payment_id, q.t, o.customer_id, o.iban
    FROM q JOIN (SELECT DISTINCT customer_id, iban, own_since FROM own_ev) o
      ON o.customer_id = q.customer_id AND o.own_since <= q.t
),
amb_own AS (
    SELECT DISTINCT x.payment_id
    FROM own_q x ASOF JOIN own_ev e ON e.customer_id = x.customer_id AND e.iban = x.iban AND x.t > e.event_time
    WHERE e.event_time > x.t - INTERVAL {H} DAY
),
amb AS (SELECT payment_id FROM amb_flight UNION SELECT payment_id FROM amb_own)"""


def _window_history_ctes() -> str:
    """CTE ``hist_win``: the same columns as ``hist_join``, via window functions over the "customer
    events + queries" stream ordered by moment (correct for payments outside ``amb``).

    Differences from the join that do not change the result outside ``amb``: "the pair's first
    event" (``pf``) is the global first event (all events before ``t`` are visible); new payees over
    30 days — pairs whose first event is in the window; 24 h splitting — over pairs with the first
    event in (t − 24 h, t), each with all its events before ``t`` (cumulative, ASOF
    ``event_time < t``). Rows without history are not emitted — as with GROUP BY over an empty
    ``H``.
    """
    H, R, P, S = HISTORY_DAYS, RECENT_DAYS, PAYEE_REPEAT_DAYS, SPLIT_HOURS
    return f"""hq AS (
    SELECT q.payment_id, q.customer_id, q.t, q.iban, c.residency_country AS res
    FROM q LEFT JOIN cust c ON c.payment_id = q.payment_id
),
hev AS (
    SELECT customer_id, event_time, iban, amount_eur, country, category, balance_before,
           CASE WHEN iban IS NOT NULL AND row_number() OVER (PARTITION BY customer_id, iban
                                                             ORDER BY event_time, ref_id) = 1 THEN 1 END AS fe
    FROM ev
),
hs AS (
    SELECT customer_id, event_time AS ts, NULL::VARCHAR AS payment_id, 1 AS m, iban AS e_iban, iban AS k_iban,
           amount_eur AS amt, country AS e_country, country AS k_country, category,
           CASE WHEN balance_before > 0 THEN amount_eur / balance_before END AS bal_share, fe
    FROM hev
    UNION ALL
    SELECT customer_id, t, payment_id, NULL, NULL, iban, NULL, NULL, res, NULL, NULL, NULL
    FROM hq
),
hw AS (
    SELECT payment_id,
        count(m) OVER w180 AS n_pay,
        count(DISTINCT e_iban) OVER w180 AS n_payees,
        quantile_cont(amt, 0.95) OVER w180 AS p95,
        max(amt) OVER w180 AS max_amt,
        count(m) OVER w30 AS out_30,
        count(m) OVER (PARTITION BY customer_id, hour(ts) ORDER BY ts {_open_frame(days=H)}) AS same_hour,
        count(e_country) OVER w180 AS n_country,
        count(m) OVER (PARTITION BY customer_id, k_country ORDER BY ts {_open_frame(days=H)}) AS n_same_country,
        max(bal_share) OVER w180 AS max_bal_share,
        count(m) FILTER (WHERE category = 'SUPPLIER') OVER w180 AS n_supplier,
        count(category) OVER w180 AS n_cat,
        count(m) OVER (PARTITION BY customer_id, k_iban ORDER BY ts {_open_frame(days=P)}) AS payee_60,
        median(amt) OVER (PARTITION BY customer_id, k_iban ORDER BY ts {_open_frame(days=H)}) AS payee_median,
        count(m) OVER (PARTITION BY customer_id, k_iban ORDER BY ts {_open_frame(days=H)}) AS payee_n,
        count(fe) OVER w30 AS new_payees_30
    FROM hs
    WINDOW w180 AS (PARTITION BY customer_id ORDER BY ts {_open_frame(days=H)}),
           w30 AS (PARTITION BY customer_id ORDER BY ts {_open_frame(days=R)})
    QUALIFY payment_id IS NOT NULL
),
pair_run AS (
    SELECT customer_id, iban, event_time, count(*) OVER w AS c, sum(amount_eur) OVER w AS s
    FROM ev WHERE iban IS NOT NULL
    WINDOW w AS (PARTITION BY customer_id, iban ORDER BY event_time RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
),
split_pairs AS (
    SELECT hq.payment_id, hq.t, hq.iban AS q_iban, f.customer_id, f.iban
    FROM hq JOIN hev f ON f.customer_id = hq.customer_id AND f.fe = 1
     AND f.event_time > hq.t - INTERVAL {S} HOUR AND f.event_time < hq.t
),
split AS (
    SELECT sp.payment_id, sum(r.s) AS split_amt, count(*) AS split_payees,
           bool_or(sp.iban = sp.q_iban) AS split_has_q
    FROM split_pairs sp ASOF JOIN pair_run r ON r.customer_id = sp.customer_id AND r.iban = sp.iban
     AND sp.t > r.event_time
    GROUP BY sp.payment_id
),
hist_win AS (
    SELECT w.payment_id, w.n_pay, w.n_payees, w.p95, w.max_amt, w.out_30, w.same_hour,
        CASE WHEN hq.res IS NULL THEN 0 ELSE w.n_country - w.n_same_country END AS n_foreign,
        w.max_bal_share, w.n_supplier, w.n_cat,
        CASE WHEN hq.iban IS NULL THEN 0 ELSE w.payee_60 END AS payee_60,
        CASE WHEN hq.iban IS NOT NULL THEN w.payee_median END AS payee_median,
        CASE WHEN hq.iban IS NOT NULL THEN w.payee_n ELSE 0 END AS payee_n,
        w.new_payees_30, sp.split_amt, sp.split_payees, sp.split_has_q
    FROM hw w JOIN hq ON hq.payment_id = w.payment_id
    LEFT JOIN split sp ON sp.payment_id = w.payment_id
    WHERE w.n_pay > 0
)"""


def payment_features_sql(*, has_remittance: bool, has_trusted_contact: bool, reference: bool = False) -> str:
    """Payment features (feature_names(PAYMENT)) and facts (fact_*) for every row of q.

    ``reference=True`` — the former formula: customer and supplier history via a join of the
    payment with all of the customer's events (quadratic for a customer with thousands of payments
    to one payee). Kept as a reference for tests on small data; the default is windows and
    accumulation."""
    H = HISTORY_DAYS
    R = RECENT_DAYS
    rem = "q.remittance_info"
    remittance_keywords = remittance_group_sql(rem) if has_remittance else "NULL::VARCHAR"
    remittance_empty = b2f(f"{rem} IS NULL OR trim({rem}) = ''") if has_remittance else NAN
    has_tc = (
        f"(CASE WHEN c.customer_id IS NULL THEN {NAN} WHEN c.trusted_contact_id IS NOT NULL THEN 1.0 ELSE 0.0 END)"
        if has_trusted_contact
        else NAN
    )
    cur_new24 = f"(cpf.pf IS NULL OR cpf.pf > q.t - INTERVAL {SPLIT_HOURS} HOUR)"
    # The payee is new: no past accepted payment to it (pf — the pair's first event in out_all, which
    # has no cancelled or rejected orders) and no payee record older than
    # PAYEE_RECORD_ESTABLISHED_DAYS.
    payee_is_new = b2f(
        "NOT (cpf.pf IS NOT NULL AND cpf.pf < q.t) AND NOT coalesce(prow.created_at <= q.t - INTERVAL "
        f"{PAYEE_RECORD_ESTABLISHED_DAYS} DAY, FALSE)"
    )
    institution = (
        "coalesce(prow.institution_type, pany.institution_type, pbank.institution_type, "
        "CASE WHEN pacc.payee_account_id IS NOT NULL THEN 'BANK' END, 'UNKNOWN')"
    )
    limit_at = (
        "greatest(CASE WHEN da.limit_changed_at <= q.t THEN da.limit_changed_at END, "
        "CASE WHEN s.limit_changed_in_session THEN s.login_at END)"
    )
    return f"""
WITH
{own_pairs_cte()},
ev AS (
    SELECT o.*, op.own_since FROM out_all o
    LEFT JOIN own_pairs op ON op.customer_id = o.customer_id AND op.iban = o.iban
    WHERE NOT o.is_own AND o.is_transfer
),
cust AS (
    SELECT q.payment_id, c.* FROM q JOIN customers c ON c.customer_id = q.customer_id AND c.known_at <= q.t
),
pacc AS (
    SELECT q.payment_id, a.account_id AS payee_account_id, a.customer_id AS payee_customer_id
    FROM q JOIN accounts a ON a.iban_hash = q.iban AND a.event_time <= q.t
    QUALIFY row_number() OVER (PARTITION BY q.payment_id ORDER BY a.account_id) = 1
),
tx_bal AS (
    SELECT account_id, known_at,
           max(struct_pack(e := event_time, i := transaction_id, b := balance_after)).b AS balance_after
    FROM transactions GROUP BY ALL
),
bal AS (
    SELECT q.payment_id, b.balance_after, b.known_at AS bal_known_at
    FROM q ASOF JOIN tx_bal b ON b.account_id = q.debtor_account_id AND b.known_at <= q.t
),
payees_d AS (
    SELECT customer_id, iban_hash, known_at,
           max(struct_pack(p := payee_id, it := institution_type, nt := name_type, ca := created_at,
                           own := is_own_account, si := supplier_id_hash, sn := supplier_name_hash)) AS r
    FROM payees WHERE iban_hash IS NOT NULL GROUP BY ALL
),
prow AS (
    SELECT q.payment_id, p.r.it AS institution_type, p.r.nt AS name_type, p.r.ca AS created_at,
           p.r.own AS is_own_account, p.r.si AS sup_id, p.r.sn AS sup_name
    FROM q ASOF JOIN payees_d p ON p.customer_id = q.customer_id AND p.iban_hash = q.iban AND p.known_at <= q.t
),
{supplier_ctes(reference=reference)},
payees_any AS (
    SELECT iban_hash, known_at, max(struct_pack(c := customer_id, p := payee_id, it := institution_type)).it AS it
    FROM payees WHERE iban_hash IS NOT NULL GROUP BY ALL
),
pany AS (
    SELECT q.payment_id, p.it AS institution_type
    FROM q ASOF JOIN payees_any p ON p.iban_hash = q.iban AND p.known_at <= q.t
),
-- Type by the payee's bank (bank_code from IBAN): all payees records of that bank (any customers),
-- known at t, of one type from CRYPTO_INSTITUTIONS. Accumulation by known_at and ASOF known_at <= t.
pbank_k AS (
    SELECT bank_code, known_at,
           count(*) FILTER (WHERE institution_type IS NULL OR institution_type NOT IN {sql_in(CRYPTO_INSTITUTIONS)}) AS n_other,
           min(institution_type) FILTER (WHERE institution_type IN {sql_in(CRYPTO_INSTITUTIONS)}) AS lo,
           max(institution_type) FILTER (WHERE institution_type IN {sql_in(CRYPTO_INSTITUTIONS)}) AS hi
    FROM payees WHERE bank_code IS NOT NULL AND known_at IS NOT NULL GROUP BY ALL
),
pbank_run AS (
    SELECT bank_code, known_at, sum(n_other) OVER w AS n_other, min(lo) OVER w AS lo, max(hi) OVER w AS hi
    FROM pbank_k
    WINDOW w AS (PARTITION BY bank_code ORDER BY known_at RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
),
pbank AS (
    SELECT q.payment_id, CASE WHEN p.n_other = 0 AND p.lo = p.hi THEN p.lo END AS institution_type
    FROM q ASOF JOIN pbank_run p ON p.bank_code = q.payee_bank_code AND p.known_at <= q.t
),
dev AS (
    SELECT q.payment_id, d.first_seen_at, d.platform, d.is_trusted
    FROM q JOIN devices d ON d.device_id = q.device_id AND d.customer_id = q.customer_id AND d.known_at <= q.t
),
-- The customer's first operation from the device known at t (running minimum of event_time by
-- known_at and ASOF known_at <= t). Taken only if it is before t: the current payment
-- (event_time = t) does not make the device familiar. A device the customer has already paid from
-- is not new, even if the devices record is later (reinstall, re-binding) or missing.
dev_run AS (
    SELECT customer_id, device_id, known_at,
           min(event_time) OVER (PARTITION BY customer_id, device_id ORDER BY known_at
                                 RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS first_et
    FROM out_all WHERE device_id IS NOT NULL
),
dhist AS (
    SELECT q.payment_id, CASE WHEN r.first_et < q.t THEN r.first_et END AS first_et
    FROM q ASOF JOIN dev_run r ON r.customer_id = q.customer_id AND r.device_id = q.device_id AND r.known_at <= q.t
),
ses AS (
    SELECT q.payment_id, s.* EXCLUDE (session_id, customer_id, device_id, event_time, known_at)
    FROM q JOIN sessions s ON s.session_id = q.session_id AND s.known_at <= q.t
),
{_ambiguous_ctes(reference=reference)},
qh AS (SELECT q.* FROM q SEMI JOIN amb ON amb.payment_id = q.payment_id),
H AS (
    SELECT q.payment_id, q.t, q.iban AS q_iban, e.iban, e.event_time, e.amount_eur, e.country, e.category,
           e.balance_before
    FROM qh q JOIN ev e ON e.customer_id = q.customer_id
     AND e.event_time < q.t AND e.event_time > q.t - INTERVAL {H} DAY
     AND e.known_at <= q.t AND e.ref_id <> q.payment_id AND {_not_own("e", "q.t")}
),
ev_pf AS (
    SELECT customer_id, iban, known_at, own_since,
           min(event_time) OVER (PARTITION BY customer_id, iban ORDER BY known_at
                                 RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS pf
    FROM ev WHERE iban IS NOT NULL
),
pairs AS (
    SELECT payment_id, customer_id, iban, t, max(ev_t) AS last_ev
    FROM (
        SELECT q.payment_id, q.customer_id, h.iban, q.t, h.event_time AS ev_t
        FROM H h JOIN q ON q.payment_id = h.payment_id
        WHERE h.iban IS NOT NULL AND h.event_time > q.t - INTERVAL {R} DAY
        UNION ALL
        SELECT payment_id, customer_id, iban, t, NULL FROM q WHERE iban IS NOT NULL
    )
    GROUP BY ALL
),
pf AS (
    SELECT p.payment_id, p.iban, p.t, p.last_ev, CASE WHEN {_not_own("e", "p.t")} THEN e.pf END AS pf
    FROM pairs p ASOF LEFT JOIN ev_pf e ON e.customer_id = p.customer_id AND e.iban = p.iban AND e.known_at <= p.t
),
-- New payees over 24 h: over (payment, payee) pairs from pairs/pf (last_ev — the pair's last event
-- in H), then counted per payment —
-- count(DISTINCT) inside a shared GROUP BY over all payments held hash sets in memory (OOM).
split_j AS (
    SELECT pf.payment_id, count(*) AS split_payees, bool_or(pf.iban = q.iban) AS split_has_q
    FROM pf JOIN q ON q.payment_id = pf.payment_id
    WHERE pf.last_ev > pf.t - INTERVAL {SPLIT_HOURS} HOUR AND pf.pf > pf.t - INTERVAL {SPLIT_HOURS} HOUR
    GROUP BY pf.payment_id
),
hist_join0 AS (
    SELECT h.payment_id,
        count(*) AS n_pay,
        count(DISTINCT h.iban) AS n_payees,
        quantile_cont(h.amount_eur, 0.95) AS p95,
        max(h.amount_eur) AS max_amt,
        count(*) FILTER (WHERE h.event_time > h.t - INTERVAL {R} DAY) AS out_30,
        count(*) FILTER (WHERE hour(h.event_time) = hour(h.t)) AS same_hour,
        count(*) FILTER (WHERE h.country IS NOT NULL AND c.residency_country IS NOT NULL
                         AND h.country <> c.residency_country) AS n_foreign,
        max(h.amount_eur / h.balance_before) FILTER (WHERE h.balance_before > 0) AS max_bal_share,
        count(*) FILTER (WHERE h.category = 'SUPPLIER') AS n_supplier,
        count(h.category) AS n_cat,
        count(*) FILTER (WHERE h.iban = h.q_iban AND h.event_time > h.t - INTERVAL {PAYEE_REPEAT_DAYS} DAY) AS payee_60,
        median(h.amount_eur) FILTER (WHERE h.iban = h.q_iban) AS payee_median,
        count(*) FILTER (WHERE h.iban = h.q_iban) AS payee_n,
        count(DISTINCT h.iban) FILTER (WHERE h.event_time > h.t - INTERVAL {R} DAY
                                       AND pf.pf > h.t - INTERVAL {R} DAY) AS new_payees_30,
        sum(h.amount_eur) FILTER (WHERE h.event_time > h.t - INTERVAL {SPLIT_HOURS} HOUR
                                  AND pf.pf > h.t - INTERVAL {SPLIT_HOURS} HOUR) AS split_amt
    FROM H h
    LEFT JOIN pf ON pf.payment_id = h.payment_id AND pf.iban = h.iban
    LEFT JOIN cust c ON c.payment_id = h.payment_id
    GROUP BY h.payment_id
),
hist_join AS (
    SELECT j.*, s.split_payees, s.split_has_q
    FROM hist_join0 j LEFT JOIN split_j s ON s.payment_id = j.payment_id
),
{_window_history_ctes()},
hist AS (
    SELECT * FROM hist_join
    UNION ALL BY NAME
    SELECT w.* FROM hist_win w ANTI JOIN amb ON amb.payment_id = w.payment_id
),
ps_stream AS (
    SELECT iban, known_at AS k, customer_id AS sender, NULL::VARCHAR AS payment_id FROM ev WHERE iban IS NOT NULL
    UNION ALL
    SELECT iban, t AS k, NULL::VARCHAR, payment_id FROM q WHERE iban IS NOT NULL
),
ps_win AS (
    SELECT payment_id,
        count(DISTINCT sender) OVER (PARTITION BY iban ORDER BY k
            RANGE BETWEEN INTERVAL {SENDERS_SHORT_DAYS} DAY PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS senders_7d,
        count(DISTINCT sender) OVER (PARTITION BY iban ORDER BY k
            RANGE BETWEEN INTERVAL {R} DAY PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS senders_30d,
        count(DISTINCT sender) OVER (PARTITION BY iban ORDER BY k
            RANGE BETWEEN INTERVAL {R} DAY PRECEDING
                      AND INTERVAL '{NEW_SENDERS_HOURS} hours 1 microsecond' PRECEDING) AS senders_old
    FROM ps_stream
),
-- Window counter correction: a sender for whom the IBAN is their own account at moment t is not
-- counted (an own pair at t excludes all its events; such pairs are few, the join is cheap).
ps_own AS (
    SELECT q.payment_id,
        count(DISTINCT e.customer_id) FILTER (WHERE e.known_at >= q.t - INTERVAL {SENDERS_SHORT_DAYS} DAY) AS o7,
        count(DISTINCT e.customer_id) AS o30,
        count(DISTINCT e.customer_id) FILTER (WHERE e.known_at < q.t - INTERVAL {NEW_SENDERS_HOURS} HOUR) AS o_old
    FROM q JOIN ev e ON e.iban = q.iban AND e.own_since <= q.t
     AND e.known_at < q.t AND e.known_at >= q.t - INTERVAL {R} DAY
    GROUP BY q.payment_id
),
psend AS (
    SELECT w.payment_id,
           w.senders_7d - coalesce(o.o7, 0) AS senders_7d,
           w.senders_30d - coalesce(o.o30, 0) AS senders_30d,
           (w.senders_30d - coalesce(o.o30, 0)) - (w.senders_old - coalesce(o.o_old, 0)) AS new_senders_48h
    FROM ps_win w LEFT JOIN ps_own o ON o.payment_id = w.payment_id WHERE w.payment_id IS NOT NULL
),
cev AS (
    SELECT a.customer_id, x.event_time, x.known_at FROM transactions x JOIN accounts a ON a.account_id = x.account_id
    UNION ALL
    SELECT customer_id, event_time, known_at FROM out_all WHERE src = 'pmt'
),
cev_run AS (
    SELECT customer_id, known_at,
           min(event_time) OVER (PARTITION BY customer_id ORDER BY known_at
                                 RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS first_et
    FROM cev
),
chist AS (
    SELECT q.payment_id, r.first_et
    FROM q ASOF JOIN cev_run r ON r.customer_id = q.customer_id AND r.known_at <= q.t
),
own_ib AS (
    SELECT customer_id, iban_hash, min(event_time) AS since FROM accounts WHERE iban_hash IS NOT NULL GROUP BY ALL
),
mm AS (
    SELECT q.payment_id,
        sum(x.amount_eur) FILTER (WHERE a.account_type IN {sql_in(SAVINGS_ACCOUNT_TYPES)} AND x.direction = 'DEBIT'
            AND (x.category = 'OWN_TRANSFER' OR o.iban_hash IS NOT NULL)) AS savings_moved,
        sum(x.amount_eur) FILTER (WHERE x.direction = 'CREDIT' AND x.category = 'LOAN_DISBURSEMENT') AS loan_in,
        min(x.balance_after) FILTER (WHERE a.account_type <> 'LOAN') AS min_balance
    FROM q
    JOIN accounts a ON a.customer_id = q.customer_id
    JOIN transactions x ON x.account_id = a.account_id
     AND x.event_time < q.t AND x.event_time > q.t - INTERVAL {MONEY_MOVEMENT_DAYS} DAY AND x.known_at <= q.t
    LEFT JOIN own_ib o ON o.customer_id = q.customer_id AND o.iban_hash = x.counterparty_iban_hash AND o.since <= q.t
    GROUP BY q.payment_id
),
lab AS (
    SELECT subject_id, known_at,
           max(struct_pack(m := (label = 'MULE'), l := label)).l AS label
    FROM labels WHERE subject_type = 'ACCOUNT' GROUP BY ALL
),
lab_run AS (
    SELECT subject_id, known_at, label,
           min(CASE WHEN label = 'MULE' THEN known_at END) OVER (PARTITION BY subject_id ORDER BY known_at
               RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS first_mule
    FROM lab
),
pq AS (SELECT q.payment_id, q.t, pacc.payee_account_id FROM q JOIN pacc ON pacc.payment_id = q.payment_id),
wl AS (
    SELECT pq.payment_id, l.label AS wl_label, l.first_mule
    FROM pq ASOF JOIN lab_run l ON l.subject_id = pq.payee_account_id AND l.known_at <= pq.t
)
SELECT
    q.payment_id,
    q.customer_id,
    q.debtor_account_id,
    pacc.payee_account_id,
    q.iban AS payee_iban_hash,
    q.t AS as_of,
    -- facts
    q.amount_eur::DOUBLE AS fact_amount_eur,
    coalesce(c.customer_type, 'RETAIL') AS fact_customer_type,
    coalesce(c.protection_mode, 'STANDARD') AS fact_protection_mode,
    (coalesce(pacc.payee_customer_id = q.customer_id, FALSE) OR coalesce(prow.is_own_account, FALSE)) AS fact_is_own_account,
    (pacc.payee_account_id IS NOT NULL) AS fact_payee_is_internal,
    pacc.payee_account_id AS fact_payee_account_id,
    coalesce(wl.wl_label = 'MULE', FALSE) AS fact_payee_on_watchlist,
    (cpf.pf IS NOT NULL AND cpf.pf < coalesce(CASE WHEN wl.wl_label = 'MULE' THEN wl.first_mule END, q.t)) AS fact_payee_established,
    {institution} AS fact_payee_institution_type,
    (q.payee_country <> c.residency_country) AS fact_payee_country_differs,
    NULL::DOUBLE AS fact_payee_mule_score,
    coalesce(c.trusted_contact_id IS NOT NULL, FALSE) AS fact_has_trusted_contact,
    -- payment
    {nz("ln(1 + q.amount_eur)")} AS amount_eur_log,
    {div("q.amount_eur", "hist.p95")} AS amount_x_p95,
    {div("q.amount_eur", "hist.max_amt")} AS amount_vs_max,
    {div("q.amount_eur", "CASE WHEN da.known_at <= q.t AND (bal.bal_known_at IS NULL OR da.known_at >= bal.bal_known_at) THEN da.balance ELSE bal.balance_after END")} AS amount_share_of_balance,
    {div("q.amount_eur", income_upper_sql("c.income_band_monthly_eur"))} AS amount_vs_income,
    {b2f("CAST(round(q.amount_eur * 100) AS BIGINT) % 10000 = 0")} AS is_round_amount,
    q.payment_type::VARCHAR AS payment_type,
    {b2f("q.currency <> da.currency")} AS currency_differs,
    {remittance_keywords} AS remittance_keywords,
    {remittance_empty} AS remittance_empty,
    {NAN} AS remittance_name_mismatch,
    q.channel::VARCHAR AS channel,
    {b2f("q.channel <> c.primary_channel")} AS channel_unusual,
    {div("hist.same_hour", "hist.n_pay")} AS hour_vs_usual,
    {minutes_between("q.t", "s.login_at")} AS minutes_since_login,
    -- payee
    {payee_is_new} AS payee_is_new,
    {minutes_between("q.t", "prow.created_at")} AS minutes_since_payee_added,
    coalesce(hist.payee_60, 0)::DOUBLE AS payee_prior_payments_60d,
    coalesce(hist.payee_n, 0)::DOUBLE AS payee_prior_payments_180d,
    (CASE WHEN cpf.pf < q.t THEN {days_between("q.t", "cpf.pf")} ELSE {NAN} END) AS days_since_first_payment_to_payee,
    (CASE WHEN coalesce(hist.payee_n, 0) >= {PAYEE_GROWTH_MIN_PAYMENTS}
          THEN {div("q.amount_eur", "hist.payee_median")} END) AS payee_amount_growth,
    {institution} AS payee_institution_type,
    q.payee_bank_code::VARCHAR AS payee_bank_code,
    q.payee_country::VARCHAR AS payee_country,
    {b2f("q.payee_country <> c.residency_country")} AS payee_country_differs,
    (CASE WHEN q.payee_country IS NULL OR c.residency_country IS NULL THEN {NAN}
          WHEN q.payee_country = c.residency_country THEN 0.0
          WHEN coalesce(hist.n_foreign, 0) = 0 THEN 1.0 ELSE 0.0 END) AS first_foreign_180d,
    q.vop_result::VARCHAR AS vop_result,
    {b2f("q.vop_overridden")} AS vop_overridden,
    prow.name_type::VARCHAR AS payee_name_type,
    coalesce(psend.senders_7d, 0)::DOUBLE AS payee_boc_senders_7d,
    coalesce(psend.senders_30d, 0)::DOUBLE AS payee_boc_senders_30d,
    coalesce(psend.new_senders_48h, 0)::DOUBLE AS payee_new_senders_48h,
    {NAN} AS payee_mule_score,
    -- supplier
    {supplier_select()}
    -- customer
    {nz("c.age")} AS age,
    c.protection_mode::VARCHAR AS protection_mode,
    {b2f("c.self_declared_vulnerability")} AS self_declared_vulnerability,
    {b2f("c.previous_fraud_victim")} AS previous_fraud_victim,
    {days_between("q.t", "c.digital_since::TIMESTAMPTZ")} AS digital_days,
    c.customer_type::VARCHAR AS customer_type,
    c.employment_status::VARCHAR AS employment_status,
    {nz(income_rank_sql("c.income_band_monthly_eur"))} AS income_band,
    c.kyc_risk_rating::VARCHAR AS kyc_risk_rating,
    {days_between("q.t", "c.customer_since::TIMESTAMPTZ")} AS customer_tenure_days,
    {days_between("q.t", "da.opened_at::TIMESTAMPTZ")} AS account_age_days,
    {has_tc} AS has_trusted_contact,
    -- history
    (CASE WHEN chist.first_et IS NULL THEN 0.0 ELSE {days_between("q.t", "chist.first_et")} END) AS history_days,
    coalesce(hist.n_payees, 0)::DOUBLE AS n_payees_180d,
    coalesce(hist.n_pay, 0)::DOUBLE AS n_payments_180d,
    {nz("hist.p95")} AS p95_amount,
    coalesce(hist.out_30, 0)::DOUBLE AS out_count_30d,
    coalesce(hist.new_payees_30, 0)::DOUBLE AS new_payees_30d,
    {nz("hist.max_bal_share")} AS max_balance_share_hist,
    {div("hist.n_supplier", "hist.n_cat")} AS supplier_share,
    -- money movement
    (CASE WHEN c.customer_id IS NULL THEN {NAN} ELSE coalesce(mm.savings_moved, 0)::DOUBLE END) AS savings_moved_7d,
    (CASE WHEN c.customer_id IS NULL THEN {NAN}
          ELSE (coalesce(mm.loan_in, 0) + greatest(0, -coalesce(mm.min_balance, 0)))::DOUBLE END) AS loan_or_overdraft_7d,
    (coalesce(hist.split_amt, 0) + CASE WHEN {cur_new24} THEN q.amount_eur ELSE 0 END)::DOUBLE AS amount_to_new_payees_24h,
    (coalesce(hist.split_payees, 0)
     + CASE WHEN {cur_new24} AND NOT coalesce(hist.split_has_q, FALSE) THEN 1 ELSE 0 END)::DOUBLE AS count_to_new_payees_24h,
    -- session and device
    {hours_between("q.t", "least(dev.first_seen_at, dhist.first_et)")} AS device_age_hours,
    dev.platform::VARCHAR AS device_platform,
    {b2f("dev.is_trusted")} AS device_is_trusted,
    {b2f("s.on_active_call")} AS on_active_call,
    (CASE WHEN dev.platform IS NULL THEN {NAN}
          WHEN dev.platform IN {sql_in(CALL_DETECTION_PLATFORMS)} THEN 1.0 ELSE 0.0 END) AS call_detection_available,
    {b2f("s.remote_access_active")} AS remote_access_active,
    {b2f("s.screen_sharing_active")} AS screen_sharing_active,
    {hours_between("q.t", limit_at)} AS limit_raised_hours_ago,
    {b2f("s.password_reset_last_7d")} AS password_reset_7d,
    {b2f("s.payee_added_in_session")} AS payee_added_in_session,
    {b2f("s.iban_pasted")} AS iban_pasted,
    {b2f("s.ip_country <> c.residency_country")} AS ip_country_differs,
    {b2f("s.vpn_or_proxy")} AS vpn_or_proxy,
    {nz("s.session_duration_s")} AS session_duration_s,
    {b2f("s.amount_pasted")} AS amount_pasted,
    -- external scores
    {nz("q.bank_fraud_score")} AS bank_fraud_score,
    {NAN} AS sender_mule_score,
    -- internal, for the online snapshot
    (c.customer_id IS NOT NULL) AS _has_customer,
    (da.account_id IS NOT NULL) AS _has_account,
    (dev.payment_id IS NOT NULL) AS _has_device,
    (s.payment_id IS NOT NULL) AS _has_session
FROM q
LEFT JOIN cust c ON c.payment_id = q.payment_id
LEFT JOIN accounts da ON da.account_id = q.debtor_account_id AND da.event_time <= q.t
LEFT JOIN pacc ON pacc.payment_id = q.payment_id
LEFT JOIN bal ON bal.payment_id = q.payment_id
LEFT JOIN prow ON prow.payment_id = q.payment_id
LEFT JOIN pany ON pany.payment_id = q.payment_id
LEFT JOIN pbank ON pbank.payment_id = q.payment_id
LEFT JOIN dev ON dev.payment_id = q.payment_id
LEFT JOIN dhist ON dhist.payment_id = q.payment_id
LEFT JOIN ses s ON s.payment_id = q.payment_id
LEFT JOIN hist ON hist.payment_id = q.payment_id
LEFT JOIN pf cpf ON cpf.payment_id = q.payment_id AND cpf.iban = q.iban
LEFT JOIN psend ON psend.payment_id = q.payment_id
LEFT JOIN chist ON chist.payment_id = q.payment_id
LEFT JOIN mm ON mm.payment_id = q.payment_id
LEFT JOIN wl ON wl.payment_id = q.payment_id
LEFT JOIN qsup ON qsup.payment_id = q.payment_id
LEFT JOIN sagg ON sagg.payment_id = q.payment_id
LEFT JOIN snow ON snow.payment_id = q.payment_id
ORDER BY q.t, q.payment_id
"""


def payment_labels_sql() -> str:
    """Payment label in effect at $cutoff: label, scam_type, label_known_at."""
    return """
SELECT subject_id AS payment_id,
       max(struct_pack(k := known_at, l := label, s := scam_type)) AS r
FROM labels WHERE subject_type = 'PAYMENT' AND known_at <= $cutoff
GROUP BY subject_id
"""


def account_snapshots_sql() -> str:
    """qa for training: every BoC account open by the snapshot moment, at every moment from ``snaps(t)``.

    The grid is the same for all accounts (midnight UTC, :func:`ti.features.offline.mule_grid_moment`):
    the online score of model 3 is computed on it as well, so payee/sender_mule_score in both modes
    is the maximum of the account's scores over the same snapshots.
    """
    return """
SELECT DISTINCT a.account_id, a.customer_id, m.t
FROM snaps m
JOIN accounts a ON a.event_time <= m.t
"""


def _tq_days(name: str, days: int) -> str:
    """CTE ``name(t, d)``: a moment from ``tq`` × the days (DATE) an event of a window of ``days``
    days before t can fall on. One extra day is taken: a day in a time zone with a DST transition is
    shorter than 24 h (session in UTC, the margin is just in case). This only selects candidates:
    the query checks the exact window conditions."""
    return (f"{name} AS (SELECT tq.t, CAST(tq.t AS DATE) - CAST(k AS INTEGER) AS d "
            f"FROM tq, range(0, {days + 2}) r(k))")


def account_features_sql(*, has_tx_remittance: bool) -> str:
    """Account features (feature_names(ACCOUNT)) for every row of qa(account_id, customer_id, t)."""
    kw = remittance_group_sql("x.remittance_info")
    round_cond = "CAST(round(x.amount_eur * 100) AS BIGINT) % 10000 = 0"
    kw_share = div("ca.n_kw_7d", "ca.n_in_7d") if has_tx_remittance else NAN
    crypto = sql_in(CRYPTO_INSTITUTIONS)
    return f"""
WITH
-- Snapshot windows (t − N, t] do not join qa with account events by account_id: on the training
-- grid (hundreds of midnights) that is account events × all its snapshots, hence minutes and temp
-- overflow. An event is joined to moments by day (equality): moment t yields the days of its window
-- (``tq_days``), the exact window conditions are checked afterwards. The result per (account_id, t)
-- goes into the qa selection by a key join; qa has no duplicates (snapshots and queries — DISTINCT).
-- Posting features that do not depend on the moment (round amount, keywords) are computed once
-- per posting, not for every snapshot it falls into.
tq AS (SELECT DISTINCT t FROM qa),
{_tq_days("tq30", RECENT_DAYS)},
{_tq_days("tq2", -(-NEW_SENDERS_HOURS // 24))},
-- Integer account and sender keys: groupings by (account, t) and (account, t, sender) run over
-- tens of millions of 30-day window rows; string keys there are the main memory and disk spill.
acc_ix AS (SELECT account_id, CAST(row_number() OVER () AS INTEGER) AS aix FROM (SELECT DISTINCT account_id FROM accounts)),
snd_ix AS (
    SELECT sender, CAST(row_number() OVER () AS INTEGER) AS six
    FROM (SELECT DISTINCT counterparty_iban_hash AS sender FROM transactions
          WHERE direction = 'CREDIT' AND counterparty_iban_hash IS NOT NULL)
),
cred AS (
    SELECT ai.aix, x.event_time, x.known_at, x.amount_eur, si.six,
           CAST(x.event_time AS DATE) AS d,
           ({round_cond}) AS is_round,
           ({kw} <> '{REMITTANCE_NONE}') AS has_kw
    FROM transactions x JOIN accounts a ON a.account_id = x.account_id
    JOIN acc_ix ai ON ai.account_id = x.account_id
    LEFT JOIN snd_ix si ON si.sender = x.counterparty_iban_hash
    WHERE x.direction = 'CREDIT' AND coalesce(x.category, '') <> 'OWN_TRANSFER'
      AND CAST(x.event_time AS DATE) IN (SELECT d FROM tq30)
      AND NOT EXISTS (SELECT 1 FROM accounts o WHERE o.customer_id = a.customer_id AND o.iban_hash = x.counterparty_iban_hash)
),
C30 AS NOT MATERIALIZED (
    SELECT c.aix, b.t, c.event_time, c.amount_eur, c.six, c.is_round, c.has_kw
    FROM cred c JOIN tq30 b ON b.d = c.d
    WHERE c.event_time <= b.t AND c.event_time > b.t - INTERVAL {RECENT_DAYS} DAY AND c.known_at <= b.t
),
cagg AS (
    SELECT c.aix, c.t,
        sum(c.amount_eur) FILTER (WHERE c.event_time > c.t - INTERVAL {SPLIT_HOURS} HOUR) AS inflow_24h,
        sum(c.amount_eur) AS inflow_30d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY) AS n_in_7d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY AND c.is_round) AS n_round_7d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY AND c.has_kw) AS n_kw_7d
    FROM C30 c GROUP BY ALL
),
sfirst AS (
    SELECT aix, t, six, min(event_time) AS first_et FROM C30 WHERE six IS NOT NULL GROUP BY ALL
),
snew AS (
    SELECT aix, t, count(*) FILTER (WHERE first_et > t - INTERVAL {NEW_SENDERS_HOURS} HOUR) AS new_senders
    FROM sfirst GROUP BY ALL
),
{own_pairs_cte()},
aout AS (
    SELECT o.*, op.own_since FROM out_all o
    LEFT JOIN own_pairs op ON op.customer_id = o.customer_id AND op.iban = o.iban
    WHERE NOT o.is_own
),
inst_d AS (
    SELECT customer_id, iban_hash AS iban, known_at,
           max(struct_pack(p := payee_id, v := institution_type)).v AS institution_type
    FROM payees WHERE iban_hash IS NOT NULL GROUP BY ALL
),
O24r AS (
    SELECT o.account_id, b.t, o.ref_id, o.customer_id, o.event_time, o.amount_eur, o.iban, o.category
    FROM aout o JOIN tq2 b ON b.d = CAST(o.event_time AS DATE)
    WHERE o.event_time <= b.t AND o.event_time > b.t - INTERVAL {SPLIT_HOURS} HOUR AND o.known_at <= b.t
      AND {_not_own("o", "b.t")}
),
-- payee institution type — the latest payees row with known_at <= the snapshot moment
O24 AS (
    SELECT r.account_id, r.t, r.customer_id, r.event_time, r.amount_eur, r.iban, r.category, i.institution_type
    FROM O24r r ASOF LEFT JOIN inst_d i ON i.customer_id = r.customer_id AND i.iban = r.iban AND i.known_at <= r.t
),
aout_pf AS (
    SELECT customer_id, iban, known_at,
           min(event_time) OVER (PARTITION BY customer_id, iban ORDER BY known_at
                                 RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS pf
    FROM aout WHERE iban IS NOT NULL
),
opairs AS (SELECT DISTINCT account_id, t, customer_id, iban FROM O24 WHERE iban IS NOT NULL),
opf AS (
    SELECT op.account_id, op.t, op.iban, e.pf
    FROM opairs op ASOF LEFT JOIN aout_pf e ON e.customer_id = op.customer_id AND e.iban = op.iban AND e.known_at <= op.t
),
oagg AS (
    SELECT o.account_id, o.t,
        sum(o.amount_eur) AS out_24h,
        sum(o.amount_eur) FILTER (WHERE opf.pf > o.t - INTERVAL {SPLIT_HOURS} HOUR) AS out_new_24h,
        count(DISTINCT o.iban) FILTER (WHERE opf.pf > o.t - INTERVAL {SPLIT_HOURS} HOUR) AS out_new_payees,
        sum(o.amount_eur) FILTER (WHERE o.institution_type IN {crypto}) AS out_crypto,
        sum(o.amount_eur) FILTER (WHERE o.category = 'CASH_WITHDRAWAL') AS out_cash
    FROM O24 o LEFT JOIN opf ON opf.account_id = o.account_id AND opf.t = o.t AND opf.iban = o.iban
    GROUP BY ALL
),
T48 AS (
    SELECT x.account_id, b.t, x.event_time, x.transaction_id, x.direction, x.amount_eur, x.balance_after
    FROM transactions x JOIN tq2 b ON b.d = CAST(x.event_time AS DATE)
    WHERE x.event_time <= b.t AND x.event_time > b.t - INTERVAL {NEW_SENDERS_HOURS} HOUR AND x.known_at <= b.t
),
bal0 AS (
    SELECT account_id, t,
        min(struct_pack(e := event_time, i := transaction_id,
            b := balance_after - CASE WHEN direction = 'CREDIT' THEN amount_eur ELSE -amount_eur END)).b AS balance_before
    FROM T48 WHERE event_time > t - INTERVAL {SPLIT_HOURS} HOUR GROUP BY ALL
),
flows AS (
    SELECT ai.account_id, c.t, c.event_time, 0 AS kind FROM C30 c JOIN acc_ix ai ON ai.aix = c.aix
    WHERE c.event_time > c.t - INTERVAL {SPLIT_HOURS} HOUR
    UNION ALL
    SELECT account_id, t, event_time, 1 AS kind FROM O24
),
fl AS (
    SELECT account_id, t, event_time, kind,
           max(CASE WHEN kind = 0 THEN event_time END) OVER (PARTITION BY account_id, t ORDER BY event_time, kind
                                                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS last_in
    FROM flows
),
dwell AS (
    SELECT account_id, t, median((epoch(event_time) - epoch(last_in)) / 60.0) AS dwell
    FROM fl WHERE kind = 1 AND last_in IS NOT NULL GROUP BY ALL
),
-- first posting of the 48 h window and the account's previous posting visible at the snapshot moment (known_at <= t)
first48 AS (
    SELECT account_id, t, min(struct_pack(e := event_time, i := transaction_id)) AS f FROM T48 GROUP BY ALL
),
-- Previous posting = max(event_time) of the account's postings with known_at <= t, before the first
-- posting of the window by (event_time, transaction_id). A visible posting with event_time in
-- (t − 48 h, t] is itself in T48 and cannot be before the first, so the condition is equivalent to
-- event_time <= t − 48 h and known_at <= t. A posting known no later than event_time + 48 h, with
-- event_time <= t − 48 h, is visible (known_at <= t): ASOF by event_time gives it; the rest
-- ("late", usually none) come from a direct join.
tx_on_time AS (
    SELECT account_id, event_time FROM transactions
    WHERE event_time IS NOT NULL AND known_at <= event_time + INTERVAL {NEW_SENDERS_HOURS} HOUR
),
tx_late AS (
    SELECT account_id, event_time, known_at FROM transactions
    WHERE event_time IS NOT NULL AND known_at > event_time + INTERVAL {NEW_SENDERS_HOURS} HOUR
),
dorm_on_time AS (
    SELECT f.account_id, f.t, x.event_time AS p
    FROM first48 f ASOF LEFT JOIN tx_on_time x
      ON x.account_id = f.account_id AND x.event_time <= f.t - INTERVAL {NEW_SENDERS_HOURS} HOUR
),
dorm_late AS (
    SELECT f.account_id, f.t, max(x.event_time) AS p
    FROM first48 f JOIN tx_late x ON x.account_id = f.account_id AND x.known_at <= f.t
     AND x.event_time <= f.t - INTERVAL {NEW_SENDERS_HOURS} HOUR
    GROUP BY ALL
),
dorm AS (
    SELECT f.account_id, f.t, f.f.e AS e,
           CASE WHEN dn.p IS NULL THEN dl.p WHEN dl.p IS NULL THEN dn.p ELSE greatest(dn.p, dl.p) END AS p
    FROM first48 f
    LEFT JOIN dorm_on_time dn ON dn.account_id = f.account_id AND dn.t = f.t
    LEFT JOIN dorm_late dl ON dl.account_id = f.account_id AND dl.t = f.t
),
plab AS (
    SELECT l.subject_id AS payment_id, l.label, l.known_at, coalesce(l.case_id, l.subject_id) AS case_key,
           p.creditor_iban_hash AS iban
    FROM labels l JOIN payments p ON p.payment_id = l.subject_id
    WHERE l.subject_type = 'PAYMENT'
      -- only a payment whose effective label is FRAUD gets counted: a payment without a single FRAUD
      -- label adds nothing, and all labels (hundreds of thousands of LEGIT) × account snapshots is quadratic
      AND l.subject_id IN (SELECT subject_id FROM labels WHERE subject_type = 'PAYMENT' AND label = 'FRAUD')
),
rf AS (
    SELECT qa.account_id, qa.t, pl.payment_id,
           max(struct_pack(k := pl.known_at, l := pl.label, c := pl.case_key)) AS r
    FROM qa JOIN accounts a ON a.account_id = qa.account_id
    JOIN plab pl ON pl.iban = a.iban_hash AND pl.known_at <= qa.t
    GROUP BY ALL
),
rfc AS (
    SELECT account_id, t, count(DISTINCT r.c) FILTER (WHERE r.l = 'FRAUD') AS n FROM rf GROUP BY ALL
),
own_dev AS (
    SELECT DISTINCT qa.account_id, qa.t, qa.customer_id, d.device_id, d.ip_hash
    FROM qa JOIN devices d ON d.customer_id = qa.customer_id AND d.known_at <= qa.t
),
shared_pairs AS (
    SELECT o.account_id, o.t, d.customer_id FROM own_dev o
    JOIN devices d ON d.device_id = o.device_id AND d.customer_id <> o.customer_id AND d.known_at <= o.t
    UNION
    SELECT o.account_id, o.t, d.customer_id FROM own_dev o
    JOIN devices d ON d.ip_hash = o.ip_hash AND d.customer_id <> o.customer_id AND d.known_at <= o.t
),
shared AS (SELECT account_id, t, count(DISTINCT customer_id) AS n FROM shared_pairs GROUP BY ALL)
SELECT
    qa.account_id,
    qa.customer_id,
    qa.t AS as_of,
    coalesce(snew.new_senders, 0)::DOUBLE AS new_senders_48h,
    (CASE WHEN coalesce(ca.inflow_24h, 0) > 0
               AND ca.inflow_24h >= greatest(1000.0, 0.5 * coalesce(bal0.balance_before, 0))
          THEN least(1.0, coalesce(oagg.out_new_24h, 0) / ca.inflow_24h) ELSE {NAN} END) AS passthrough_ratio_24h,
    {nz("dwell.dwell")} AS dwell_minutes,
    coalesce(ca.inflow_24h, 0)::DOUBLE AS inflow_24h,
    {div("coalesce(ca.inflow_24h, 0)", "bal0.balance_before")} AS inflow_vs_balance,
    coalesce(oagg.out_new_payees, 0)::DOUBLE AS outflow_new_payees_count,
    {div("coalesce(oagg.out_crypto, 0)", "oagg.out_24h")} AS outflow_crypto_share,
    {div("coalesce(oagg.out_cash, 0)", "oagg.out_24h")} AS cash_withdrawal_share,
    {div("ca.n_round_7d", "ca.n_in_7d")} AS inflow_round_share,
    {kw_share} AS inflow_remittance_keywords,
    {days_between("qa.t", "a.opened_at::TIMESTAMPTZ")} AS account_age_days,
    (CASE WHEN dorm.e IS NULL OR dorm.p IS NULL THEN {NAN}
          ELSE {days_between("dorm.e", "dorm.p")} END) AS dormant_then_active,
    coalesce(rfc.n, 0)::DOUBLE AS reported_fraud_count,
    {div("coalesce(ca.inflow_30d, 0)", income_upper_sql("c.income_band_monthly_eur"))} AS turnover_30d_vs_income,
    coalesce(shared.n, 0)::DOUBLE AS shared_device_clients,
    {NAN} AS hops_to_known_mule,
    {NAN} AS contact_change_days,
    {nz("c.age")} AS age,
    c.employment_status::VARCHAR AS employment_status,
    {nz(income_rank_sql("c.income_band_monthly_eur"))} AS income_band,
    c.customer_type::VARCHAR AS customer_type
FROM qa
JOIN accounts a ON a.account_id = qa.account_id
JOIN acc_ix ai ON ai.account_id = qa.account_id
LEFT JOIN customers c ON c.customer_id = qa.customer_id AND c.known_at <= qa.t
LEFT JOIN cagg ca ON ca.aix = ai.aix AND ca.t = qa.t
LEFT JOIN snew ON snew.aix = ai.aix AND snew.t = qa.t
LEFT JOIN oagg ON oagg.account_id = qa.account_id AND oagg.t = qa.t
LEFT JOIN bal0 ON bal0.account_id = qa.account_id AND bal0.t = qa.t
LEFT JOIN dwell ON dwell.account_id = qa.account_id AND dwell.t = qa.t
LEFT JOIN dorm ON dorm.account_id = qa.account_id AND dorm.t = qa.t
LEFT JOIN rfc ON rfc.account_id = qa.account_id AND rfc.t = qa.t
LEFT JOIN shared ON shared.account_id = qa.account_id AND shared.t = qa.t
ORDER BY qa.t, qa.account_id
"""


def account_labels_sql() -> str:
    """Account label at $cutoff: among direct (MULE/NOT_MULE) and derived-from-payment-label (MULE)
    rows, the one with the latest known_at is in effect (like ``effective_labels``)."""
    return """
WITH
direct AS (
    SELECT subject_id AS account_id, max(struct_pack(k := known_at, l := label, e := event_time)) AS r
    FROM labels WHERE subject_type = 'ACCOUNT' AND known_at <= $cutoff GROUP BY subject_id
),
peff AS (
    SELECT subject_id AS payment_id, max(struct_pack(k := known_at, l := label)) AS r
    FROM labels WHERE subject_type = 'PAYMENT' AND known_at <= $cutoff GROUP BY subject_id
),
der_rows AS (
    SELECT a.account_id, p.requested_at AS et, pe.r.k AS ka
    FROM peff pe JOIN payments p ON p.payment_id = pe.payment_id
    JOIN accounts a ON a.iban_hash = p.creditor_iban_hash
    WHERE pe.r.l = 'FRAUD'
    UNION ALL
    SELECT p.debtor_account_id, p.requested_at, pe.r.k
    FROM peff pe JOIN payments p ON p.payment_id = pe.payment_id
    WHERE pe.r.l = 'FRAUD_OTHER'
),
-- Derived rows known later than the last direct label (on a tie the direct one wins).
-- If any exist, MULE is in effect starting from the earliest of them: there are no later direct labels.
-- A direct MULE stays direct: the label is the same, and it takes effect earlier (its known_at is more precise).
der AS (
    SELECT r.account_id, min(r.et) AS et, min(r.ka) AS ka
    FROM der_rows r LEFT JOIN direct d ON d.account_id = r.account_id
    WHERE d.account_id IS NULL OR (r.ka > d.r.k AND d.r.l <> 'MULE')
    GROUP BY r.account_id
)
SELECT a.account_id,
       CASE WHEN der.account_id IS NOT NULL THEN 'MULE' ELSE d.r.l END AS label,
       (der.account_id IS NOT NULL) AS label_derived,
       CASE WHEN der.account_id IS NOT NULL THEN der.et ELSE d.r.e END AS label_event_time,
       CASE WHEN der.account_id IS NOT NULL THEN der.ka ELSE d.r.k END AS label_known_at
FROM (SELECT DISTINCT account_id FROM accounts) a
LEFT JOIN direct d ON d.account_id = a.account_id
LEFT JOIN der ON der.account_id = a.account_id
"""


def attach_mule_sql() -> str:
    """payee/sender_mule_score = max(mule_score) of account snapshots with as_of in (t − 24 h, t]."""
    from ti.features.definitions import MULE_SCORE_WINDOW_HOURS as W

    return f"""
WITH
pay AS (SELECT payment_id, payee_account_id, debtor_account_id, as_of FROM ptab),
ps AS (
    SELECT p.payment_id, max(s.mule_score) AS v FROM pay p JOIN stab s ON s.account_id = p.payee_account_id
     AND s.as_of <= p.as_of AND s.as_of > p.as_of - INTERVAL {W} HOUR GROUP BY p.payment_id
),
ss AS (
    SELECT p.payment_id, max(s.mule_score) AS v FROM pay p JOIN stab s ON s.account_id = p.debtor_account_id
     AND s.as_of <= p.as_of AND s.as_of > p.as_of - INTERVAL {W} HOUR GROUP BY p.payment_id
)
SELECT pay.payment_id, ps.v AS payee_mule_score, ss.v AS sender_mule_score
FROM pay LEFT JOIN ps ON ps.payment_id = pay.payment_id LEFT JOIN ss ON ss.payment_id = pay.payment_id
"""
