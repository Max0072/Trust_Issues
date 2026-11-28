"""SQL-определения признаков (DuckDB). Единственное место, где признаки считаются.

Каждый запрос работает по именованным отношениям (зарегистрированным таблицам Arrow):

* ``customers, accounts, devices, sessions, payees, transactions, payments, labels`` —
  сущности в stored-форме (все колонки схемы, отсутствующие — NULL);
* ``out_all`` — исходящие операции клиентов (:func:`out_all_sql`);
* ``q`` — запросы «платёж + момент» (:data:`PAYMENT_QUERY_COLUMNS`) или ``qa`` — «счёт + момент».

Офлайн-таблица регистрирует сущности целиком, онлайн-снимок — срез по клиенту и получателю
(всё, что может попасть в признак), поэтому значение признака в обоих режимах одно.

Правила момента: строка видна при ``known_at <= t``; окно «за N» — ``event_time`` в (t − N, t)
для истории платежа (текущий платёж не входит) и (t − N, t] для снимка счёта. Для «первого
видимого события пары» используется бегущий минимум ``event_time`` по порядку ``known_at``
и ASOF JOIN (``known_at <= t``): так видимость соблюдается без цикла по строкам.

Счётчики получателя по всем клиентам (payee_boc_senders_7d/30d, payee_new_senders_48h) —
оконные ``count(DISTINCT)`` по потоку событий IBAN, упорядоченному по ``known_at``, окно
[t − N, t): событие считается, когда о нём узнали (как инкрементальные счётчики PayeeStats).
Так популярный получатель (коммунальная служба) не раздувает соединение.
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

# Колонки отношения q (запрос признаков платежа).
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
)


def out_all_sql() -> str:
    """Исходящие операции клиентов: дебетовые проводки + поручения (кроме отменённых/отклонённых).

    Пара «поручение — его проводка» (payments.transaction_id) входит одной строкой: той стороной,
    о которой узнали раньше (при равных known_at — поручением). Правило не зависит от момента
    признака: на любом t пересчёт по ``filter_known(t)`` выбирает ту же сторону (раньше проводку
    исключали всегда, даже пока поручение ещё не было известно — утечка из будущего).
    ``is_own`` — только то, что видно по самой операции (категория OWN_TRANSFER); «получатель —
    свой счёт клиента» по accounts/payees зависит от момента признака и проверяется в запросах
    через :func:`own_pairs_cte` (``own_since <= t``). ``is_transfer`` — перевод получателю
    (не CARD, не OWN_TRANSFER / CASH_WITHDRAWAL): только такие строки идут в историю клиента.
    """
    return f"""
WITH ops AS (
    SELECT 'tx' AS src, x.transaction_id AS ref_id, a.customer_id, x.account_id, x.event_time, x.known_at,
           x.amount_eur, x.counterparty_iban_hash AS iban, x.counterparty_country AS country, x.category,
           x.payment_type, x.balance_after + x.amount_eur AS balance_before,
           (x.payment_type <> 'CARD' AND coalesce(x.category, '') NOT IN {sql_in(NON_TRANSFER_CATEGORIES)}) AS is_transfer
    FROM transactions x JOIN accounts a ON a.account_id = x.account_id
    WHERE x.direction = 'DEBIT'
      AND NOT EXISTS (SELECT 1 FROM payments lp WHERE lp.transaction_id = x.transaction_id
                                                AND lp.known_at <= x.known_at)
    UNION ALL
    SELECT 'pmt', p.payment_id, p.customer_id, p.debtor_account_id, p.requested_at, p.known_at,
           p.amount_eur, p.creditor_iban_hash, p.creditor_country, NULL::VARCHAR,
           p.payment_type, NULL::DOUBLE, TRUE
    FROM payments p
    WHERE (p.outcome IS NULL OR p.outcome NOT IN {sql_in(EXCLUDED_OUTCOMES)})
      AND NOT EXISTS (SELECT 1 FROM transactions lx JOIN accounts la ON la.account_id = lx.account_id
                      WHERE lx.transaction_id = p.transaction_id AND lx.direction = 'DEBIT'
                        AND lx.known_at < p.known_at)
)
SELECT o.src, o.ref_id, o.customer_id, o.account_id, o.event_time, o.known_at, o.amount_eur, o.iban,
       o.country, o.category, o.payment_type, o.balance_before,
       (coalesce(o.category, '') = 'OWN_TRANSFER') AS is_own,
       o.is_transfer
FROM ops o
"""


def own_pairs_cte() -> str:
    """CTE ``own_pairs(customer_id, iban, own_since)``: с какого момента IBAN — свой счёт клиента.

    Счёт клиента (accounts) — с открытия (``event_time``, как и видимость accounts в
    :data:`ti.features.frames.VISIBLE_FROM`); получатель с ``is_own_account`` — с ``known_at``.
    Пара своя на момент t, если ``own_since <= t``.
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
    """q из сущности payments (офлайн)."""
    where = f"WHERE {as_of_filter}" if as_of_filter else ""
    return f"""
SELECT payment_id, customer_id, debtor_account_id, amount, currency, amount_eur,
       creditor_iban_hash AS iban, creditor_country AS payee_country, creditor_bank_code AS payee_bank_code,
       creditor_name, remittance_info, payment_type, vop_result, vop_overridden, channel,
       device_id, session_id, requested_at AS t, bank_fraud_score
FROM payments {where}
"""


def payment_features_sql(*, has_remittance: bool, has_trusted_contact: bool) -> str:
    """Признаки платежа (feature_names(PAYMENT)) и факты (fact_*) для каждой строки q."""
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
    institution = (
        "coalesce(prow.institution_type, pany.institution_type, "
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
                           own := is_own_account)) AS r
    FROM payees WHERE iban_hash IS NOT NULL GROUP BY ALL
),
prow AS (
    SELECT q.payment_id, p.r.it AS institution_type, p.r.nt AS name_type, p.r.ca AS created_at,
           p.r.own AS is_own_account
    FROM q ASOF JOIN payees_d p ON p.customer_id = q.customer_id AND p.iban_hash = q.iban AND p.known_at <= q.t
),
payees_any AS (
    SELECT iban_hash, known_at, max(struct_pack(c := customer_id, p := payee_id, it := institution_type)).it AS it
    FROM payees WHERE iban_hash IS NOT NULL GROUP BY ALL
),
pany AS (
    SELECT q.payment_id, p.it AS institution_type
    FROM q ASOF JOIN payees_any p ON p.iban_hash = q.iban AND p.known_at <= q.t
),
dev AS (
    SELECT q.payment_id, d.first_seen_at, d.platform, d.is_trusted
    FROM q JOIN devices d ON d.device_id = q.device_id AND d.customer_id = q.customer_id AND d.known_at <= q.t
),
ses AS (
    SELECT q.payment_id, s.* EXCLUDE (session_id, customer_id, device_id, event_time, known_at)
    FROM q JOIN sessions s ON s.session_id = q.session_id AND s.known_at <= q.t
),
H AS (
    SELECT q.payment_id, q.t, q.iban AS q_iban, e.iban, e.event_time, e.amount_eur, e.country, e.category,
           e.balance_before
    FROM q JOIN ev e ON e.customer_id = q.customer_id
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
    SELECT DISTINCT q.payment_id, q.customer_id, h.iban, q.t
    FROM H h JOIN q ON q.payment_id = h.payment_id
    WHERE h.iban IS NOT NULL AND h.event_time > q.t - INTERVAL {R} DAY
    UNION
    SELECT payment_id, customer_id, iban, t FROM q WHERE iban IS NOT NULL
),
pf AS (
    SELECT p.payment_id, p.iban, CASE WHEN {_not_own("e", "p.t")} THEN e.pf END AS pf
    FROM pairs p ASOF LEFT JOIN ev_pf e ON e.customer_id = p.customer_id AND e.iban = p.iban AND e.known_at <= p.t
),
hist AS (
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
        count(DISTINCT h.iban) FILTER (WHERE h.event_time > h.t - INTERVAL {R} DAY
                                       AND pf.pf > h.t - INTERVAL {R} DAY) AS new_payees_30,
        sum(h.amount_eur) FILTER (WHERE h.event_time > h.t - INTERVAL {SPLIT_HOURS} HOUR
                                  AND pf.pf > h.t - INTERVAL {SPLIT_HOURS} HOUR) AS split_amt,
        count(*) FILTER (WHERE h.event_time > h.t - INTERVAL {SPLIT_HOURS} HOUR
                         AND pf.pf > h.t - INTERVAL {SPLIT_HOURS} HOUR) AS split_cnt
    FROM H h
    LEFT JOIN pf ON pf.payment_id = h.payment_id AND pf.iban = h.iban
    LEFT JOIN cust c ON c.payment_id = h.payment_id
    GROUP BY h.payment_id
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
-- Поправка оконных счётчиков: отправитель, для которого IBAN — его свой счёт на момент t,
-- не считается (своя пара на t исключает все её события; таких пар мало, соединение дешёвое).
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
    -- факты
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
    -- платёж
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
    -- получатель
    {b2f("NOT (cpf.pf IS NOT NULL AND cpf.pf < q.t)")} AS payee_is_new,
    {minutes_between("q.t", "prow.created_at")} AS minutes_since_payee_added,
    coalesce(hist.payee_60, 0)::DOUBLE AS payee_prior_payments_60d,
    {div("q.amount_eur", "hist.payee_median")} AS payee_amount_growth,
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
    -- клиент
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
    -- история
    (CASE WHEN chist.first_et IS NULL THEN 0.0 ELSE {days_between("q.t", "chist.first_et")} END) AS history_days,
    coalesce(hist.n_payees, 0)::DOUBLE AS n_payees_180d,
    coalesce(hist.n_pay, 0)::DOUBLE AS n_payments_180d,
    {nz("hist.p95")} AS p95_amount,
    coalesce(hist.out_30, 0)::DOUBLE AS out_count_30d,
    coalesce(hist.new_payees_30, 0)::DOUBLE AS new_payees_30d,
    {nz("hist.max_bal_share")} AS max_balance_share_hist,
    {div("hist.n_supplier", "hist.n_cat")} AS supplier_share,
    -- движение денег
    (CASE WHEN c.customer_id IS NULL THEN {NAN} ELSE coalesce(mm.savings_moved, 0)::DOUBLE END) AS savings_moved_7d,
    (CASE WHEN c.customer_id IS NULL THEN {NAN}
          ELSE (coalesce(mm.loan_in, 0) + greatest(0, -coalesce(mm.min_balance, 0)))::DOUBLE END) AS loan_or_overdraft_7d,
    (coalesce(hist.split_amt, 0) + CASE WHEN {cur_new24} THEN q.amount_eur ELSE 0 END)::DOUBLE AS amount_to_new_payees_24h,
    (coalesce(hist.split_cnt, 0) + CASE WHEN {cur_new24} THEN 1 ELSE 0 END)::DOUBLE AS count_to_new_payees_24h,
    -- сессия и устройство
    {hours_between("q.t", "dev.first_seen_at")} AS device_age_hours,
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
    -- внешние скоры
    {nz("q.bank_fraud_score")} AS bank_fraud_score,
    {NAN} AS sender_mule_score,
    -- служебное для онлайн-снимка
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
LEFT JOIN dev ON dev.payment_id = q.payment_id
LEFT JOIN ses s ON s.payment_id = q.payment_id
LEFT JOIN hist ON hist.payment_id = q.payment_id
LEFT JOIN pf cpf ON cpf.payment_id = q.payment_id AND cpf.iban = q.iban
LEFT JOIN psend ON psend.payment_id = q.payment_id
LEFT JOIN chist ON chist.payment_id = q.payment_id
LEFT JOIN mm ON mm.payment_id = q.payment_id
LEFT JOIN wl ON wl.payment_id = q.payment_id
ORDER BY q.t, q.payment_id
"""


def payment_labels_sql() -> str:
    """Действующая на $cutoff метка платежа: label, scam_type, label_known_at."""
    return """
SELECT subject_id AS payment_id,
       max(struct_pack(k := known_at, l := label, s := scam_type)) AS r
FROM labels WHERE subject_type = 'PAYMENT' AND known_at <= $cutoff
GROUP BY subject_id
"""


def account_snapshots_sql() -> str:
    """qa для обучения: каждый счёт BoC, открытый к моменту снимка, на каждый момент из ``snaps(t)``.

    Сетка одна для всех счетов (полночь UTC, :func:`ti.features.offline.mule_grid_moment`): по ней же
    считается онлайн-оценка модели 3, поэтому payee/sender_mule_score в обоих режимах — максимум
    оценок счёта по одним и тем же снимкам.
    """
    return """
SELECT DISTINCT a.account_id, a.customer_id, m.t
FROM snaps m
JOIN accounts a ON a.event_time <= m.t
"""


def account_features_sql(*, has_tx_remittance: bool) -> str:
    """Признаки счёта (feature_names(ACCOUNT)) для каждой строки qa(account_id, customer_id, t)."""
    kw = remittance_group_sql("c.remittance_info")
    round_cond = "CAST(round(c.amount_eur * 100) AS BIGINT) % 10000 = 0"
    kw_share = div("ca.n_kw_7d", "ca.n_in_7d") if has_tx_remittance else NAN
    crypto = sql_in(CRYPTO_INSTITUTIONS)
    return f"""
WITH
cred AS (
    SELECT x.account_id, x.event_time, x.known_at, x.amount_eur, x.counterparty_iban_hash AS sender, x.remittance_info
    FROM transactions x JOIN accounts a ON a.account_id = x.account_id
    WHERE x.direction = 'CREDIT' AND coalesce(x.category, '') <> 'OWN_TRANSFER'
      AND NOT EXISTS (SELECT 1 FROM accounts o WHERE o.customer_id = a.customer_id AND o.iban_hash = x.counterparty_iban_hash)
),
C30 AS (
    SELECT qa.account_id, qa.t, c.event_time, c.amount_eur, c.sender, c.remittance_info
    FROM qa JOIN cred c ON c.account_id = qa.account_id
     AND c.event_time <= qa.t AND c.event_time > qa.t - INTERVAL {RECENT_DAYS} DAY AND c.known_at <= qa.t
),
cagg AS (
    SELECT c.account_id, c.t,
        sum(c.amount_eur) FILTER (WHERE c.event_time > c.t - INTERVAL {SPLIT_HOURS} HOUR) AS inflow_24h,
        sum(c.amount_eur) AS inflow_30d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY) AS n_in_7d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY AND {round_cond}) AS n_round_7d,
        count(*) FILTER (WHERE c.event_time > c.t - INTERVAL {SENDERS_SHORT_DAYS} DAY
                         AND {kw} <> '{REMITTANCE_NONE}') AS n_kw_7d
    FROM C30 c GROUP BY ALL
),
sfirst AS (
    SELECT account_id, t, sender, min(event_time) AS first_et FROM C30 WHERE sender IS NOT NULL GROUP BY ALL
),
snew AS (
    SELECT account_id, t, count(*) FILTER (WHERE first_et > t - INTERVAL {NEW_SENDERS_HOURS} HOUR) AS new_senders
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
    SELECT qa.account_id, qa.t, o.ref_id, o.customer_id, o.event_time, o.amount_eur, o.iban, o.category
    FROM qa JOIN aout o ON o.account_id = qa.account_id
     AND o.event_time <= qa.t AND o.event_time > qa.t - INTERVAL {SPLIT_HOURS} HOUR AND o.known_at <= qa.t
     AND {_not_own("o", "qa.t")}
),
-- тип учреждения получателя — последняя строка payees с known_at <= момента снимка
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
    SELECT qa.account_id, qa.t, x.event_time, x.transaction_id, x.direction, x.amount_eur, x.balance_after
    FROM qa JOIN transactions x ON x.account_id = qa.account_id
     AND x.event_time <= qa.t AND x.event_time > qa.t - INTERVAL {NEW_SENDERS_HOURS} HOUR AND x.known_at <= qa.t
),
bal0 AS (
    SELECT account_id, t,
        min(struct_pack(e := event_time, i := transaction_id,
            b := balance_after - CASE WHEN direction = 'CREDIT' THEN amount_eur ELSE -amount_eur END)).b AS balance_before
    FROM T48 WHERE event_time > t - INTERVAL {SPLIT_HOURS} HOUR GROUP BY ALL
),
flows AS (
    SELECT account_id, t, event_time, 0 AS kind FROM C30 WHERE event_time > t - INTERVAL {SPLIT_HOURS} HOUR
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
-- первая проводка окна 48 ч и предыдущая проводка счёта, видимая на момент снимка (known_at <= t)
first48 AS (
    SELECT account_id, t, min(struct_pack(e := event_time, i := transaction_id)) AS f FROM T48 GROUP BY ALL
),
dorm AS (
    SELECT f.account_id, f.t, f.f.e AS e, max(x.event_time) AS p
    FROM first48 f LEFT JOIN transactions x ON x.account_id = f.account_id AND x.known_at <= f.t
     AND (x.event_time < f.f.e OR (x.event_time = f.f.e AND x.transaction_id < f.f.i))
    GROUP BY ALL
),
plab AS (
    SELECT l.subject_id AS payment_id, l.label, l.known_at, coalesce(l.case_id, l.subject_id) AS case_key,
           p.creditor_iban_hash AS iban
    FROM labels l JOIN payments p ON p.payment_id = l.subject_id
    WHERE l.subject_type = 'PAYMENT'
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
shared AS (SELECT account_id, t, count(DISTINCT customer_id) AS n FROM shared_pairs GROUP BY ALL),
dismissed AS (
    SELECT qa.account_id, qa.t, max(l.known_at) AS last_dismissed
    FROM qa JOIN labels l ON l.subject_type = 'ACCOUNT' AND l.subject_id = qa.account_id
     AND l.label = 'NOT_MULE' AND l.known_at <= qa.t
    GROUP BY ALL
)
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
    c.customer_type::VARCHAR AS customer_type,
    {days_between("qa.t", "dismissed.last_dismissed")} AS analyst_dismissed_days
FROM qa
JOIN accounts a ON a.account_id = qa.account_id
LEFT JOIN customers c ON c.customer_id = qa.customer_id AND c.known_at <= qa.t
LEFT JOIN cagg ca ON ca.account_id = qa.account_id AND ca.t = qa.t
LEFT JOIN snew ON snew.account_id = qa.account_id AND snew.t = qa.t
LEFT JOIN oagg ON oagg.account_id = qa.account_id AND oagg.t = qa.t
LEFT JOIN bal0 ON bal0.account_id = qa.account_id AND bal0.t = qa.t
LEFT JOIN dwell ON dwell.account_id = qa.account_id AND dwell.t = qa.t
LEFT JOIN dorm ON dorm.account_id = qa.account_id AND dorm.t = qa.t
LEFT JOIN rfc ON rfc.account_id = qa.account_id AND rfc.t = qa.t
LEFT JOIN shared ON shared.account_id = qa.account_id AND shared.t = qa.t
LEFT JOIN dismissed ON dismissed.account_id = qa.account_id AND dismissed.t = qa.t
ORDER BY qa.t, qa.account_id
"""


def account_labels_sql() -> str:
    """Метка счёта на $cutoff: из прямых (MULE/NOT_MULE) и выведенных из меток платежей (MULE)
    действует строка с самым поздним known_at (как ``effective_labels``)."""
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
-- Выведенные строки, известные позже последней прямой метки (при равенстве побеждает прямая).
-- Если такие есть, действует MULE начиная с самой ранней из них: позже прямых меток нет.
-- Прямая MULE остаётся прямой: метка та же, а действует она раньше (её known_at точнее).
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
    """payee/sender_mule_score = max(mule_score) снимков счёта с as_of в (t − 24 ч, t]."""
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
