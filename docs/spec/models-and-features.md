# Trust Issues — models and features

Nov 28, 2026 · @Max

## Summary

A decision is built in two layers. The models estimate probabilities; the decision layer turns them into actions. The models know nothing about friction budgets or money. The decision layer has no learning: only thresholds and rules.

- **Models** — gradient boosting on features, trained with cross-entropy. Output: the model probability (sigmoid or softmax of the logit) and feature contributions (TreeSHAP).
- **Decision layer** — threshold settings (friction budgets → level thresholds, segments, question flows, cooling-off) and rules on facts (own account, watchlist, materiality cap).
- **Catalog reasons** remain the vocabulary of explanations: feature contributions are summed into their reason codes; the texts for the customer and the analyst do not change.

There are no hand-set signal weights. Why: experiments 1–3 of trial run 6 in the development log (sections 7–9; the log is not part of this repository).

The feature registry in code is `ti.contracts.features` (`PAYMENT_FEATURES`, `ACCOUNT_FEATURES`; file `src/ti/contracts/features.py`), feature set version `fs-1.3`. The tables below match it; if they diverge, the code is right. Shared windows, keyword lists and SQL fragments are in `src/ti/features/definitions.py`.

fs-1.2 clarification of 2026-11-29: `count_to_new_payees_24h` counts distinct new payees, not payments; `payee_amount_growth` is set only when there are 3 or more past payments to the payee; `payee_institution_type` has a fallback step by the payee's bank (only CRYPTO\_VASP / EMI). The feature set version did not change; the models were retrained.

fs-1.3: payee familiarity comes from the payment history, not from the payee record. New features `payee_prior_payments_180d` and `days_since_first_payment_to_payee`; `payee_is_new` is 1 only when the customer has no earlier accepted payment to this IBAN and no payee record older than 7 days (`PAYEE_RECORD_ESTABLISHED_DAYS`). "Accepted" means known at payment time and not `CANCELLED_BY_CUSTOMER` or `REJECTED` (`EXCLUDED_OUTCOMES`): a cancelled or rejected payment never makes a payee familiar. Online, a payment stopped with CHALLENGE or stronger enters the history only after `confirm_execution` (ALLOW and WARN enter at once). `device_age_hours` counts from the earliest of `Device.first_seen_at` and the customer's earlier accepted payments or bookings from that device (`payments.device_id`, `transactions.device_id`).

## Three models

Models 1 and 3 are about money; model 2 is about convenience: its error gives the wrong question, not lost money.

| Model | What it predicts | Loss | Trained on | Where the output goes |
| --- | --- | --- | --- | --- |
| 1. Fraud model (payment risk) | P(payment made under a fraudster's influence) | binary cross-entropy | all FRAUD and HONEST cases | level thresholds ALLOW … HOLD |
| 2. Scam type model | P(SAFE\_ACCOUNT / INVESTMENT / ROMANCE / INVOICE / PURCHASE / OTHER \| fraud) | multiclass cross-entropy | FRAUD cases with a scam type given | question flow and customer text |
| 3. Mule model | P(an account at the bank is a mule) | binary cross-entropy | confirmed alerts and a random sample of manual checks | account actions MONITOR … FREEZE\_AND\_REPORT; features `payee_mule_score` and `sender_mule_score` of model 1 |

- **The risk level is not a separate model.** Model 1 returns one number; the levels are thresholds on it in the decision layer.
- **Scam type is a separate model** because its labels differ: not every case has a type. In one multiclass model, cases without a type would have to be dropped, and the main model would get worse.
- **Mules are a separate model**: a different subject (an account, not a payment), asynchronous scoring, different features and labels. An error here costs more: an honest customer's account gets blocked. In the service, the mule model scores the accounts of the serving history on a daily grid (midnight UTC); when the day changes, the decision engine recomputes the scores in the background. The payment features take the maximum score of the account over the last 24 h (`MULE_SCORE_WINDOW_HOURS`).

## Input of models 1 and 2: payment features

The input is features, not weighted signals: the model finds the shape of the dependency and the cut points itself. 78 features. "Reason code" is the code a SHAP contribution is summed into ("—": context, not shown to the customer). The "Data" column says which fields of the data specification ([data-spec.md](data-spec.md)) the feature is computed from; "always NaN" means the registry has the computation but the current version has no data for it. The three most useful features are payee\_boc\_senders, savings\_moved\_7d, payment\_type.

| Group | Feature | Type | Reason code | Data |
| --- | --- | --- | --- | --- |
| Payment | amount\_eur\_log — log1p(amount in EUR) | number | AMOUNT\_X\_P95 | yes (amount\_eur) |
| Payment | amount\_x\_p95 — amount / p95 of outgoing payments over 180 days, not blended with the segment | number | AMOUNT\_X\_P95 | yes |
| Payment | amount\_vs\_max — amount / historical maximum of outgoing payments | number | AMOUNT\_X\_P95 | yes |
| Payment | amount\_share\_of\_balance — amount / balance of the debited account at payment time | number | AMOUNT\_X\_P95 | yes (balance\_after) |
| Payment | amount\_vs\_income — amount / upper bound of monthly income (for 5000+ a nominal 10,000 EUR) | number | AMOUNT\_X\_P95 | yes |
| Payment | is\_round\_amount — amount is a multiple of 100 EUR | yes / no | — | yes |
| Payment | payment\_type: SEPA\_INSTANT / SEPA\_CT / SWIFT / INTERNAL | category | INSTANT\_PAYMENT | yes |
| Payment | currency\_differs — payment currency is not the account currency | yes / no | — | yes |
| Payment | remittance\_keywords — keyword group of the remittance text: INVESTMENT / SAFE\_ACCOUNT / COLLATERAL / TAX / NONE; remittance\_empty | category, yes / no | SUSPICIOUS\_REFERENCE | yes (remittance\_info) |
| Payment | remittance\_name\_mismatch — remittance text does not match the payee | yes / no | SUSPICIOUS\_REFERENCE | always NaN: no text parsing |
| Payment | channel: MOBILE / WEB / BRANCH | category | — | yes |
| Payment | channel\_unusual — channel differs from the customer's primary\_channel | yes / no | UNUSUAL\_BEHAVIOUR | yes |
| Payment | hour\_vs\_usual — share of the customer's outgoing payments over 180 days made at this hour of day | number | UNUSUAL\_BEHAVIOUR | yes (from transactions) |
| Payment | minutes\_since\_login — minutes from session login to the payment | number | UNUSUAL\_BEHAVIOUR | yes (login\_at) |
| Payee | payee\_is\_new — no earlier accepted payment by the customer to this IBAN and no payee record older than 7 days | yes / no | NEW\_PAYEE | yes |
| Payee | minutes\_since\_payee\_added — minutes since Payee.created\_at; empty if there is no record | number | NEW\_PAYEE | yes (payees.created\_at, optional) |
| Payee | payee\_prior\_payments\_180d — accepted payments by the customer to this IBAN over 180 days before the payment (cancelled and rejected excluded) | number | NEW\_PAYEE | yes |
| Payee | days\_since\_first\_payment\_to\_payee — days since the customer's first accepted payment to this IBAN; empty if none | number | NEW\_PAYEE | yes |
| Payee | payee\_prior\_payments\_60d | number | REPEAT\_GROWING\_PAYEE | yes |
| Payee | payee\_amount\_growth — amount / median of past payments to this IBAN over 180 days; empty if there are fewer than 3 such payments (PAYEE\_GROWTH\_MIN\_PAYMENTS) | number | REPEAT\_GROWING\_PAYEE | yes |
| Payee | payee\_institution\_type: BANK / NEOBANK / EMI / CRYPTO\_VASP / UNKNOWN — the customer's payee record, else any record of this IBAN, else by the payee's bank (bank code from the IBAN): if all payees records of that bank known at payment time are CRYPTO\_VASP (or all are EMI), that type; else BANK for an account at our bank, else UNKNOWN | category | CRYPTO\_OR\_EMI\_PAYEE | yes |
| Payee | payee\_bank\_code — bank code from the IBAN (`CY:002`) | category (many values) | CRYPTO\_OR\_EMI\_PAYEE | yes |
| Payee | payee\_country, payee\_country\_differs — not the customer's country of residence | category, yes / no | FIRST\_FOREIGN\_TRANSFER | yes |
| Payee | first\_foreign\_180d — first foreign transfer in 180 days | yes / no | FIRST\_FOREIGN\_TRANSFER | yes |
| Payee | vop\_result: MATCH / CLOSE\_MATCH / NO\_MATCH / NOT\_AVAILABLE and vop\_overridden | category, yes / no | VOP\_MISMATCH\_OVERRIDDEN | yes |
| Payee | payee\_name\_type: PERSON / COMPANY / UNKNOWN | category | — | yes (payees.name\_type, optional) |
| Payee | payee\_boc\_senders\_7d, payee\_boc\_senders\_30d — how many distinct customers of the bank paid this IBAN | number | PAYEE\_MANY\_SENDERS | yes (from transactions and payment orders) |
| Payee | payee\_new\_senders\_48h — senders in the last 48 h who paid for the first time in 30 days | number | PAYEE\_MANY\_SENDERS | yes |
| Payee | payee\_mule\_score — model 3 output, maximum over 24 h | number | PAYEE\_MULE\_SCORE | yes |
| Supplier | supplier\_known — the customer has already paid this supplier | yes / no | — | yes (supplier identifiers or payee name) |
| Supplier | supplier\_prior\_payments\_count | number | — | yes |
| Supplier | supplier\_days\_since\_first\_payment | number | — | yes |
| Supplier | supplier\_distinct\_ibans\_count — distinct IBANs in payments to the supplier | number | SUPPLIER\_IBAN\_CHANGED | yes |
| Supplier | iban\_new\_for\_known\_supplier — the supplier is known, but has not been paid at this IBAN yet | yes / no | SUPPLIER\_IBAN\_CHANGED | yes |
| Supplier | supplier\_iban\_changed\_days\_ago — days since the first payment to the newest of the supplier's past IBANs | number | SUPPLIER\_IBAN\_CHANGED | yes |
| Customer | age — age in years | number | VULNERABILITY | yes |
| Customer | protection\_mode: STANDARD / ENHANCED | category | VULNERABILITY | yes |
| Customer | self\_declared\_vulnerability | yes / no | VULNERABILITY | yes |
| Customer | previous\_fraud\_victim | yes / no | VULNERABILITY | yes |
| Customer | digital\_days — days since the first login to the app | number | VULNERABILITY | yes (digital\_since) |
| Customer | customer\_type: RETAIL / SME / CORPORATE | category | — | yes |
| Customer | employment\_status | category | — | yes |
| Customer | income\_band (ordered number 0–3) | number | — | yes |
| Customer | kyc\_risk\_rating | category | — | yes |
| Customer | customer\_tenure\_days, account\_age\_days | number | — | yes |
| Customer | has\_trusted\_contact | yes / no | — | yes |
| History | history\_days — how many days of history; replaces hand blending of p95 with the segment | number | — | yes |
| History | n\_payees\_180d, n\_payments\_180d, p95\_amount | number | NEW\_PAYEE / AMOUNT\_X\_P95 | yes |
| History | out\_count\_30d, new\_payees\_30d | number | NEW\_PAYEE | yes |
| History | max\_balance\_share\_hist — largest balance share in a single payment | number | AMOUNT\_X\_P95 | yes |
| History | supplier\_share — share of payments in category SUPPLIER | number | — | yes (category) |
| Money movement | savings\_moved\_7d — EUR moved from SAVINGS / DEPOSIT to the current account over 7 days | number | SAVINGS\_DRAINED | yes (from transactions) |
| Money movement | loan\_or\_overdraft\_7d — recent loan or overdraft, amount | number | NEW\_LOAN | yes (LOAN account, category LOAN\_DISBURSEMENT) |
| Money movement | amount\_to\_new\_payees\_24h — EUR to new payees over 24 h, including the current payment; count\_to\_new\_payees\_24h — number of distinct new payees (IBANs) over 24 h, including the current one (two payments to the same new payee count as one) | number | SPLIT\_PAYMENTS | yes (from transactions and payment orders) |
| Session | device\_age\_hours — hours since the device first appeared for the customer: the earliest of Device.first\_seen\_at and the customer's earlier accepted payments from it | number | NEW\_DEVICE\_24H | yes (devices, payments.device\_id, transactions.device\_id) |
| Session | device\_platform: IOS / ANDROID / WEB, device\_is\_trusted | category, yes / no | NEW\_DEVICE\_24H | yes |
| Session | on\_active\_call | yes / no / unknown | ON\_ACTIVE\_CALL | yes |
| Session | call\_detection\_available | yes / no | — | yes (from platform) |
| Session | remote\_access\_active | yes / no / unknown | REMOTE\_ACCESS | yes |
| Session | screen\_sharing\_active — screen sharing (Android) | yes / no / unknown | REMOTE\_ACCESS | yes (Session, optional; source is the SDK) |
| Session | limit\_raised\_hours\_ago | number | LIMIT\_RAISED | yes |
| Session | password\_reset\_7d, payee\_added\_in\_session, iban\_pasted | yes / no | UNUSUAL\_BEHAVIOUR | yes |
| Session | ip\_country\_differs, vpn\_or\_proxy | yes / no / unknown | UNUSUAL\_BEHAVIOUR | yes (Session, optional) |
| Session | session\_duration\_s, amount\_pasted — behaviour in the session | number, yes / no | UNUSUAL\_BEHAVIOUR | yes (Session, optional; SDK, after MVP — usually NaN) |
| External scores | bank\_fraud\_score — score of the bank's fraud system, 0–1 | number | BANK\_FRAUD\_SCORE | yes |
| External scores | sender\_mule\_score — model 3 output for the sender's account | number | SENDER\_MULE\_SCORE | yes |

Supplier features are computed by the supplier key: the first non-empty of TIN, VAT, registration number (in the request: `supplier_tin`, `supplier_vat`, `supplier_reg_no`), else the normalised payee name. Only the customer's executed payments (a transaction or outcome EXECUTED) visible at payment time count. No key — NaN. Whether password\_reset\_7d, payee\_added\_in\_session and iban\_pasted are useful, like all the others, is for the model to decide.

## Rules for features

The model sees the data as it was at decision time, unprocessed; business rules apply after it.

1. **Missing is NaN, not 0.** "Unknown" and "no" are different values: an iOS app cannot see calls; the bank's history has no SDK signals. Boosting handles NaN itself (a missing category becomes `__NA__`, `CAT_MISSING`). The decision log stores null, not false.
2. **Snapshot at decision time.** Every decision writes all features, the payment facts and the versions of the models and of the configuration to the log. The training set is computed as of each event by the same code as the online snapshot, only over rows with `known_at` not later than the payment time. The log snapshots are needed to reproduce a decision and for drift in monitoring.
3. **Scores of other models — only as of the payment time.** payee\_mule\_score and sender\_mule\_score depend on complaints that arrive later; bank\_fraud\_score may have been trained on the same complaints. For them a check of the model without the feature is mandatory.
4. **Nothing is zeroed before the model.** The materiality cap (below 1,000 EUR, for SME and CORPORATE 5,000 EUR) is a rule on facts after the model: it limits the decision, not the features.
5. **Age as is.** The vulnerability formula v no longer exists; age is a sensitive feature, used to protect the customer.
6. **One model for all customers** with the feature customer\_type, no separate models per segment.

**Not used as input:**

- the watchlist — it is built from confirmed cases, that is, from labels, and stays a rule on facts in the decision layer;
- analyst dismissals of alerts (NOT\_MULE labels) — these are class 0 of model 3's target;
- answers to CHALLENGE questions — they appear after the decision;
- our past decisions on this payment, retries and cancellations — they are a consequence of the policy;
- identifiers (customer\_id, IBAN) — otherwise the model memorises specific people.

## Input of model 3: account features

The mule model scores only accounts held at the bank: external IBANs are known only through the watchlist. The gate of the earlier hand-written mule policy (account\_mule v4 from the dry run) is learned by the model itself; the only remaining rule is "do not restrict an account without an analyst's confirmation".

| Feature | Meaning | Reason code | Data |
| --- | --- | --- | --- |
| new\_senders\_48h — senders in the last 48 h who paid for the first time in 30 days | many strangers suddenly paying | MANY\_NEW\_SENDERS\_48H | yes |
| passthrough\_ratio\_24h — paid out / received over 24 h, at most 1; paid out = payment orders to new payees, except those cancelled by the customer; NaN if received < max(1,000 EUR, 50% of the balance) | money passes straight through | PASSTHROUGH\_FLOW | yes |
| dwell\_minutes — median minutes between inflow and outflow over 24 h | for a mule, minutes | PASSTHROUGH\_FLOW | yes (from transactions and payment orders) |
| inflow\_24h, inflow\_vs\_balance — inflow and its share of the balance before the inflow | scale of transit | PASSTHROUGH\_FLOW | yes |
| outflow\_new\_payees\_count — to how many new payees the money is spread over 24 h | fan-out along a chain | PASSTHROUGH\_FLOW | yes |
| outflow\_crypto\_share — share of outflow to CRYPTO\_VASP and EMI | cash-out to crypto | PASSTHROUGH\_FLOW | yes |
| cash\_withdrawal\_share — share of outflow as cash | cash-out at an ATM | PASSTHROUGH\_FLOW | yes (category CASH\_WITHDRAWAL) |
| inflow\_round\_share, inflow\_remittance\_keywords — shares of incoming payments over 7 days with a round amount and with scheme keywords | round amounts and typical remittance texts of inflows | VICTIM\_INFLOWS | yes (amount, remittance\_info) |
| account\_age\_days | new account | NEW\_ACCOUNT | yes |
| dormant\_then\_active — days without activity before the current activity | a bought or rented old account | NEW\_ACCOUNT | yes (from transactions) |
| turnover\_30d\_vs\_income — inflow over 30 days / KYC income upper bound | turnover does not fit income | TURNOVER\_KYC\_MISMATCH | yes |
| shared\_device\_clients — number of other customers on the same devices or IPs | one phone, several accounts | SHARED\_DEVICE | yes (devices: device\_id + customer\_id, ip\_hash) |
| hops\_to\_known\_mule — distance to a known mule over transfers and devices | mule networks are connected | MULE\_NETWORK | always NaN: graph distance is not computed in the current version |
| contact\_change\_days — days since a change of phone, e-mail or device | the account changed owner | ACCOUNT\_TAKEOVER | always NaN: AccountEvent is not in the upload format |
| age, employment\_status (STUDENT), income\_band, customer\_type | context: mules are often recruited among students; for a business many new senders are normal | — | yes |

In the target design, graph features (hops\_to\_known\_mule) are computed hourly in a batch. The current version does not compute them; `GET /v1/serving/accounts/{account_id}/graph` only lists an account's direct links (senders, payees, shared devices) for an analyst.

**Complaints about the account are not features (since `fs-1.2`).** The MULE label is derived from the same FRAUD complaints about payments to the account, so a complaint counter as a feature is label leakage: in training it almost equals the target, and in operation complaints arrive after the money is gone, when the mule has already done its job. The counter `reported_fraud_count` (only complaints known at snapshot time) stays a service column of the account table (`ACCOUNT_SIGNAL_COLUMNS`, in `extra_columns`): it does not go into the model and is needed only by the alert suppression rule — a new complaint after an analyst's dismissal lifts the suppression. The watchlist rule on payment facts (`on_watchlist`) does not change. hops\_to\_known\_mule, once it exists, will be computed from known mules, that is, also from labels: before enabling it, a leakage check (a rerun without the feature). The reason code REPORTED\_FRAUD stays in the catalog but no feature maps to it.

Days since a dismissed alert are not a feature: they would be computed from NOT\_MULE labels, that is, from class 0 of model 3's target. An analyst's dismissal works only through the alert suppression rule.

## Training and evaluation

The models learn a probability, not money: the decision layer counts money.

- **Algorithm:** gradient boosting, CatBoost. It handles categories with hundreds of values (country, the payee's bank code) and missing values itself. We do not compare with XGBoost: its input, loss, decision layer and TreeSHAP would be the same, and a second algorithm doubles training and the report.
- **Hyperparameters** (`TrainingParams`, `src/ti/contracts/service.py`; `src/ti/training/_fit.py`): 500 iterations (capped at 2,000), depth 6, learning rate 0.05, seed 42, `max_ctr_complexity` 2; early stopping after 50 rounds on valid, best iteration kept.
- **Loss:** cross-entropy — binary (`Logloss`) for models 1 and 3, multiclass (`MultiClass`) for model 2. Its minimum is reached only at the true probability.
- **Sample weight is 1, not the amount.** With amount weights, large honest payments dominate the model (experiment 3: "large amount means honest"). The amount is already among the features.
- **Classes are not balanced.** Oversampling and a class weight on fraud shift the probabilities up; if we balance for speed, we convert back.
- **No separate calibration.** The score is the raw CatBoost probability (Logloss → P(1), MultiClass → softmax); the binary score is clipped to at most 1 − 1e-6. The decision layer's actions depend only on the order of the scores (thresholds are fitted from friction budgets), so calibration gives nothing and on small data breaks the ranking. A model package (schema 2.1) is `model.cbm`, `manifest.json` and `report.json`.
- **Monotone constraints:** training with and without them and comparing — not in the current version.

**Metrics:**

| What we check | Metric |
| --- | --- |
| How well the probability matches the fraud share | log loss, Brier score; the "predicted vs. actual" curve and ECE — for reference |
| How well it ranks | PR-AUC (not ROC-AUC: under heavy imbalance it is too optimistic; ROC-AUC is reported as an extra only) |
| How much it saves (through the decision layer) | saved EUR and caught first payments at equal friction, by full backtest |
| How much it bothers | share of honest payments with an intervention and with a pause, share of honest customers with an intervention over 45 days |

For model 2 the report has log loss, Brier and accuracy (overall and per class) instead of PR-AUC.

**Before any model is released:**

1. Champion/challenger: a new model first runs in shadow next to the current one and must save more at the same friction (not in the current version: a CHALLENGER does not affect decisions and is not scored on live payments).
2. The control cases pass (see the table below; a "pharmacy" case is not defined in the current control cases).
3. Leakage check: a rerun without the suspicious feature.
4. Check on shifted data: train on one set of assumptions, check on another (not in the training pipeline; `datalab` can generate shifted sets with `--profile shift_schemes` or `shift_demography` for a manual check, see [datalab/README.md](../../datalab/README.md)).

### Automatic training pipeline

The service trains all three models itself on the data the bank uploaded through the API. A new model does not affect decisions until a person approves it. The endpoints are described in the [reference](../REFERENCE.md).

1. Start: manually via `POST /v1/training/runs` (or `ti train`), or automatically by monitoring: N new labels accumulated or feature (score) drift above tolerance. N and the tolerances come from the retraining policy (`/v1/settings/retraining-policy`; see "Monitoring and retraining" below; starting N = 200). New labels are labels of TRAINING versions committed after the release was trained; labels and outcomes from operation (`POST /v1/serving/labels`, operator decisions, `/v1/serving/payments/{id}/outcome`) are not counted and do not go into training until a person harvests them (`ti datasets export-serving` or `POST /v1/training/harvests`) and commits them as TRAINING; then they count like any other new labels. Drift over the decision log is an observation of operation: it can start training, but the training data is only TRAINING versions. Retraining is a person's decision on checked data: nothing goes from operation into training automatically. Quality monitoring of the current model (`GET /v1/monitoring`, `monitoring.summarize`) compares the log's decisions with operation labels and the release's training dataset — this is an observation; no data is passed to training. Moving operation data into training is done only by a person: `ti datasets export-serving <dir>` exports the current operation history (SERVING versions + labels from `POST /v1/serving/labels` and operator decisions + outcomes and payments from `data/events/` + the holdout mark from the decision log) in the upload format, with one label per payment by the feedback rules (data-spec.md, "Feedback from serving"): fraud from verdicts and complaints, honest only after maturity, everything else excluded; the person checks the directory and commits it as TRAINING: `ti datasets commit <dir>`.
2. An immutable dataset version is fixed.
3. Features are computed as of each event: only rows with `known_at` ≤ decision time are used (account table, then payment table).
4. Time split into train, valid and test (60 / 20 / 20 %); for model 3 by account, so that one account does not fall into two parts. Labels younger than the maturation window (`maturation_days`, default 30) are excluded as UNKNOWN. **Sample weights (model 1):** if the payment table carries `holdout` (data harvested from serving), a holdout row gets weight `min(1 / holdout_share, holdout_weight_cap)` (cap default 20; 0 turns weighting off) and every other row 1, in train and valid; metrics on test stay unweighted. Without the column nothing changes. The report notes how many rows were weighted; the package's `params` record `holdout_weight_cap` and `weighted_rows`. For model 3 the target 1 is the mule's snapshots from `label_event_time` on (earlier snapshots are excluded).
5. Models are trained in the order 3 → 1 → 2 (steps: mule, mule scores, fraud, scam type).
6. CatBoost is trained (valid is used for early stopping); the score is the raw probability.
7. Automatic quality and leakage checks run (table below).
8. A draft of thresholds is fitted from the friction budgets for the new model. The control cases are checked on the model with this draft.
9. The report is assembled.
10. A person approves the model and the threshold draft. The model becomes CHALLENGER, then CHAMPION.

**Why 3 → 1 → 2.** Model 1 gets model 3's score as the features `payee_mule_score` and `sender_mule_score`, so model 3 is trained first. Model 2 learns only on confirmed fraud and no one needs it as input, so it goes last. There is no feedback: model 3 does not read model 1's scores, otherwise its feature would change meaning with every new version of model 1.

**Mule score without leakage.** Model 3 trained on the whole period has already seen the labels of the same accounts. Its score in training would be more accurate than in operation, and model 1 would overrate this feature. So for each period the score is computed by a model 3 trained only on earlier periods (out-of-fold by time): the period is split into `oof_folds` + 1 parts (default 3 + 1); part k is scored by a model trained on parts < k; the first part gets NaN. The mule model that is released is trained on the whole period.

| Check | Rule | On failure |
| --- | --- | --- |
| Log loss on test | Not worse than the current model (CHAMPION; only if there is one) | Cannot approve |
| PR-AUC on test | Not worse than the current model (models 1 and 3 only; if test has one class, the comparison is by log loss) | Cannot approve |
| Feature from the future | No rows with `known_at` later than decision time | Training stops; the check is also recorded as blocking |
| Split overlap (model 3) | No account falls into two of train / valid / test | Cannot approve |
| Suspiciously strong feature | Importance share of one feature above the threshold (`dominant_feature_share`, 0.5) | Feature goes into the report; a person decides |
| Rerun without the score (`payee_mule_score`, `sender_mule_score`, `bank_fraud_score`; model 1 only, skipped if the feature has under 1% of importance) | Without the feature, PR-AUC on test drops by no more than 0.1 (log loss rise if PR-AUC is undefined) | Feature goes into the report; a person decides |
| Control case: Despina (`maria_safe_account`) | Not below COOLING\_OFF | Cannot approve |
| Control case: Andreas pays his usual supplier (`andreas_usual_supplier`) | ALLOW | Cannot approve |
| Control case: IBAN swap for Andreas from 1,000 EUR (`andreas_new_iban`) | Not below CHALLENGE | Cannot approve |

The control cases are not hard-coded: they come from `control_cases.json` in the upload (expected `expect_at_least` / `expect_at_most`); the three above are the ones in the generated data and the bundled sample. They are checked on the new models with the threshold draft against the serving history; a case whose customer is not in that history is skipped with a warning. If the active settings changed after training, approval first rebuilds the threshold draft from them and rechecks the control cases.

"Cannot approve" means without `force`; an approval with `force` is recorded in the registry (`forced_approval`) together with the reason. If a model has only one class in all the data, it cannot be trained: the run ends `FAILED` with the reason. When some parts lack data, training goes on and the reasons go into the run's warnings.

**Report** (`GET /v1/training/models/{version}/report`; run status and warnings — `GET /v1/training/runs/{id}`): log loss, Brier, PR-AUC (accuracy for model 2) per split, the reference "predicted vs. actual" curve and ECE on test (they affect nothing), feature importance, comparison with the current model, results of the checks and control cases (decision, score, threshold, segment, outcome). Saved euros at equal friction are in the threshold draft's fit report (`fit_report.segments[].saved_eur`), not in the model report.

**Model statuses.** CANDIDATE: trained, waiting for approval. CHALLENGER: approved, does not affect decisions (scoring next to the current model on live payments is not in the current version). CHAMPION: makes decisions; the three models of one run and their decision configuration are released together as one release. RETIRED: a past production version. Rolling back to the previous release is one command. The word SHADOW refers only to the decision mode (mode of the service, of the configuration or of the request).

## Decision layer

The decision layer turns a probability into an action; it has no learning. It consists of **threshold settings** (budgets → thresholds, segments, question flows, cooling-off) and three **rules on facts** of the payment (own account, watchlist, materiality cap). Without released models (CHAMPION) there are no decisions: 503 `not_ready`; there is no "rules on facts only" mode. The order for a payment:

1. **Own account** — a transfer to the customer's own account → ALLOW (`own_account_action`), the models are not called.
2. **Level thresholds** on P(fraud) are fitted by sorting under the friction budgets, separately per segment (`retail_payment`, `retail_enhanced`, `sme_payment`). The base of the budgets is payments **without a complaint** (no complaint, label `HONEST`): the bank does not know that a payment is honest, only that there was no complaint.
   - CHALLENGE and above — no more than X% of payments without a complaint;
   - COOLING\_OFF and above — no more than Y% (without this budget the optimiser turns all interventions into pauses, experiment 2);
   - HOLD — by analyst capacity, cases per day;
   - WARN — half of the lowest assigned stopping threshold (normally CHALLENGE).
3. **Materiality cap:** below the segment's `materiality_min_amount_eur` (1,000 EUR for RETAIL, 5,000 EUR for SME and CORPORATE) the decision is at most WARN, except payments to crypto exchanges and EMIs, abroad, and to payees with `payee_mule_score` of at least 0.5 (`materiality_exceptions`).
4. **Watchlist** → HOLD at any amount; an established internal payee (an account at the bank that the customer first paid before the account's first MULE label became known, amount below the segment's materiality floor) → COOLING\_OFF. A match in the watchlist store (entries added through the watchlist API) never counts as established. The result = the maximum of the decision from steps 2–3 and this rule.
5. **Answers to questions** can only raise the decision: an alarming answer → HOLD (`alarming_answer_action`).

Mode: the decision is applied (`applied_action = decision`) only in LIVE; if SHADOW is set in the service mode, the decision configuration or the request, `applied_action = ALLOW` and the decision is only written to the log. A new installation starts in SHADOW.

**Default configuration** (`src/ti/decision/_defaults.py`): the starting values before thresholds are fitted for a model.

| Segment | Customers | CHALLENGE+ budget | COOLING\_OFF+ budget | HOLD cases per day | Materiality floor | Cooling-off |
| --- | --- | --- | --- | --- | --- | --- |
| `retail_payment` | RETAIL, STANDARD | 2% | 1% | 40 | 1,000 EUR | 24 h |
| `retail_enhanced` | RETAIL, ENHANCED | 4% | 2% | 10 | 1,000 EUR | 48 h |
| `sme_payment` | SME and CORPORATE, any protection mode | 2% | 1% | 10 | 5,000 EUR | 24 h |

Starting thresholds in every segment: HOLD 0.62, COOLING\_OFF 0.31, CHALLENGE 0.12, WARN 0.04. `holdout_share` 0.01. Questions expire after 30 minutes.

**Question flows.** The most likely class of model 2 picks the flow (`scam_type_flows`): SAFE\_ACCOUNT → `safe_account_scam`, INVESTMENT → `investment_scam`, ROMANCE → `romance_scam`, INVOICE → `invoice_change`, PURCHASE and OTHER → `general_scam` (also the default flow). The flows and their questions are part of the decision configuration; the question texts are currently in Russian.

**Threshold fitting.** Thresholds are fitted by sorting the scores under the budgets on the last third of the history period; an unreachable budget goes into the fit report as a warning.

- *Floors and order.* Level threshold = max(the lowest threshold within the budget, the floor `threshold_fit.min_challenge_score` / `min_cooling_off_score` / `min_hold_score`, by default 0.02 / 0.05 / 0.5) — otherwise random payments get an action on the tail of near-zero scores. Thresholds strictly increase CHALLENGE < COOLING\_OFF < HOLD; if the budget does not separate an action from its milder neighbour, the action is not assigned in the segment (a warning; its payments stay with the neighbour). The exception is HOLD: if its threshold is not above the pause threshold and the HOLD budget (cases per day) allows it, HOLD is set strictly above the pause (`basis` = `above_cooling_off`, warning "HOLD threshold raised to the pause threshold") — otherwise a payment with score 0.99 would get a pause instead of a hold. A tie of equal scores at the boundary stays below the threshold — the share does not exceed the budget.
- *Small segments.* With fewer than `min_segment_payments` payments (500) or `min_segment_fraud` FRAUD (5) in the window, thresholds are fitted on payments of segments with the same customer type, then of all segments, with the segment's own budgets and rules; HOLD capacity is scaled by the number of payments. If there are no payments without a complaint anywhere, the segment keeps its base thresholds (`threshold_source` = base).
- *Unreported fraud.* The "no complaint" class has two parts: truly honest payments and fraud that was not reported; a pause on the second is a goal, not friction. So the effective budget = the allowed friction for honest payments + the segment's `budgets.expected_unreported_fraud_share` (share 0–1, default 0; the source of the value is `expected_unreported_fraud_source`), at most 1. The correction is added to CHALLENGE+ and COOLING\_OFF+ and does not change HOLD capacity. "Budget met" compares the share of stopped payments without a complaint with the effective budget.
- *Report.* `fit_report.segments[]`: `threshold_source` (segment / customer\_type / all / base / config), `fitted_on`, `levels` (threshold, threshold from the budget, floor, `basis`), `budget` (original budgets, correction, effective budgets), saved EUR. The same in simulate and `dry_run`. The Lagrangian and MILP from experiment 2 (the "saved EUR vs. intervention share" curve and an estimate of how much more can be gained) and expected loss (P × amount) as analytics and case priority — not in the current version.

**Thresholds for a new model.** Each model has its own score scale, so thresholds are tied to the model version. For each new model the service builds a threshold draft from the same budgets, and the draft is released together with the model. The configuration changes via `PATCH` or `PUT /v1/settings/decision-config` and before it is written it is checked by simulation on history (`dry_run=true`, `POST /v1/settings/decision-config/simulate`): budgets → thresholds, saved euros, friction.

**Holdout.** `holdout_share` sets the share of payments (chosen by a hash of `payment_id`) for which only own account and watchlist apply, while the model's decision is written to the log (`model_action`) and not executed. A stopped payment does not show whether it was fraud, so the other labels are biased. Holdout gives unbiased labels for training and evaluation.

**Accounts (model 3).** The thresholds MONITOR / HOLD\_INBOUND / RESTRICT\_OUTBOUND / FREEZE\_AND\_REPORT are set by `account_policy` in the configuration (default 0.3 / 0.5 / 0.75 / 0.9); the number of alerts per day is limited by `alerts_per_day` (default 20). MONITOR is observation without an alert; alerts start at HOLD\_INBOUND, highest score first. An account with a confirmed MULE label gets score 1.0 and no new alert. Fitting these thresholds by analyst capacity and an allowed share of false alerts is not in the current version. An account is restricted only by an analyst's decision; a dismissed alert (NOT\_MULE) suppresses repeats for 30 days (`dismissed_suppress_days`) unless a new complaint or a shared device appears.

**Explanations.** TreeSHAP on every request (for model 2, on its top class), top 3 positive contributions. Feature contributions are summed by reason code (see the feature table); the customer and the analyst see texts from the reason catalog (`src/ti/contracts/reasons.py`; the texts are currently in Russian) and the scam type from model 2. A code is shown only if the fact behind it holds on a known value (for example, CRYPTO\_OR\_EMI\_PAYEE only if `payee_institution_type` is CRYPTO\_VASP or EMI; `FACTS` in `src/ti/models/_reasons.py`); a weight that rounds to 0.00 is not shown. When the watchlist fires, PAYEE\_ON\_WATCHLIST comes first; after an alarming answer, CUSTOMER\_ANSWER comes first (both rule reasons have weight 1.0). A contribution without a reason code (channel, customer type) is not shown to the customer. The contribution of an unknown feature value does not become a reason; the exception is an empty `minutes_since_payee_added` or `days_since_first_payment_to_payee` when the payee is new (`payee_is_new` = 1): it counts towards NEW\_PAYEE; for a known payee without a record (a repeat payment to a typed IBAN) the contribution of the empty value is dropped. NEW\_DEVICE\_24H is shown only if `device_age_hours` < 24 (`NEW_DEVICE_HOURS`); `device_is_trusted` = 0 alone no longer triggers it (it did before fs-1.3). Because reasons need their fact to hold, a decision above ALLOW can still have an empty reasons list when none of the contributing features' reason conditions hold. AMOUNT\_X\_P95 is not shown if the amount is not above usual (`amount_x_p95` < 1) or the customer has fewer than 10 outgoing payments over 180 days (`n_payments_180d`): there is nothing to compare with.

## Monitoring and retraining

The retraining policy (`GET`, `PUT /v1/settings/retraining-policy`; `RetrainPolicy` in `src/ti/monitoring/_retrain.py`) starts training when any condition holds:

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | true | false — the check is computed and stored, training is not started |
| `min_new_labels` | 200 | new labels of the training contour (TRAINING versions committed after the release was trained) |
| `max_feature_psi` | 0.25 | PSI of any feature (training feature table vs. feature vectors of recent decisions) above this |
| `max_score_psi` | 0.25 | PSI of fraud model scores (recent window vs. the previous window of the same length) above this |
| `min_drift_decisions` | 50 | fewer decisions in the window — drift is not assessed |
| `check_interval_minutes` | 60 | the check runs at most this often (`GET /v1/monitoring`); `POST /v1/monitoring/check` forces it |
| `window_days` | 7 | window of recent decisions for drift |

PSI uses 10 bins (quantiles of the reference for numbers); a missing value is its own bin, so a growing share of missing values is drift too. Decisions with missing customer data (`degraded`) and decisions with another feature set version are not compared. If the log has no feature vectors, drift falls back to request fields (recent window vs. previous). Drift starts training at most once per release; after that only the new-label count can trigger.

## Labels

Labels reach the core via `POST /v1/serving/labels` or as the labels file of an upload, with the scam type and the date the outcome became known (`known_at`). The bank sends them (complaints, AML), and the reference integration (guard) sends them on an operator's decision in a case: `fraud_confirmed` → FRAUD, `honest_confirmed` → HONEST, `mule_confirmed` → MULE, `not_mule` → NOT\_MULE. HONEST after the maturation window is set by the service itself (source `MATURATION`: a payment without a label whose `event_time + maturation_days` is within the data period). There are many labels, but only some go into training: the rest are needed to filter the data.

| Label | When it is set | Model 1 | Model 2 | Model 3 |
| --- | --- | --- | --- | --- |
| FRAUD | confirmed APP fraud: the customer sent the payment themselves under a fraudster's influence; all payments of the case, including test payments and fake purchases | 1 | yes, if the type is given | the payee's account at the bank → mule |
| PROBABLE\_FRAUD | the customer cancelled the payment and confirmed pressure or answered the questions alarmingly | not used by default (training parameter `include_probable_fraud`); a comparison will decide | no | no |
| HONEST | no complaint for N days | 0 | no | no |
| UNKNOWN | the customer cancelled silently; the payment is younger than N days | no | no | no |
| FALSE\_CLAIM | the complaint turned out to be false | no | no | no |
| ATO | a payment from a taken-over account; the customer did not make it | no | no | no |
| DISPUTE | a commercial dispute: the goods existed but had problems | no | no | no |
| FRAUD\_OTHER | a mule moving money out of its account | no | no | sender → mule |
| MULE | an analyst confirmed an alert on the account | — | — | 1 |
| NOT\_MULE | an analyst dismissed an alert, or the account is clean in a random check | — | — | 0 |

Scam types for model 2 (`ScamType`): SAFE\_ACCOUNT, INVESTMENT, ROMANCE, INVOICE, PURCHASE (a fake shop or service), OTHER. Unwitting mules (hired through a fake job offer) are also MULE for model 3.

**Label bias.** We see the outcome only of payments we let through, and we check only accounts that had an alert. Unbiased labels come from SHADOW mode (all payments pass), holdout and a random sample of accounts for manual checks.

**Feedback from serving.** Operator verdicts, complaints and outcomes from live work become training data only through the harvest step (`ti datasets export-serving` / `POST /v1/training/harvests` → review → commit as TRAINING). Its rules (data-spec.md, "Feedback from serving") keep the model from learning its own decisions: a stopped payment counts only with a verdict (FRAUD on rejection; HONEST only if the released payment executed and matured), a passed payment is HONEST only after the maturity period without a complaint, and immature, pending, unconfirmed rejections and cancellations are excluded rather than labelled honest. A customer's cancellation after a warning is evidence, not ground truth: excluded by default, PROBABLE\_FRAUD if the retraining policy says so (model 1 uses it only with `include_probable_fraud`). Holdout payments are marked and weighted in training, since the service's own decisions did not shape their outcome.

| Payment after serving | Label in the harvest |
| --- | --- |
| stopped, operator rejected as fraud | FRAUD |
| stopped, operator released as genuine, executed, matured | HONEST |
| stopped, no outcome yet / released but not executed / rejected without a fraud label | excluded |
| passed, customer complaint | FRAUD |
| passed (or holdout), executed, matured with no complaint | HONEST |
| passed, maturity period not over | excluded |
| cancelled by the customer after a warning or pause | excluded (or PROBABLE\_FRAUD by policy) |
| cancelled without a warning | excluded |

## Data access

Transaction history, balances and payment order fields exist everywhere; the main gaps are SDK signals, KYC, the bank's fraud score and labels. Unavailable values reach the model as NaN, so no gap blocks the launch. "Production" means the service running inside the bank.

The bank sends data in the upload format. Every row has two mandatory times: when the event happened and when the bank learned about it (`known_at`). By the second one the feature builder cuts off everything that was unknown at decision time. The format, the checks and the label format are described in [data-spec.md](data-spec.md) and the [reference](../REFERENCE.md).

**Models 1 and 2 (payment and scam type).** They share one feature set; model 2 depends more on the remittance text, the payee type and session signals.

| Group | Production | What is missing or open |
| --- | --- | --- |
| Payment (amount, type, currency, remittance text) | yes | channel and login time — the digital banking backend; income — KYC; remittance parsing we write ourselves |
| Payee and supplier | yes, except VoP and the date added | VoP must come in the request; the "bank code → crypto / EMI" directory is built from the EBA and ESMA registers; supplier identifiers (TIN, VAT, registration number) are optional fields of the upload and the request, without them the supplier key is the payee name |
| Customer | KYC and CRM — access needed | protection\_mode, trusted contact, self-declaration are features of our product, nobody has them before launch; previous\_fraud\_victim — the bank's history of fraud cases |
| Customer history | yes, 180 days from core banking | transaction categorisation (supplier\_share) we write ourselves |
| Money movement | yes | loans — the bank's credit system |
| Session and device | partly from the backend; phone signals only through our SDK | call, remote access, screen sharing, IBAN paste — SDK; remote access is not visible on iOS at all; VPN — a paid external service, postponed |
| External scores | mule\_score is ours; bank\_fraud\_score — unknown | does the bank have a fraud system that scores a payment before it is sent |
| Model 2 labels | scam type from our cases | are the bank's past complaints labelled by scam type; PURCHASE needs information about the seller |

**Model 3 (mule).**

| Group | Production | What is missing or open |
| --- | --- | --- |
| Inflows to an account at the bank (senders from any bank, amounts, remittance texts) | yes: the sender's name and IBAN come in the SEPA message | — |
| Outflows (transit, dwell\_minutes, crypto) | yes | — |
| Cash | yes: ATM transactions in core banking | — |
| Account and customer (account age, KYC income, contact changes) | account yes; KYC and CRM — access needed | phone and e-mail changes — the CRM log |
| Shared devices and IPs | digital banking backend — access needed | a device fingerprint is more reliable with our SDK |
| Graph (hops\_to\_known\_mule) | we build it ourselves from transactions and devices | mule networks often run through other banks; our graph sees only the bank's own accounts |
| reported\_fraud\_count, watchlist | our cases + complaints in the bank's system | is there an exchange of mule data with other banks in Cyprus |
| Model 3 labels | confirmed mules and decisions of the AML team | AML data is sensitive: suspicious transaction reports to MOKAS are covered by the tipping-off ban |

## Questions for the bank

The most important questions are whether there is an internal fraud and AML dataset and whether the bank will embed our SDK: they decide what we train on and whether the strongest session signals will exist.

**Internal fraud and AML dataset**

- [ ] Is there a dataset of APP fraud (customer complaints, confirmed cases) and of AML (alerts, mules, closed accounts)? For what period and how many cases?
- [ ] Are the cases labelled by scam type (safe account, investment, romance, invoice change, purchase)? Are APP fraud, account takeover, card fraud and false claims separated?
- [ ] Who sets the label and how: an analyst, a complaint, a refund decision? Is there the payment date and the date the outcome became known (needed for the period N)?
- [ ] Are cases linked to specific payments and payee accounts (otherwise features at payment time cannot be built)?
- [ ] Are there honest payments of the same customers for the same period, or only fraudulent ones?
- [ ] For AML: are there alert outcomes, including dismissed ones (false positives are needed as class 0)? Were accounts without an alert checked?
- [ ] In what form is the data available to us: anonymised, aggregates, only inside the bank's perimeter? Can we at least get statistics to tune the generator (scheme shares, average amounts, victim age, fraud share among payments)?
- [ ] Can AML data be used for the fraud model given the ban on disclosing reports to MOKAS?

**Integration and access to systems**

- [ ] Is the bank ready to embed our SDK in the mobile app: call, remote access, screen sharing, IBAN paste, session behaviour? Is something similar already there?
- [ ] Does the bank have a fraud system that scores a payment before it is sent, and can it pass the score to us in the request? What is it trained on (risk of label leakage)?
- [ ] Access to KYC and CRM (age, income, employment, risk rating, contact changes), to the digital banking backend (logins, devices, limits, payee list, IPs), to the credit system and to 180 days of history from core banking: is it possible and how is it agreed?
- [ ] Can the bank pass the VoP result and the fact that the customer overrode it into our request before the payment is sent?
- [ ] Does the bank take part in an exchange of mule and fraudulent IBAN data with other banks in Cyprus or the EU?
- [ ] What is the capacity of the fraud and AML analysts (cases per day), and what share of interventions on honest customers is acceptable (budgets X and Y)?

**Legal questions (DPO and compliance)**

- [ ] The GDPR basis for age, KYC, fraud case history and phone signals in the model; is a DPIA required.
- [ ] Can age be stored in years or only as a band.
- [ ] How to handle the automated decision to hold a payment (GDPR Article 22: the right to human review).

**Check ourselves**

- [ ] Does iOS see an active call through CallKit (CXCallObserver)? The [system design](system-design.md) says it does not; if it does, ON\_ACTIVE\_CALL is available on both platforms and the scenario of the safe-account control case (Despina) changes.
- [ ] Screen sharing on iOS through UIScreen.isCaptured, and what is available on Android for remote access given the Google Play rules.
- [ ] Build the "bank code → CRYPTO\_VASP / EMI / NEOBANK" directory from the EBA and ESMA (MiCA) registers.

## Open questions

- [ ] N — how many days without a complaint for the HONEST label: take it from the bank's data, the number of days within which 95% of complaints arrive (current default `maturation_days` = 30).
- [ ] PROBABLE\_FRAUD in model 1 training: as class 1 or not used — a comparison on clean FRAUD and HONEST will decide.
- [ ] Monotone constraints: with or without — a comparison.
- [ ] Signals without labels at the start (VoP for retail customers, remote access): a new rule on facts in the decision layer or a requirement for the data generator.
- [ ] Friction budgets X, Y and analyst capacity — agree with the bank.
- [ ] The data generator for training (`datalab`): parameter sources, noise, BANK\_FRAUD\_SCORE leakage, a check on a shifted generator — a separate discussion.

* [ ] Size of `holdout_share` (starting value 0.01).
* [ ] How many new labels start automatic training (starting value 200) and the drift tolerances (starting values 0.25 / 0.25).
* [ ] Threshold of a feature's importance share in the automatic checks (starting value 0.5).
