# Trust Issues — data specification

Nov 27, 2026 · @Max

## Idea

**Trust Issues is a service that, a fraction of a second before a transfer is sent, detects that the customer is being deceived and gives the bank a signal with reasons and a recommended action.** It covers transfers the customer makes personally, from their own device and with a valid authentication, because a fraudster has persuaded them: a "call from the bank", a "safe account", an "AI investment", a romance scam, a changed IBAN on a supplier invoice.

Example: a 78-year-old customer who normally pays only utility bills suddenly sends €48,000 to a new account. Authentication passed, the password is correct, technically everything is clean. In substance it is almost certainly fraud.

How it works:

1. **It knows the customer.** From KYC and history it builds a personal baseline (usual amounts, payees, devices, times) and a vulnerability assessment.
2. **It scores the transfer.** The bank calls `POST /v1/serving/decisions` before sending. The fraud model estimates the probability that the payment is made under a fraudster's influence, and the decision layer turns it into an action.
3. **It answers within tens of milliseconds:** the decision (`ALLOW` → `WARN` → `CHALLENGE` → `COOLING_OFF` → `HOLD`), what to apply (`applied_action`), the risk score, reasons with weights and the question flow.
4. **The decision is applied.** The reference integration (guard) shows the customer the questions ("Did someone call you and ask you to transfer money?"), applies the cooling-off pause or passes the case to an operator; notifying a trusted contact is not in the current version. Every decision is written to the decision log, every state-changing action to the hash-chained audit log.

The choice of the measure stays with the bank: the core gives the decision and the reasons, guard handles the stopped payment, and the bank's own system moves the money. In SHADOW mode the decision is only logged and the payment goes through.

## Mule detection: finding and blocking mule accounts

**The payment check protects the sender; mule detection catches the receiver: accounts at the bank through which fraudsters move victims' money.** One mule account receives money from dozens of victims, so freezing it stops many fraud cases at once. Under the PSR the receiving bank must freeze suspicious incoming payments, so this is also an upcoming requirement.

Where the limits are:

- **The bank's own accounts** are fully visible to the bank (incoming, outgoing, KYC, devices) and the bank can restrict them. For them: the full detector and a freeze recommendation.
- **External IBANs** cannot be blocked. The bank can warn its own senders (the payment check) and pass the signal to other banks through the fraud data sharing that the PSR provides for.
- **The service does not block anything itself.** It produces a case with evidence; an AML or fraud analyst decides. A mule is often a victim too (a student offered a "side job"), and wrongly blocking an honest customer is a legal risk for the bank.

Mule indicators:

| Group | Indicator | Example |
| --- | --- | --- |
| Money flow | Many different senders in a short time | 14 senders in 48 h |
| Money flow | Fast pass-through | 85% of incoming money moved on within 24 h |
| Money flow | Outflow to a crypto exchange, a foreign EMI or cash | A burst of ATM withdrawals |
| Profile | Turnover does not match KYC | A student with income < €1,000 received €60,000 in a week |
| Profile | New account, or a long-dormant account suddenly active | Opened 9 days ago |
| Account | Phone, e-mail or device recently changed | The account is no longer controlled by its owner |
| Links | One device or IP shared by several unrelated customers | One phone controls 5 accounts |
| Links | Incoming payments from confirmed victims | Receiver of money from a case with `final_label` = fraud |
| Links | Chains of accounts in the transfer graph | Victim → mule 1 → mule 2 → crypto exchange |

Recommendation ladder for a mule account:

1. `MONITOR` — put under observation, with no alert and no effect on transfers to it: the mule signal takes effect from HOLD\_INBOUND.
2. `HOLD_INBOUND` — hold incoming payments until reviewed.
3. `RESTRICT_OUTBOUND` — restrict outflows so that victims' money stays on the account and can be returned.
4. `FREEZE_AND_REPORT` — freeze the account, request a KYC update, prepare a suspicious transaction report to the financial intelligence unit (FIU).

The default account policy maps `mule_score` to these steps with thresholds 0.3 (`MONITOR`), 0.5 (`HOLD_INBOUND`), 0.75 (`RESTRICT_OUTBOUND`) and 0.9 (`FREEZE_AND_REPORT`); they are part of the decision config. A transfer analytics graph in an analyst console is not in the current version; the neighbourhood of one account is available through `GET /v1/serving/accounts/{account_id}/graph`.

Data that mule detection adds (to the tables below):

| Entity / field | Type | Source | Why |
| --- | --- | --- | --- |
| Transaction with `direction` = `CREDIT` for the bank's own accounts | — | BANK / SYN | Inflow to potential mules |
| `DeviceLink`: `device_id`, `customer_id`, `ip_hash`, `first_seen_at` | table | SYN | Devices shared by different customers |
| `AccountEvent`: `account_id`, `type` (`PHONE_CHANGED`, `EMAIL_CHANGED`, `DEVICE_ADDED`, `REACTIVATED`), `at` | table | SYN | Account takeover or handover. Not part of the upload format; the feature `contact_change_days` is therefore always NaN |
| `MuleAlert`: `alert_id`, `account_id`, `created_at`, `mule_score`, `reasons[]`, `linked_victims[]`, `recommended_action`, `status` (`OPEN`, `CONFIRMED`, `DISMISSED`), `analyst_decision`, `model_version` | output | CALC | Alert for the analyst (`GET /v1/serving/mule-alerts`); the case is handled by guard, and the operator's verdict comes back to the core as a MULE / NOT\_MULE label |
| `TransferGraph`: edges `from_account` → `to_iban_hash`, amount, time | derived | CALC | Chains and clusters for a dashboard (not in the current version; one account's neighbourhood: `GET /v1/serving/accounts/{account_id}/graph`) |

## Why now

**Transfer fraud is growing; losses are still borne mostly by customers, but new EU regulation shifts part of them to banks.** Protection against such transfers turns from "customer care" into a direct financial and regulatory risk for the bank.

| Fact | Figure / status | What it means for Trust Issues |
| --- | --- | --- |
| Payment fraud in the EEA, 2024 ([EBA/ECB](https://www.eba.europa.eu/publications-and-media/press-releases/joint-eba-ecb-report-payment-fraud-strong-authentication-remains-effective-fraudsters-are-adapting)) | €4.2 bn (€3.5 bn in 2023) | The problem is growing |
| Of which credit transfers | €2.2 bn, +16% year on year | Exactly this segment |
| Share of credit transfer losses borne by customers themselves | ≈ 85% | Mostly deception where the customer initiates the transfer; SCA does not help here |
| Payment Services Regulation (PSR) ([European Parliament](https://www.europarl.europa.eu/news/en/press-room/20251121IPR31540/payment-services-deal-more-protection-from-online-fraud-and-hidden-fees)) | Political agreement in November 2025; formal adoption in progress in 2026 | The bank refunds the full amount for bank-employee impersonation fraud and bears losses if it has not implemented adequate fraud-prevention measures |
| PSR: monitoring and freezing | Risk assessment, limits, freezing of suspicious payments by the receiving bank | Trust Issues is a ready tool for these requirements, and the decision log is evidence for the regulator |
| Instant Payments Regulation, Verification of Payee | Payee name check mandatory in the euro area since October 2025; an instant transfer arrives within 10 seconds | The VoP result is an input signal; money leaves instantly, so detection must happen before sending |
| EU AI Act | Creditworthiness assessment is high-risk, but systems for detecting financial fraud are explicitly excluded from that category (Annex III) | Less regulatory load, but explainability is still needed |
| DORA | Applies since January 2025 | On-prem delivery in Docker, fail-open, shadow mode |

The exact status and application date of the PSR should be checked: sources mention 2028, but final publication in the Official Journal is not confirmed. The VoP, AI Act and DORA rows were written from memory and also need checking against primary sources.

## How it differs from typical fraud monitoring

**Typical systems look for a stranger in the account or for money laundering. Trust Issues looks for the real customer behaving unlike themselves,** and weighs this by how vulnerable the customer is.

|  | Typical fraud monitoring / AML | Trust Issues |
| --- | --- | --- |
| What it looks for | Account takeover, laundering | A customer being manipulated |
| Customer context | The same thresholds for everyone | Personal baseline + vulnerability assessment |
| Response | Block / pass | A ladder: warning, questions, pause, trusted contact, hold |
| Explainability | Rule code | Reasons with weights + text for the analyst |
| When | Often after sending | Before sending, within the 10 seconds of SEPA Instant |

Common questions and answers:

| Question | Answer |
| --- | --- |
| "Is this age discrimination?" | Age is one factor among many and only amplifies a deviation from usual behaviour; `ENHANCED` mode is opt-in. Below the segment's materiality threshold vulnerability is not taken into account, so small and habitual payments of older customers pass without questions |
| "There will be many false alarms" | A ladder of responses instead of blocking, shadow mode for tuning, FPR metrics |
| "The fraudster will tell the victim what to answer" | Answers can only raise the decision, so a pause or hold cannot be lifted by answering; questions are cross-checked against signals (transfer purpose from a list, active call), and the trusted contact learns about the transfer regardless of the answers (notification is not in the current version) |
| "The bank already has a fraud system" | It looks for a stranger in the account; Trust Issues looks for a deceived owner and drives the intervention. Its score is taken as the BANK\_FRAUD\_SCORE signal, not duplicated |
| "How do you know about someone else's account?" | Incoming payments to the bank's own accounts and clusters of outgoing payments to external IBANs; beyond that, data sharing under the PSR |
| "Will customer data leave the bank?" | On-prem, minimal personal data, hashed IBANs |

## Overview

This document lists all the data the Trust Issues service needs to score an outgoing transfer within tens of milliseconds and return a decision to the bank. The data has three layers:

1. **Input**: customer KYC, accounts, devices, payees, transaction history. In production they come from the bank's systems in the upload format; for testing, `datalab/` generates them synthetically.
2. **Derived**: the customer's behavioural profile and payee statistics. In the current version these are point-in-time features that the core computes from the raw history (DuckDB) and keeps in an in-process online store.
3. **Output**: the decision, the question flow, the record in the decision log and in the audit log for the PSR; notifying a trusted contact is not in the current version.

Principles:

- **Minimal personal data.** Where a hash is enough, store the IBAN hash instead of the IBAN. Store age, not date of birth.
- **Vulnerability is a set of factors, not age.** No single indicator gives high risk on its own, and vulnerability amplifies risk only for material amounts.
- **Every decision field is explainable.** Each reason carries its code and weight.
- **Fields follow ISO 20022** (pain.001 / pacs.008) where possible, so that integration needs no mapping.

In the tables below, **Req.** means the column is required in the upload file (or the field is required in the request). **Source**: `BANK` — the bank's core systems (accounts, transactions, payments); `SYN` — comes from other bank systems (CRM/KYC, app logs, SDK) in production and is generated synthetically in test data; `CALC` — computed by the service; `REQ` — arrives in the request.

## Data flow

The core turns input data into point-in-time features: the online store is built from the current dataset at startup and is updated by decisions and payment outcomes. At payment time, `/v1/serving/decisions` reads it together with the short request, and every decision goes to the decision log.

## Customer — customer and KYC

One record per bank customer. `vulnerability_score` is computed from these fields (see CustomerProfile; not in the current version). The models read the fields themselves, not that score.

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `customer_id` | string | yes | BANK / SYN | Key for all links |
| `customer_type` | enum: `RETAIL`, `SME`, `CORPORATE` | yes | BANK / SYN | Different baselines and fraud scenarios |
| `age` | int, full years; if the bank has only an age group, the midpoint of a 5-year group, not buckets like `18-24`, `25-39`, `40-59`, `60-69`, `70-79`, `80+` | yes | SYN | ML feature: age as a number, the trees find the thresholds; date of birth is not stored |
| `customer_since` | date | yes | BANK / SYN | A new customer has little history, so the baseline is less reliable |
| `residency_country` | ISO 3166 alpha-2 | yes | BANK / SYN | Compared with the payee's country |
| `kyc_risk_rating` | enum: `LOW`, `MEDIUM`, `HIGH` | yes | BANK / SYN | The bank's AML compliance rating, taken as is |
| `employment_status` | enum: `EMPLOYED`, `SELF_EMPLOYED`, `RETIRED`, `STUDENT`, `UNEMPLOYED` | yes | SYN | Pensioners and students are frequent targets of fraudsters and mule recruiters |
| `income_band_monthly_eur` | enum: `<1000`, `1000-2500`, `2500-5000`, `5000+` | yes | SYN | Relates the transfer amount to income |
| `primary_channel` | enum: `BRANCH`, `MOBILE`, `WEB` | yes | SYN | A branch customer suddenly paying in the app; used by the feature `channel_unusual` (channel of the payment differs from `primary_channel`) |
| `digital_since` | date \| null | no | SYN | Date of first app login; digital inexperience |
| `self_declared_vulnerability` | bool | no | SYN | The customer asked for extra protection (opt-in, GDPR consent) |
| `protection_mode` | enum: `STANDARD`, `ENHANCED` | yes | SYN | In `ENHANCED` mode thresholds are lower and cooling-off is longer |
| `trusted_contact_id` | string \| null | no | SYN | Trusted contact (see TrustedContact) |
| `previous_fraud_victim` | bool | no | SYN | Victims are often targeted again ("we'll get your money back") |
| `display_name` | string | yes | SYN | For display only (operator screens), for example "Деспина, 78"; not a model input |

Age alone blocks nothing: it only amplifies signals of deviation from usual behaviour.

## Account and Device / Session

**Account** — the customer's account at the bank.

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `account_id` | string | yes | BANK | Key |
| `customer_id` | string | yes | BANK / SYN | Link to Customer |
| `iban` | string \| null | yes (column; the value may be empty) | BANK | Matching with transfers. Empty means the account has no IBAN (for example a `CARD` account): the account is not matched with any counterparty |
| `account_type` | enum: `CURRENT`, `SAVINGS`, `DEPOSIT`, `BUSINESS`, `LOAN`, `CARD` | yes | BANK | A withdrawal from savings or early closing of a deposit is a signal; `LOAN` — a fresh loan; `CARD` is treated as a current account by the features |
| `currency` | ISO 4217 | yes | BANK |  |
| `balance` | decimal | yes | BANK | Balance at `known_at`; share of the balance in the transfer ("moves out 90% of savings") |
| `opened_at` | date | yes | BANK | A fresh account without history |
| `daily_limit` | decimal | no | SYN | Used together with `limit_changed_at` |
| `limit_changed_at` | datetime \| null | no | SYN | Limit raised just before a transfer is a classic fraud indicator |

**Device** — devices the customer logs in from. In production these come from the bank's mobile app; in test data they are synthetic. The key is the pair `device_id` + `customer_id` (DeviceLink): one device can belong to several customers; the same file has an optional `ip_hash`.

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `device_id` | string (fingerprint hash) | yes | SYN | Key |
| `customer_id` | string | yes | SYN |  |
| `first_seen_at` | datetime | yes | SYN | A device newer than 24 h is a signal |
| `platform` | enum: `IOS`, `ANDROID`, `WEB` | yes | SYN |  |
| `is_trusted` | bool | yes | SYN | The device is bound and confirmed |
| `remote_access_detected` | bool | no | SYN | A remote access app is active (AnyDesk and similar) |
| `ip_hash` | string | no | SYN | DeviceLink: shared IPs |

**Session** — behaviour in the current session; arrives inside `PaymentRequest.session`. In the `sessions` upload file the fields are extended with `customer_id` (required) and `device_id`, plus optional ML fields (see "Fields for ML models").

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `session_id` | string | yes | REQ |  |
| `login_at` | datetime | yes | REQ | Transfer 1–2 minutes after login, or an unusually long session |
| `payee_added_in_session` | bool | yes | REQ | The payee was added just now |
| `iban_pasted` | bool | no | REQ | The IBAN was pasted, not typed (dictated or sent to the customer) |
| `limit_changed_in_session` | bool | no | REQ |  |
| `password_reset_last_7d` | bool | no | REQ |  |
| `on_active_call` | bool \| null | no | REQ | An active call during the transfer is the strongest deception signal; available only through the bank's app and not on every OS |
| `remote_access_active` | bool \| null | no | REQ | A remote access app is running now; source of the REMOTE\_ACCESS signal. `Device.remote_access_detected` keeps history; the decision reads this field |

## Payee and Transaction

**Payee** — a payee from the point of view of one customer (a customer–IBAN pair).

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `payee_id` | string | yes | CALC | Key |
| `customer_id` | string | yes | CALC |  |
| `iban_hash` | string | yes | CALC | Link to payee statistics without storing the IBAN. The upload file carries the plain `iban`; at commit it is replaced with `iban_hash` and `bank_code` |
| `name` | string | yes | BANK / SYN | For VoP and display |
| `bank_bic` | string | no | BANK / SYN | Payee bank (B2B exports often have no BIC). Not used by the features: the institution type comes from the bank code in the IBAN |
| `bank_country` | ISO 3166 | yes | CALC (from IBAN) | First transfer abroad |
| `institution_type` | enum: `BANK`, `NEOBANK`, `EMI`, `CRYPTO_VASP`, `UNKNOWN` | yes | SYN (reference table by the bank code in the IBAN; `creditor_bic` is optional and used only for cross-checking) | Crypto exchanges and EMIs are a frequent destination in investment fraud |
| `first_paid_at` | datetime \| null | yes | CALC | `null` = new payee |
| `payments_count` | int | yes | CALC |  |
| `total_paid_eur` | decimal | yes | CALC |  |
| `is_own_account` | bool | yes | CALC | A transfer to oneself is not risky |
| `supplier_tin`, `supplier_vat`, `supplier_reg_no` | string | no | BANK / SYN | Supplier identifiers (B2B): the supplier key for the `supplier_*` features; at commit → `supplier_id_hash` |

In the file, `first_paid_at`, `payments_count` and `total_paid_eur` are a snapshot at `known_at`; point-in-time features are computed from transactions and payments, not from these fields.

**Transaction** — account history; the baseline is computed from it. Field names are close to an AIS response (Berlin Group / ISO 20022).

| Field | Type | Req. | Source | Why |
| --- | --- | --- | --- | --- |
| `transaction_id` | string | yes | BANK / SYN |  |
| `account_id` | string | yes | BANK / SYN |  |
| `booking_datetime` | datetime | yes | BANK / SYN | Usual hours and days |
| `direction` | enum: `DEBIT`, `CREDIT` | yes | BANK / SYN | Outgoing — for the profile, incoming — for mule detection |
| `amount` | decimal | yes | BANK / SYN | In the booking currency |
| `currency` | ISO 4217 | yes | BANK / SYN |  |
| `amount_eur` | decimal | yes | BANK / SYN | Amount in EUR |
| `counterparty_iban` | string \| null | yes (column; the value may be empty) | BANK / SYN | At commit → `counterparty_iban_hash`, `counterparty_country`, `counterparty_bank_code`. Empty means the counterparty is unknown (statements without counterparty details): the booking is not linked to any payee or sender, and empty values are not joined with each other |
| `counterparty_name` | string \| null | yes (column; the value may be empty) | BANK / SYN | Empty means the name is unknown (the supplier name hash is empty too) |
| `payment_type` | enum: `SEPA_CT`, `SEPA_INSTANT`, `INTERNAL`, `SWIFT`, `CARD` \| null | yes (column; the value may be empty) | BANK / SYN | Empty means the type is unknown: neither a card payment nor "foreign"; such a booking is not part of the customer's transfer history (amount profile, payees) |
| `category` | enum: `UTILITIES`, `GROCERIES`, `SALARY`, `PENSION`, `RENT`, `TRANSFER`, `SUPPLIER`, `OTHER`, and for the ML features `OWN_TRANSFER`, `LOAN_DISBURSEMENT`, `CASH_WITHDRAWAL` | no | CALC | Usual spending structure |
| `channel` | enum: `MOBILE`, `WEB`, `BRANCH` | no | SYN |  |
| `remittance_info` | string | no | BANK / SYN | Payment reference ("investment", "safe account") |
| `fraud_label` | enum: `LEGIT`, `FRAUD_SAFE_ACCOUNT`, `FRAUD_INVESTMENT`, `FRAUD_ROMANCE`, `FRAUD_INVOICE`, `FRAUD_OTHER` | no (synthetic data only) | SYN | Ground truth for metrics; the service does not read it |
| `device_id` | string \| null | no | SYN | Device of the operation; `known_device_ids`, shared devices and `device_age_hours` (a device the customer already paid from is not new, even without a `devices` record) are computed from it |
| `balance_after` | decimal \| null | yes (column; the value may be empty since dataset schema 1.4) | SYN | Account balance after the booking. Needed for the point-in-time balance share, pass-through and the "more than 50% of balance" rule; empty means the balance features of this booking are NaN |

## PaymentRequest — Decision API input

The body of `POST /v1/serving/decisions`, which the bank sends before executing the payment. Everything else comes from precomputed history, so the request is short.

| Field | Type | Req. | ISO 20022 (pain.001) | Why |
| --- | --- | --- | --- | --- |
| `payment_id` | string | yes | `EndToEndId` | Idempotency, link to the log |
| `customer_id` | string | yes | — | Load the customer's history |
| `debtor_account_id` | string | yes | `DbtrAcct` |  |
| `amount` | decimal, > 0 | yes | `InstdAmt` |  |
| `currency` | ISO 4217 (3 characters) | yes | `InstdAmt@Ccy` |  |
| `creditor_iban` | string | yes | `CdtrAcct/IBAN` |  |
| `creditor_name` | string | yes | `Cdtr/Nm` |  |
| `creditor_bic` | string | no | `CdtrAgt/BIC` |  |
| `remittance_info` | string | no | `RmtInf/Ustrd` |  |
| `payment_type` | enum: `SEPA_CT`, `SEPA_INSTANT`, `INTERNAL`, `SWIFT` (`CARD` is used only in transactions) | yes | `PmtTpInf` | Instant payments have a tighter response budget |
| `vop_result` | enum: `MATCH`, `CLOSE_MATCH`, `NO_MATCH`, `NOT_AVAILABLE` | yes | — (VoP result) | `NO_MATCH`, or a `CLOSE_MATCH` the customer ignored, is a strong signal |
| `vop_overridden` | bool | yes | — | The customer confirmed the transfer despite the mismatch |
| `channel` | enum: `BRANCH`, `MOBILE`, `WEB` | yes | — |  |
| `device_id` | string | yes | — |  |
| `session` | object (see Session) | yes | — |  |
| `requested_at` | datetime with time zone | yes | `CreDtTm` |  |
| `mode` | enum: `LIVE`, `SHADOW` | no | — | `SHADOW` — the decision is only logged (`applied_action = ALLOW`); `LIVE` does not override SHADOW set in the service mode or the decision config |
| `bank_fraud_score` | float 0–1 \| null | no | — | Score from the bank's existing fraud system; enters as the feature `bank_fraud_score` (reason code BANK\_FRAUD\_SCORE) |
| `supplier_tin`, `supplier_vat`, `supplier_reg_no` | string \| null | no | — | Supplier identifiers (B2B) for the `supplier_*` features; the supplier key is the first non-empty of TIN, VAT, registration number, and without them the normalised `creditor_name`. They are not written to the decision log in plain form (hashes only) |

Extra request fields are ignored. Response budget: p99 ≤ 100 ms (a target, not a measurement). If there is no response within the timeout, the bank executes the payment itself (fail-open). Without released models (no CHAMPION) or on a model error the response is 503 `{"error": "not_ready", "message": …, "reason": …}`, and nothing is written to the log. A repeat with the same `payment_id` returns the earlier decision. In the reference integration the bank sends this request to guard (`POST /v1/payments`, same body), and guard sends it to the core.

## Derived data

A logical description of the customer profile and payee statistics. In the current version CustomerProfile and PayeeStats are not stored as separate entities: their fields are computed directly as point-in-time features (the same SQL for the training table and for the online snapshot, using only rows with `known_at` not later than the payment time), and the core's in-memory online store selects the customer's and payee's slice of data by index for the snapshot. The field names below are logical; the registry names of the features are in [models-and-features.md](models-and-features.md) and in the feature registry `ti.contracts.features` (its `FEATURE_SET_VERSION` names the current feature set).

**CustomerProfile** — personal baseline, 180-day window.

| Field | Type | How it is computed | Signal |
| --- | --- | --- | --- |
| `customer_id` | string | — | — |
| `out_amount_median_eur` | decimal | Median of outgoing transfers over 180 days | — |
| `out_amount_p95_eur` | decimal | 95th percentile | `amount_x_p95` = amount / p95 |
| `out_amount_max_eur` | decimal | Maximum | Amount above the historical maximum |
| `out_count_30d` | int | Outgoing transfers over 30 days | Frequency burst |
| `distinct_payees_180d` | int | Distinct payees | A new payee weighs more for a customer with 2–3 payees |
| `new_payees_30d` | int | New payees over 30 days |  |
| `active_hours` | int\[24\] | Histogram by hour | Unusual time |
| `foreign_out_share` | float 0–1 | Share of transfers abroad | First foreign transfer |
| `max_balance_share_out` | float 0–1 | Max share of the balance in one transfer | "Moves out almost everything" |
| `known_device_ids` | string\[\] | Devices over 180 days | New device |
| `history_days` | int | Days of history | Model feature: through it the model accounts for a short history itself, without blending p95 with the segment |
| `vulnerability_score` | float 0–1 | Weighted sum of Customer factors (age, digital inexperience, self-declaration, previous fraud case) | Summary for the console and monitoring; the models do not read it (not in the current version) |
| `vulnerability_factors` | string\[\] | Factor codes | Explainability (not in the current version) |
| `updated_at` | datetime | — | Profile freshness |

vulnerability\_score factors (sum, capped at 1.0; not in the current version). The values are starting points; in shadow mode the check is that vulnerable customers get no more than twice the average rate of interventions.

| Factor | Condition | Contribution |
| --- | --- | --- |
| Age | age 60–69 / 70–79 / 80+ | 0.25 / 0.45 / 0.55 |
| Digital inexperience | digital\_since = null or less than 365 days ago | 0.25 |
| Self-declaration | self\_declared\_vulnerability | 0.30 |
| Previous case | previous\_fraud\_victim | 0.20 |

Example: a 78-year-old customer with less than a year of app use gets 0.45 + 0.25 = 0.70. There is no blending of p95 with the segment for a short history: `amount_x_p95` is computed from the customer's own history, and the model sees the history length through the feature `history_days`. Profile amounts are computed from transfers only, without card payments.

**PayeeStats** — statistics per payee IBAN across all the bank's customers (mule detection). The 24 h, 48 h and 30-day windows are computed over events that became known within the window (`known_at`). In the target design they are stored as incremental counters in hourly buckets and are not recomputed from raw bookings on read: in an early trial run a naive recomputation already gave p99 9 ms with 300 customers. In the current version the online snapshot recomputes them from the payee's slice of data selected by index.

| Field | Type | How it is computed | Signal |
| --- | --- | --- | --- |
| `iban_hash` | string | — | — |
| `is_internal` | bool | The account is held at the bank | For the bank's own accounts outgoing payments are visible too |
| `distinct_senders_48h` | int | Distinct senders over 48 h: for an account at the bank, from any bank; for an external IBAN, only the bank's customers | "14 senders in 2 days" |
| `new_senders_48h` | int | Senders over 48 h who paid this IBAN for the first time in the last 30 days | Distinguishes a mule from a shop or a utility with regular customers |
| `distinct_senders_30d` | int | Over 30 days |  |
| `inflow_eur_48h` | decimal | Inflow over 48 h |  |
| `passthrough_ratio_24h` | float \| null | Moved out (outgoing payment orders to new payees with any decision except cancellation by the customer) / received over 24 h, capped at 1; computed only if at least max(€1,000, 50% of balance) was received | Money moves on immediately: a mule indicator |
| `account_age_days` | int \| null | Only for the bank's own accounts | Fresh account |
| `reported_fraud_count` | int | Complaints / confirmed cases | Service column of the account table: lifts the suppression of a mule alert after an analyst dismissed it; not a model input (since fs-1.2 — it leaked the MULE label) |
| `on_watchlist` | bool | An account at the bank with an active MULE label, or an entry in the core's watchlist (`POST /v1/serving/watchlist`: written by guard when a case closes — a confirmed mule or the receiver of confirmed fraud — or by an administrator); import of PSR data sharing is not in the current version | Fact for the watchlist rule; not a model input |
| `mule_score` | float 0–1 \| null | Mule model output for an account at the bank, maximum of the scores over 24 h; null for external IBANs | Features `payee_mule_score` and `sender_mule_score` of the fraud model; exception from the materiality cap |

## Fields for ML models

The fraud, scam type and mule models need fields that are not listed above; the full feature list is in [models-and-features.md](models-and-features.md). The other features are computed from fields already described. The last column gives the feature name in the registry `ti.contracts.features`.

| Entity | Field | Type | Source | Why | Feature |
| --- | --- | --- | --- | --- | --- |
| Payee | `created_at` | datetime | CALC | The payee was added a few minutes ago; a record older than 7 days makes the payee familiar even without payments (fs-1.3) | `minutes_since_payee_added`, `payee_is_new` |
| Payee | `name_type` | enum: `PERSON`, `COMPANY`, `UNKNOWN` | CALC (name parsing, VoP) | An "investment company" on a private person's account | `payee_name_type` |
| Account | `account_type` + `LOAN` | enum | BANK | A fresh loan before a transfer | — |
| Transaction | `category` + `OWN_TRANSFER`, `LOAN_DISBURSEMENT`, `CASH_WITHDRAWAL` | enum | CALC | Savings moved to the current account, loan disbursement, cash withdrawal | `savings_moved_7d`, `loan_or_overdraft_7d`, `cash_withdrawal_share` |
| Session | `screen_sharing_active` | bool \| null | REQ (SDK, Android) | Screen sharing in a messenger, separate from remote access | `screen_sharing_active` |
| Session | `ip_country`, `vpn_or_proxy` | ISO 3166, bool \| null | REQ | Session from another country or through a VPN | `ip_country_differs`, `vpn_or_proxy` |
| Session | `session_duration_s`, `amount_pasted` | int, bool | REQ (SDK), after MVP | "Dictated" behaviour | `session_duration_s`, `amount_pasted` |
| CustomerProfile | `savings_moved_7d_eur` | decimal | CALC | Savings or a deposit moved to the current account within 7 days: classic SAFE\_ACCOUNT | `savings_moved_7d` |
| CustomerProfile | `loan_or_overdraft_7d_eur` | decimal | CALC | The victim is persuaded to take a loan | `loan_or_overdraft_7d` |
| CustomerProfile | `to_new_payees_24h_eur`, `to_new_payees_24h_count` | decimal, int | CALC | Splitting the amount to get around limits; count is the number of distinct new payees (fs-1.2 clarification of 2026-11-29: previously the number of payments; the feature set version was not changed, the models were retrained) | `amount_to_new_payees_24h`, `count_to_new_payees_24h` |
| CustomerProfile | `supplier_share` | float 0–1 | CALC | Share of payments to suppliers: large business payments are normal | `supplier_share` |
| PayeeStats | `distinct_boc_senders_7d` | int | CALC | Several of the bank's customers pay one IBAN: visible before complaints | `payee_boc_senders_7d` |
| PayeeStats | `dwell_minutes_median_24h` | float \| null | CALC (only the bank's own accounts) | How many minutes the money stays between inflow and outflow | `dwell_minutes` |
| PayeeStats | `outflow_new_payees_24h`, `outflow_crypto_share_24h`, `cash_withdrawal_share_24h` | int, float 0–1 | CALC (only the bank's own accounts) | Where and how the mule moves money out | `outflow_new_payees_count`, `outflow_crypto_share`, `cash_withdrawal_share` |
| PayeeStats | `inflow_round_share_7d` | float 0–1 | CALC | Round amounts among incoming payments | `inflow_round_share` |
| PayeeStats | `dormant_days_before_activity` | int \| null | CALC (only the bank's own accounts) | The account was silent, then suddenly came alive: bought or rented | `dormant_then_active` |
| PayeeStats | `hops_to_known_mule` | int \| null | CALC (a graph service, hourly; not in the current version — always NaN) | Distance to a known mule through transfers and devices | `hops_to_known_mule` |
| Payee, PaymentRequest | `supplier_tin`, `supplier_vat`, `supplier_reg_no` | string \| null | BANK / SYN, REQ | Supplier key for the changed-details features | `supplier_*`, `iban_new_for_known_supplier` |

Payee `created_at` and `name_type`, the Session ML fields and the Transaction categories from this table are already in the upload format as optional fields; the CustomerProfile and PayeeStats statistics from this table are computed by the core as features (see [models-and-features.md](models-and-features.md)). A missing field gives a NaN feature.

Three rules for training data:

- **Feature snapshot.** The decision log stores all features and facts at decision time and the versions of the models and the decision config. The training set is recomputed at the time of each event by the same code over rows with `known_at` not later than the payment time; the log snapshots are for reproducing a decision and for drift in monitoring.
- **Unknown is null, not false.** This applies to `on_active_call`, `remote_access_active`, `screen_sharing_active` and all SDK fields.
- **The models do not read `vulnerability_score`:** their inputs are the factors themselves (age, digital\_since, self\_declared\_vulnerability, previous\_fraud\_victim, protection\_mode).

## Upload format

The bank uploads data through the API at the contour's address (`/v1/training/datasets` for training, `/v1/serving/datasets` for serving; below `…/datasets`):

- `POST …/datasets` creates an upload and returns `upload_id`.
- `PUT …/datasets/{upload_id}/files/{entity}` accepts an entity file (and `control_cases` — the control cases file). The format is detected from `?format=csv|parquet`, from `Content-Type: text/csv`, or from the Parquet file signature.
- `POST …/datasets/{upload_id}/commit` checks the files, produces a report and fixes an immutable dataset version. By default it answers 202 and runs in the background; progress and the result are at `GET …/datasets/{upload_id}`. With `?wait=true` it is synchronous: 200 with the report, or 422 with the report if checks fail. A commit of this upload already running gives 409 `commit_busy`.

All sources write through this same path: a bank export, the bank export source (`POST /v1/serving/sources/bank/datasets` fetches a manifest plus files in the upload format from `TI_BANK_URL` and commits a new upload into the serving contour only — SERVING, history for decisions, not training; there is no `purpose` parameter; the same content fingerprint as the loaded version gives `UNCHANGED` and no new version), and the synthetic data generator in `datalab/` (the core's own generator `ti.sources.generator` is a stub). When the bank source is configured (`TI_BANK_URL`, `TI_BANK_KEY`) and there is no SERVING version, the core runs this initialisation itself at startup, in the background; until it finishes `/readyz` answers 503. A file larger than `TI_MAX_UPLOAD_MB` (200 MB by default) gives 413. The file schemas in code are `ti.contracts.entities` (JSON: `contracts/schemas/entities_upload.json`, `entities_stored.json`); if they disagree with the tables in this document, the code is right. The endpoints are described in [REFERENCE.md](../REFERENCE.md); the training pipeline in [models-and-features.md](models-and-features.md).

| File (entity) | Entity in this document | Key | Where it comes from in the bank |
| --- | --- | --- | --- |
| customers | Customer | customer\_id | CRM, KYC |
| accounts | Account | account\_id | Core banking system |
| devices | Device / DeviceLink | device\_id + customer\_id | Online and mobile banking login logs |
| sessions | Session (+ `customer_id`, `device_id`) | session\_id | Session logs, SDK in the app |
| payees | Payee | payee\_id | The customer's payee list; a payment does not need a record (since fs-1.3 familiarity comes from payments) |
| transactions | Transaction | transaction\_id | Account bookings |
| payments | PaymentRequest, flat | payment\_id | Payment gateway: payment orders, including cancelled ones |
| decisions | Decision | decision\_id | Decision log, if there is history |
| labels | Label (section below) | subject\_type + subject\_id + known\_at | Fraud cases, customer complaints, AML |

Every file must contain the key, the fields marked "Req." in the entity table and two service timestamps. The decisions file is optional: past decisions are not used by the models, they are for simulation and comparison; in it `reasons` is a JSON string, and instead of the `action` object there are `action_type` and `flow_id`. AccountEvent is not part of the upload format.

How the files differ from the entity tables:

- **payments** is a flat PaymentRequest: instead of the `session` object there is a `session_id` reference; added are `amount_eur` (required), `outcome` (enum: `EXECUTED`, `CANCELLED_BY_CUSTOMER`, `HELD`, `REJECTED`) and `transaction_id` (the booking, if the payment was executed); `device_id` and `session_id` are optional (B2B files do not have them — device and session features will be NaN); `device_id` also feeds device age; `mode` and `bank_fraud_score` are optional.
- **payees** records are optional per payment (fs-1.3): customers often pay a typed or pasted IBAN without saving the payee. Payee familiarity (`payee_is_new`, `payee_prior_payments_180d`, `days_since_first_payment_to_payee`) comes from accepted payments (outcome not `CANCELLED_BY_CUSTOMER` or `REJECTED`) and bookings; a record only adds `minutes_since_payee_added`, the payee's institution type and, if older than 7 days, familiarity.
- **Two forms.** A source sends the plain IBAN (`accounts.iban`, `payees.iban`, `transactions.counterparty_iban`, `payments.creditor_iban`); at commit it is replaced with `*_hash` and the derived country and bank code, and supplier identifiers with `supplier_id_hash` (the supplier name with `supplier_name_hash`). A dataset version has no plain IBAN; after commit only the report remains in the upload folder. A file that already carries the hashes (stored form, for example from `ti datasets export-serving`) is accepted as is.
- **Empty values for statements without counterparty details (dataset schema 1.3).** `transactions.counterparty_iban` (`_hash`), `counterparty_name`, `payment_type` and `accounts.iban` (`iban_hash`) must be present in the file, but the value may be empty — in both contours (TRAINING and SERVING): the features have an explicit rule for empty values, and the share of empty values shows in the upload report as a `null_share` warning. Values are not imputed. Since version 1.4 `transactions.balance_after` may also be empty: the bank does not always provide a balance from which it can be reconstructed reliably.
- **control\_cases.json** — control cases: `PaymentRequest` requests with an expected decision (`expect_at_least` / `expect_at_most`); copied into the dataset version with a hash instead of the IBAN. Format below.

### Control cases

`control_cases.json` is a `ControlCaseSet` (`ti.contracts.artifacts`, JSON schema `contracts/schemas/control_cases.json`):

| Field | Type | Req. | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | no (default `1.2`) | Schema version |
| `as_of` | datetime | yes | The moment for which the online store is built when the cases are run (end of history) |
| `cases` | array | yes | The cases |
| `cases[].case_id` | string | yes | Case id |
| `cases[].description` | string | yes | What the case checks |
| `cases[].request` | PaymentRequest | yes | The request. In the upload with plain `creditor_iban`; in the dataset version without it (hash with the dataset's key, country and bank code) |
| `cases[].expect_at_least` | action \| null | no | The decision must be at least this strict |
| `cases[].expect_at_most` | action \| null | no | The decision must be at most this strict |

Actions are ordered `ALLOW` < `WARN` < `CHALLENGE` < `COOLING_OFF` < `HOLD`.

```json
{"schema_version": "1.2", "as_of": "2026-11-27T00:00:00Z", "cases": [
  {"case_id": "maria_safe_account",
   "description": "EUR 48,000 to a mule account opened 9 days ago, during a phone call",
   "request": {"payment_id": "cc_maria", "customer_id": "cust_maria", "debtor_account_id": "acc_maria_cur",
               "amount": 48000.0, "currency": "EUR", "payment_type": "INTERNAL", "mode": "LIVE", "...": "..."},
   "expect_at_least": "COOLING_OFF"}]}
```

### Two independent contours: TRAINING and SERVING

An upload and a dataset version have a `purpose`. It is set by the address: `POST /v1/training/datasets` — TRAINING, `POST /v1/serving/datasets` — SERVING; there is no request parameter. In the CLI: `ti datasets commit <dir> --purpose training|serving` (required). The purpose is written to `manifest.json` and is visible in the responses of `GET /v1/{training|serving}/datasets` (versions of that contour only), `GET /v1/{training|serving}/datasets/{upload_id}` (an upload of the other contour gives 404) and `GET /v1/status`. There are two purposes; there is no third ("both"):

- **TRAINING** (`/v1/training/datasets`; a manifest without the field, schema ≤ 1.1, is read as TRAINING) — only training, threshold fitting (and recomputation on a settings PATCH), monitoring and automatic retraining. The "current dataset" for training is the union of TRAINING versions only (their labels and the deltas between them); the label store (`POST /v1/serving/labels`, operator verdicts) and the event store (`data/events/`: outcomes and payments from serving) are not part of it, and serving labels are not added to a new version at commit either. TRAINING data does not go into the decision engine's history. Retraining is a human decision on checked data: nothing goes from serving into training automatically. Moving serving data into training is done only by a person: `ti datasets export-serving <dir>` (or `POST /v1/training/harvests`) exports the current serving history (SERVING versions + labels from `POST /v1/serving/labels` and operator verdicts + outcomes and payments from `data/events/` + the holdout mark from the decision log) in the upload format (stored form, IBANs already hashed), labelled by the feedback rules ("Feedback from serving" below); a person checks it and commits it to the training contour: `ti datasets commit <dir> --purpose training`.
- **SERVING** (`/v1/serving/datasets`) — only the decision engine's history: online features, known payees and devices, the account graph (`GET /v1/serving/accounts/{account_id}/graph`), mule model scores for these accounts and mule alerts. It does not go into training, thresholds or monitoring.

The contours do not see each other. The engine's history is the union of SERVING versions with the label and event stores (an assembled `merge:` version with purpose=SERVING; training on it, as on a SERVING version itself, is refused with 400). With no SERVING version the service is ready (if models are released), the history is empty, and decisions are made as for customers without history; `GET /v1/status` → `history: {empty, dataset_id, customers, accounts}`. After a SERVING commit through the API the engine is rebuilt before the status becomes COMMITTED; a commit outside the service (CLI) is picked up by the engine at the release reconciliation (at least every 15 s, on the next request) — no retraining or restart needed.

The same `customer_id` / `account_id` in TRAINING and SERVING is allowed, and they do not affect each other. Within one contour a repeated id is an update: the row with the later `known_at` wins. For the same data to work in both contours it is uploaded twice; `ti bootstrap <dir>` does this itself (two commits; `--no-serving` commits only to training). Each upload is checked on its own (references only within its own contour; `labels` is required and may be empty).

Control cases are taken from `control_cases.json` of all loaded versions (TRAINING and SERVING; the same `case_id` from a later version replaces the earlier one) and are run on the engine's history (SERVING). A case whose customer is not in the SERVING history is skipped with a warning in the training run, at training and at approve, instead of failing.

### Service fields event\_time and known\_at

- `event_time` — when the event happened: the payment was created, the device first logged in, the limit was raised.
- `known_at` — when the bank learned about it and could use it. Always `known_at` ≥ `event_time`.

All timestamps are UTC. The point-in-time feature builder takes only rows with `known_at` not later than the decision time. So training sees exactly what the model would see in serving, and no future data leaks into the training set.

Example. A payment went out on March 3 at 14:05, the complaint came on March 9. The label row has `event_time` = March 3 14:05, `known_at` = March 9. The feature "the payee has complaints" for another customer's payment on March 5 does not see this label; for a payment on March 10 it does.

### Formats

- Parquet or CSV in UTF-8, one file per entity in an upload.
- Time in UTC, ISO 8601: `2026-03-03T14:05:00Z`.
- Amounts in EUR plus the original amount and currency code.
- The IBAN is hashed on intake (HMAC-SHA256 with the bank's key `TI_IBAN_HASH_KEY`; format `ih_` + 32 hex). The raw store holds only `iban_hash`. Supplier identifiers and names are hashed the same way (`sk_` + 32 hex).
- A missing value is an empty field in CSV or null in Parquet. Not 0 and not a placeholder string.

### Checks at commit

| Check | Code in the report | Level | What the service does |
| --- | --- | --- | --- |
| Schema and column types, enum values, IBAN format, label matches `subject_type` | `schema` | error | Rejects the upload; the report has the field and the expected type |
| Unknown column | `schema` | warning | Accepts and drops the column; the report names it |
| Required fields filled | `required` | error | Rejects the upload; the report has the field and the number of rows |
| File of a required entity present (all except decisions) | `required` | error | Rejects the upload |
| References exist (customer\_id, account\_id, session\_id, payment\_id; labels.subject\_id → payments or accounts) | `reference` | error | Rejects the upload; the report has example keys without a match |
| Duplicate keys | `duplicate_key` | error | Rejects the upload; the report has the keys |
| `known_at` ≥ `event_time` | `known_at_before_event_time` | error | Rejects the upload; the report has the number of violations |
| Share of missing values in a field above 10% | `null_share` | warning | Accepts; the report has the field, the share and the threshold |
| Optional field used by features not sent (`payments.device_id`, `payments.session_id`, `payees.bank_bic`) | `missing_optional_field` | warning | Accepts; the report says which features will be NaN |
| Value out of range (amount ≤ 0, date in the future) | `out_of_range` | warning | Accepts; the report has the field and the number of rows |
| Days without data within the period | `gap_days` | warning | Accepts; the report has the missing dates |
| Few labels: fewer than 30 rows of a target label (FRAUD, HONEST for payments; MULE, NOT\_MULE for accounts) | `label_share` | warning | Accepts; the report has the share and count per label |

An error-level issue rejects the whole upload and no dataset version is created. A warning goes into the report and the version is created.

An optional field can be left out. The upload passes, the features that depend on it will be NaN, and the report lists the field as missing.

Example report (numbers are illustrative; `expected` strings are service messages, currently in Russian):

```json
{
  "dataset_id": "ds_0007",
  "upload_id": "up_0012",
  "status": "COMMITTED",
  "version": 7,
  "entities": {
    "payments": {"rows": 120000, "errors": [], "warnings": [
      {"check": "null_share", "field": "device_id", "value": 0.18, "threshold": 0.10}
    ]},
    "labels": {"rows": 900, "errors": [], "warnings": [
      {"check": "label_share", "label": "FRAUD", "value": 0.0002, "count": 24, "expected": ">= 30 строк (PAYMENT)"}
    ]}
  },
  "missing_entities": ["decisions"],
  "missing_optional_fields": ["customers.digital_since"],
  "period": {"from": "2026-01-01T00:00:00Z", "to": "2026-06-30T23:59:59Z", "gaps": []}
}
```

### Event stream

Not in the current version: an HTTP input that accepts the same entities row by row and in batches as events happen. An event row would match a file row, including `event_time` and `known_at`, pass the same checks and land in the same raw store.

Between uploads the core currently receives only payment outcomes: `POST /v1/serving/payments/{payment_id}/outcome` with `outcome` = `EXECUTED`, `CANCELLED` or `REJECTED` and the time `occurred_at` (not earlier than the payment's `requested_at`). The outcome is appended as a payment row in `data/events/` (`CANCELLED` → `CANCELLED_BY_CUSTOMER`) and goes into the decision engine's history (SERVING), but not into the training dataset: nothing goes from serving into training automatically (to move it, use `ti datasets export-serving`, see "Two independent contours"). A payment whose `applied_action` is ALLOW or WARN, and so any payment in SHADOW, enters the customer's and payee's history immediately; a stopped one (CHALLENGE, COOLING\_OFF, HOLD in LIVE) only after `EXECUTED`. `CANCELLED` or `REJECTED` for a payment that is already in the history removes it. Repeating the same outcome changes nothing; a different outcome gives 409. The online store is updated by decisions, outcomes and labels.

## Labels

Labels arrive through `POST /v1/serving/labels` (body `{"labels": [...]}`) or as the labels file in an upload. In the reference integration, guard sets analyst and AML labels: when a case is closed it sends a row with source ANALYST (a payment case) or AML (an account alert). The bank learns the outcome after the payment, so each label has its own `known_at`. How each label is used by the models is described in [models-and-features.md](models-and-features.md).

| Payment label | When it is set | Source |
| --- | --- | --- |
| FRAUD | Confirmed that the customer paid under a fraudster's influence. All payments of the case get it, including a €1 test payment and payment for a fake purchase | Analyst, after a customer complaint |
| PROBABLE\_FRAUD | The customer cancelled the payment and confirmed they were pressured | Customer's answers, analyst |
| HONEST | No complaint within the maturation window | Service |
| UNKNOWN | The payment is younger than the maturation window, or cancelled without explanation | Service |
| FALSE\_CLAIM | The customer claimed fraud, and the investigation disproved it | Analyst |
| ATO | Not the customer paid: account takeover. Out of scope | Analyst |
| DISPUTE | A dispute with a real seller, no fraud | Analyst |
| FRAUD\_OTHER | A mule moving money out of its own account | Analyst, AML |

| Account label | When it is set | Source |
| --- | --- | --- |
| MULE | An account at the bank is confirmed as a mule | AML or analyst |
| NOT\_MULE | The account alert was reviewed; the account is not a mule | AML or analyst |

AML labels are sensitive: the customer must not be tipped off about the review. Access to them is granted by role.

A `POST /v1/serving/labels` row:

| Field | Type | Req. | Meaning |
| --- | --- | --- | --- |
| subject\_type | PAYMENT or ACCOUNT | yes | What the label refers to |
| subject\_id | string | yes | payment\_id or account\_id |
| label | enum from the tables above (payment labels for PAYMENT, account labels for ACCOUNT) | yes | The label value |
| scam\_type | SAFE\_ACCOUNT, INVESTMENT, ROMANCE, INVOICE, PURCHASE, OTHER | no | Scheme type, if known; the target of the scam type model |
| case\_id | string | no | The case that links payments of one scheme |
| event\_time | datetime | yes | Payment time or start of the account's activity |
| known\_at | datetime | yes | When the bank learned: complaint, analyst or AML decision |
| source | CUSTOMER\_COMPLAINT, ANALYST, AML, MATURATION, SERVING\_EXPORT | yes | Who set the label (SERVING\_EXPORT: the feedback rules of `ti datasets export-serving`, see below) |

```json
{"subject_type": "PAYMENT", "subject_id": "pay_8812", "label": "FRAUD", "scam_type": "SAFE_ACCOUNT",
 "case_id": "CASE-1042", "event_time": "2026-03-03T14:05:00Z", "known_at": "2026-03-09T10:20:00Z", "source": "ANALYST"}
```

**Maturation.** A payment without a label stays UNKNOWN until the maturation window passes (default 30 days; the exact value is an open question). If there was no complaint in that time, the service sets HONEST with source MATURATION and `known_at` at the end of the window when the dataset is built. Payments with outcome `CANCELLED_BY_CUSTOMER` or `REJECTED` stay UNKNOWN.

**Replacing a label.** A new row for the same subject replaces the previous one: the row with the latest `known_at` wins. Old rows are not deleted, so training as of a past date sees the label that was known then. Example: HONEST after maturation, then a complaint after 45 days and FRAUD.

### Feedback from serving

Serving data reaches training only through one deliberate step: `ti datasets export-serving <dir>` (or
`POST /v1/training/harvests`, which puts the same files into a new TRAINING upload), a person's review, and
a commit as TRAINING. The export copies the serving history (SERVING versions merged with the label and
event stores) and adds what a training set needs:

- **One label per payment**, as known at `as_of` (default now), by these rules (`ti.api.feedback`):
  FRAUD or PROBABLE\_FRAUD from an operator, AML or a customer complaint is kept (an operator rejection as
  fraud is `REJECTED` + FRAUD). HONEST only when the payment executed and `maturation_days` (default 30)
  passed with no complaint (source MATURATION), or when an operator released it as genuine and it then
  executed and matured (the verdict's source, `known_at` not before maturity). Everything else is
  UNKNOWN with source SERVING\_EXPORT and `known_at = event_time`, so commit does not mature it into
  HONEST later: immature, stopped with no outcome, released but not executed, `REJECTED` without a fraud
  label, cancelled by the customer. A cancellation after a warning or pause is evidence of a scam the
  warning stopped, not proof, and honest customers also cancel under friction: by default it is excluded;
  the retraining policy's `cancelled_after_warning: PROBABLE_FRAUD` exports it as PROBABLE\_FRAUD, which
  model 1 uses only with `include_probable_fraud`. A later confirmed fraud label replaces the exclusion.
  Maturation rows of the serving history are not exported; account labels pass through.
- **Holdout mark**: `payments.holdout` and `payments.holdout_share` (optional service columns, only written
  by the export, not listed as missing in other uploads) from the decision log. Holdout payments were
  let through regardless of the score; training weights them (see models-and-features.md).
- **Decided payments without a row** (the bank reported no outcome) are added from the decision log if
  their customer and account are in the history.
- `harvest_report.json`: payments per rule, settings and `as_of`, for the reviewer; commit ignores it.

Once committed, the harvested labels are labels of a TRAINING version: they count toward the retraining
policy's `min_new_labels`, and the new model still needs checks, control cases and human approval.

## What each source provides

All sources write through one upload format. Only a bank export and synthetic data are usable for training.

| Source | What it has | What it lacks | What it is for |
| --- | --- | --- | --- |
| Bank export (a directory, or the bank export source `TI_BANK_URL`) | All entities to the extent they exist in the bank's internal systems | Depends on the bank; whatever is missing arrives as missing values | Training and serving decisions |
| Synthetic data generator (`datalab.synth`) | All entities and labels, fraud scenarios, control cases | The real distribution: quality on synthetic data says nothing about performance on bank data | Full cycle: upload, train, check, approve, see new decisions; evaluation |
| Public dataset adapter (`datalab.amlworld`, IBM "Transactions for Anti Money Laundering") | Transactions for the mule model | What the source lacks is listed in `adapter_report.json` | Mule model checks |

## Output data

**Decision** — the response of `POST /v1/serving/decisions` and `POST /v1/serving/decisions/{decision_id}/answers`.

| Field | Type | Description |
| --- | --- | --- |
| `decision_id` | string | Key in the log |
| `payment_id` | string | From the request |
| `decision` | enum: `ALLOW`, `WARN`, `CHALLENGE`, `COOLING_OFF`, `HOLD` | Recommended response |
| `risk_score` | float 0–1 | Fraud probability from the fraud model (raw CatBoost score, no separate calibration); 0 if the model was not called (own account) |
| `reasons` | `[{code, weight, text}]` | For example `{"code":"AMOUNT_X_P95","weight":0.50,"text":"Сумма в 171 раз больше обычной"}` (reason texts are currently in Russian). weight is the feature's contribution to the score by TreeSHAP (1.0 for a rule); the three strongest are returned |
| `scam_type_guess` | enum: `SAFE_ACCOUNT`, `INVESTMENT`, `ROMANCE`, `INVOICE`, `PURCHASE`, `OTHER`, `UNKNOWN` | Most likely scheme type from the scam type model; UNKNOWN — the model was not called. It selects the question flow |
| `action` | `{type, flow_id?, cooling_off_hours?, notify_trusted_contact?}` | What to show the customer |
| `override` | enum: `OWN_ACCOUNT`, `MATERIALITY_CAP`, `PAYEE_ON_WATCHLIST`, `WATCHLIST_ESTABLISHED_PAYEE`, `HOLDOUT`, `CUSTOMER_ANSWER` \| null | The rule that changed the threshold decision; `risk_score` stays as computed |
| `analyst_summary` | string \| null | LLM text for the analyst. Not in the current version: the field is always empty |
| `model_version` | string | Versions of the models and the decision config, for example `fraud-0003+scam_type-0003+mule-0003@dc-0007` |
| `mode` | enum: `LIVE`, `SHADOW` | Effective mode: SHADOW if SHADOW is set in the request or in the service mode |
| `applied_action` | enum as `decision` | What the bank should apply: `ALLOW` in SHADOW, `decision` in LIVE |
| `latency_ms` | int |  |
| `questions` | `[{question_id, text, answer_type, options}]` \| null | Questions of the `action.flow_id` flow, if `decision` = CHALLENGE |
| `expires_after_minutes`, `expires_at` | int, datetime \| null | CHALLENGE: how long to wait for answers and until when; without an answer the payment is cancelled |
| `can_confirm_from` | datetime \| null | COOLING\_OFF: the payment can be confirmed no earlier than this moment |

The thresholds between decisions are not fixed. The decision layer fits them for each model version to the segment's friction budgets: what share of honest payments may get questions, what share may be paused, and how many cases the analysts can handle.

Rules on facts apply on top of the threshold settings. A transfer to the customer's own account gets `ALLOW` immediately. Below the segment's materiality threshold (defaults €1,000; €5,000 for SME and corporate customers) the decision is at most `WARN`; the cap does not apply to transfers to `CRYPTO_VASP` and EMI, to a foreign payee, or to a payee with `payee_mule_score` of at least 0.5. A payee on the watchlist gives `HOLD` at any amount; for a transfer below the materiality threshold to a long-standing payee whose account is at the bank — `COOLING_OFF`. In these cases the response has the `override` field, and `risk_score` stays as computed. Customer answers can only raise the decision. The rules are not trained and are changed through the decision config.

**Challenge** — the dialogue with the customer. There is no separate entity or endpoint in the current version: the questions, deadline and flow arrive in Decision fields (`questions`, `expires_at`, `action.flow_id`); the bank passes the customer's answers to guard (`POST /v1/payments/{payment_id}/answers`), and guard passes them to the core through `POST /v1/serving/decisions/{decision_id}/answers` (body `{"answers": [{question_id, value, answered_at}]}`); the response is an updated Decision. Below are the dialogue fields in the target design.

| Field | Type | Description |
| --- | --- | --- |
| `challenge_id` | string |  |
| `decision_id` | string |  |
| `flow_id` | enum: `safe_account_scam`, `investment_scam`, `romance_scam`, `invoice_change`, `general_scam` |  |
| `questions` | `[{question_id, text, answer_type, options}]` | From the closed list `challenge.flows` of the decision config, for example "Did someone call you and ask you to transfer money?"; answer\_type is the choice of one answer code from `options` |
| `answers` | `[{question_id, value, answered_at}]` |  |
| `outcome` | enum: `PROCEED`, `CANCELLED_BY_CUSTOMER`, `ESCALATED`, `EXPIRED` | The answer "yes, the bank called me" → `ESCALATED` |
| `expires_at` | datetime | No answer before the deadline (30 min by default) → `EXPIRED`; for CHALLENGE the payment is cancelled, for COOLING\_OFF the fate of the payment is decided by the pause timer |

**TrustedContact** — a trusted person the customer appointed in advance. Not in the current version: the entity does not exist, and the `action.notify_trusted_contact` field notifies no one.

| Field | Type | Description |
| --- | --- | --- |
| `trusted_contact_id` | string |  |
| `customer_id` | string |  |
| `name`, `relation` | string | "Son Nikos" |
| `channel` | enum: `SMS`, `PUSH`, `TELEGRAM` |  |
| `address` | string | Phone / chat id |
| `permissions` | enum: `NOTIFY_ONLY`, `APPROVE_ABOVE_THRESHOLD` | Only notify, or approve large transfers. On APPROVE a payment in COOLING\_OFF goes out immediately; a refusal or no answer keeps the pause until it ends; a trusted contact cannot lift HOLD |
| `threshold_eur` | decimal |  |
| `consent_at` | datetime | Customer consent (GDPR) |

**AuditLog** — the core's audit log, append-only. The request, features and decision are in the decision log (`DecisionRecord`); the audit log records who did what, without personal data. Read with `GET /v1/audit`, verify the chain with `GET /v1/audit/verify`.

| Field | Type | Description |
| --- | --- | --- |
| `event_id` | string |  |
| `at` | datetime |  |
| `actor` | string | Who did it: a role or `role:name` |
| `action` | string | One of `decision`, `upload`, `commit`, `labels`, `training_run`, `register`, `approve`, `promote`, `retire`, `rollback`, `attach_config`, `config`, `config_rollback`, `mode`, `watchlist`, `retraining_policy`, `erase`, `readiness`, `monitoring_check` |
| `subject` | string \| null | What it refers to: `decision_id`, model version, `dataset_id` and so on |
| `detail` | json | Details without personal data |
| `prev_hash`, `hash` | string | Hash chain: any retroactive edit is visible |

The investigation result (`final_label`) is not stored in the audit log: it arrives as a label and is linked to the decision through `payment_id`. Cases, stopped payments and the operator action log are kept by guard in its own store.

## Synthetic dataset

**There is no real labelled fraud data for testing, so a labelled set is generated: customers with 180 days of history and injected fraud scenarios.** Metrics are computed on it.

The generator lives outside the core, in `datalab/` (`datalab.synth`; see [datalab/README.md](../../datalab/README.md)); in the core `ti.sources.generator` is a stub. Its parameters are in `datalab/src/datalab/synth/params.py`, each tagged with its source. Below is the original design of the set; where it differs from the parameters in `datalab`, the code is right. Three fixed personas (`ti.contracts.DEMO_PERSONAS`) are always present because the control cases refer to them.

**Personas** — archetypes for generation; the first two are fixed personas used by the control cases.

| Persona | Share | Profile | Usual behaviour |
| --- | --- | --- | --- |
| Despina, 78 | 15% (pensioners) | `RETIRED`, `70-79`, branch, in the app for half a year | Pension coming in; exactly 5 payees over 180 days (3 utilities and 2 pharmacies, ≤ €300), no transfers to family; savings €50–60k |
| Andreas, 41 | 10% (business owners) | RETAIL, `SELF_EMPLOYED`, `40-59`, mobile | Regular transfers of €5–60k to suppliers, many payees |
| Salaried employee | 45% | `EMPLOYED`, `25-59` | Salary, rent, transfers to friends |
| Student | 10% | `STUDENT`, `18-24` | Small amounts; some accounts are mules |
| SME | 20% | `SME` | Supplier invoices, staff salaries |

**Fraud scenarios** — which indicators the generator injects.

| `fraud_label` | Who more often | What is generated |
| --- | --- | --- |
| `FRAUD_SAFE_ACCOUNT` | Pensioners | New payee and 70–95% of the balance always; new device \~40%, raised limit \~50%, active call \~60% (Android only), 2–3 transfers in a row \~30% |
| `FRAUD_INVESTMENT` | Employees, pensioners | Growing transfers to `CRYPTO_VASP` / EMI abroad over 2–6 weeks |
| `FRAUD_ROMANCE` | Pensioners, people living alone | Repeated transfers to one new payee abroad, growing amounts |
| `FRAUD_INVOICE` | SME | A supplier with the same name but a new IBAN; VoP `CLOSE_MATCH` / `NO_MATCH` |
| Mules | Students, new accounts | Incoming payments from many senders, outflow within 24 h (`passthrough_ratio` > 0.8) |

False positives are also generated on purpose: a pensioner buys a car, an employee pays a deposit on a flat. Otherwise the metrics come out unfairly good. Generator invariants: the account balance never goes negative (the bank does not execute a debit without cover, and the generator does not create one); each customer's inflows and outflows are balanced per month; an SME has 10–40 regular payers, and a stream of new senders happens only in the tourism business (about 20% of SMEs), which pays regular suppliers; a student's friends keep sending small transfers to him after he has become a mule. Without the first SME rule, in the fourth trial run 41 of 46 mule alerts fell on honest SMEs.

Generator assumptions that the metrics depend on. They are shown next to the numbers:

| Parameter | Value | Origin |
| --- | --- | --- |
| Honest VoP mismatches | CLOSE\_MATCH 4%, NO\_MATCH 1%; the customer confirms half of them | Assumption, to be checked with the bank |
| bank\_fraud\_score on honest payments | Noise 0–0.1 for half of them | Assumption |
| Large first payments to a new payee (car, deposit) | About 6 per 100 customers over 45 days | Assumption |
| SAFE\_ACCOUNT indicators | New payee and 70–95% of the balance always; new device \~40%, raised limit \~50%, active call \~60% on Android only, 2–3 transfers in a row \~30% | Assumption; otherwise the scheme is caught 100% by construction |
| Honest calls during a payment | 2% of app payments on Android | Assumption; together with honest VoP mismatches it drives almost all false interventions |
| Honest small transfers to crypto exchanges, EMIs and abroad | For \~8% of employees and students, €50–500, 1–3 per month; for a third of them the habit starts inside the evaluation window, otherwise the first payment is never checked | Assumption; without them, lifting the cap for crypto and foreign transfers is free by construction |
| bank\_fraud\_score on fraud payments | 0–0.3: the bank's fraud system looks for a stranger in the account and barely sees a deceived owner | Assumption; otherwise BANK\_FRAUD\_SCORE does the work |
| Honest test transfer before a large one (€1, then the full amount) | For half of the large first payments | Assumption; checks that REPEAT\_GROWING\_PAYEE with one past payment does not become a source of false alarms |
| Payments without a payee record (IBAN typed or pasted, payee not saved; all payments to that payee go without a record) | 30% of honest new payees (`Honest.no_payee_record_new`), 15% of established honest payees (`Honest.no_payee_record_established`), 30% of scam payees (`Fraud.no_payee_record_share`) | Assumption, not backed by data: no Cyprus figure exists. The scam share equals the honest new-payee share on purpose, so a missing record alone does not separate fraud from honest payments |

An honest car purchase is indistinguishable from fraud by its signals, so the right response to it is a pause with questions, not a block. Results should be reported as "tested on scenarios", not as "X% accuracy".

Metrics: recall by amount (share of euros saved), FPR by transfers (share of honest transfers with an intervention), p99 latency.

**How metrics are computed.** The same rules apply to backtests and to shadow mode:

- History of 180 days, followed by a 45-day evaluation window ending on 27.11.2026 00:00; metrics are computed only over decisions in the window. Features are point-in-time. CustomerProfile is a daily snapshot at 00:00. Payee, PayeeStats and account features are computed as a stream on every booking (delay under 5 s), so a second transfer to the same payee is no longer counted as new. The balance at the time of an event comes from Transaction.balance\_after.
- An intervention is a CHALLENGE decision or higher; the WARN share is shown separately.
- A payment counts as protected with COOLING\_OFF or higher. CHALLENGE is shown but not counted: the fraudster prompts the victim's answers.
- A vulnerable customer has vulnerability\_score of at least 0.4; the intervention rate for vulnerable customers is shown next to the overall one.
- Recall is computed by amount and by case: a case is caught if its first payment is stopped. Recall by amount hides missed early small payments.
- The seed is fixed separately for the history and for the request fields (VoP, session).
- In a backtest the analyst is simulated from the ground truth: 4 h after an alert they confirm the account if it is a real mule and dismiss it otherwise. For payments in HOLD they cancel fraud payments and release honest ones. A complaint about missed fraud arrives 3 days after the last payment of the case, not after each one: the victim of an ongoing investment or romance scheme still trusts the fraudster and does not complain. Only then does the payee get REPORTED\_FRAUD. In the fourth trial run, a complaint after every payment produced 92% of the amount for ROMANCE with 0 of 4 first payments caught.
- Latency on a laptop is an order of magnitude, not a system measurement. Money in a backtest: a fraud payment with COOLING\_OFF or higher is not executed and the case is confirmed; an honest one with COOLING\_OFF is executed after the pause, with HOLD after 4 h by the analyst's decision; a mule's outgoing payment on pause is executed after it if the account is not yet frozen, and cancelled after a confirmed RESTRICT\_OUTBOUND or FREEZE\_AND\_REPORT. A payment order counts towards the mule's pass-through immediately, whatever the decision. Outgoing payments of a mule account after its recruitment are labelled FRAUD\_OTHER, form a separate category "mule outflows" and are counted neither in FPR nor in victim recall.

**Caveats on the numbers.** The third and fourth trial runs showed that some numbers come from how the synthetic data is built:

- SAFE\_ACCOUNT is caught 100% with any weakened indicators: a new payee and an amount of 70–95% of savings already give a base of 0.65. Honest car purchases and deposits behave the same way: 7 of 8 got an intervention.
- INVOICE is caught 100% because the generator always produces a VoP mismatch. The rate of false pauses for SMEs (2.8%) is entirely set by the assumption about honest mismatches.
- Recall by amount is almost entirely driven by SAFE\_ACCOUNT (61% of euros). Recall by case and by scheme should be shown, not one number.
- Vulnerable customers get fewer interventions than average, but that is 2 cases out of 274. The "no more than twice" guideline checks nothing on such a sample; the comparison is made only in shadow mode on bank data.
- Latency was measured in process memory, without Redis or network.

Sources:

- [EBA/ECB: joint report on payment fraud, December 2025](https://www.eba.europa.eu/publications-and-media/press-releases/joint-eba-ecb-report-payment-fraud-strong-authentication-remains-effective-fraudsters-are-adapting)
- [European Parliament: PSR agreement, November 2025](https://www.europarl.europa.eu/news/en/press-room/20251121IPR31540/payment-services-deal-more-protection-from-online-fraud-and-hidden-fees)
