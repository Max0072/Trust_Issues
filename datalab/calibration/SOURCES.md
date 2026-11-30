# Calibration of the synthetic data for Cyprus and BoC: sources

Collected on 2026-11-28 from public web sources only. All facts are in `findings.json`: one record is
one fact from one source. The note `derived: X/Y` means that we computed the number from numbers in
the same source.

## The most reliable sources

| Topic | Source | Why |
| --- | --- | --- |
| Age, citizenship, employment, internet banking by age | Eurostat API (`demo_pjangroup`, `migr_pop1ctz`, `lfsa_*`, `isoc_ci_ac_i`) | Numbers are taken directly from the JSON; data for 2025 |
| Earnings | CYSTAT, Earnings of Employees 2025 (Oct. 2026) | Social insurance data: median €1,953, mean €2,591 |
| Payments in Cyprus | Central Bank of Cyprus (CBC), Payment Statistics H1/H2 2025 | Average transfer €4,500, SEPA Instant 32% by number, average instant transfer €1,500 |
| Fraud in Cyprus | CBC, half-yearly fraud releases (H2 2024, H1 2025, H2 2025) | The main source for calibrating to Cyprus: average fraudulent transfer €5.5–8k (the highest in the euro area), payer manipulation 59–75% of cases, the customer bears ~95% of losses |
| Fraud in the EEA | Joint EBA/ECB reports for 2024 and 2025 | Fraud rate, payer manipulation share 74% by value, cross-border share 40–50% by value |
| BoC | FY2025 and 1Q2026 results on the Athens Exchange website | 504k active digital users, of them 475k in the app; deposits by business line |
| Mules | FCA multi-firm review 2025, Cifas, RUSI | Age, account lifetime, number of links in the chain |
| Receivers of scam money | PSR tables for 2022–2023 | Rates for specific firms: EMIs are 3–40 times higher than large banks |
| IBAN reference | Bank of Lithuania code registry, Bundesbank, real BoC and Hellenic IBANs | Codes 002 and 005, Revolut 32500, Paysera 35000, N26 10011001 |

With a caveat (`medium`): the UK Finance breakdown of APP scams by type for 2024–2025. The PDF could
not be read, so the numbers come from a search index of the report's text. The totals by type match
the totals in the HTML press releases exactly. The 2023 data comes from a reprint, so it is `low`.

## What was not found

The full list is in `gaps` in `findings.json`. The main gaps for the generator:

- **Complaint delay.** No distribution is published anywhere. There is only an indirect reference:
  romance payments stretch over 62 days on average (TSB, low).
- **Share of payments sent despite a VoP/CoP warning.** Not published in the UK or the EU.
- **Scam mix by type for Cyprus or the EU.** Not available. There is only the UK and bank helpdesk
  fraud in the Netherlands.
- **Median case amounts.** Not published anywhere; only means. There is the PSR tail: 0.2% of cases
  above £85k account for ~10% of the value.
- **Number of payments per case.** Only for romance: 9.7.
- **Victim age by type.** Only bands, all `low`.
- **Share of mule accounts among all accounts and typical mule amounts.** Not published.
- **BoC's number of customers and its market share.** No confirmed data.
- **IBAN codes of most Cypriot banks other than 002 and 005.**
- **Mobile banking separately from internet banking.** No such data.
- **Share of transfers made without saving the payee** (typed or pasted IBAN, one-off transfer).
  No Cypriot or EU figure. The generator uses assumptions: 30% of honest new payees
  (`no_payee_record_new`), 15% of established honest payees (`no_payee_record_established`), 30% of
  scam payees (`no_payee_record_share`).

## What remains an assumption

Comparison with the assumptions in `docs/spec/data-spec.md`:

| Specification assumption | What the data shows | Conclusion |
| --- | --- | --- |
| Honest VoP: CLOSE_MATCH 4%, NO_MATCH 1% | In the EU (Q2 2026, low) close 16%, no 15%; in Luxembourg 19% and 14% | Real shares in the EU are 4–15 times higher. These figures include business payments and the early stage of VoP, so for retail payments to one's own payee they are overstated. Keep as an assumption, but show the sensitivity of the metrics |
| "The customer confirms half of the mismatches" | No data | Remains an assumption |
| ~1% fraudulent transfers | The real share in the EEA and Cyprus is 0.001–0.002% by number | Our share is deliberately inflated ~500 times, for learnability. Label it as such whenever results are presented |
| SAFE_ACCOUNT amounts = 70–95% of the balance | Average fraudulent transfer in Cyprus €5.5–8k; impersonation in the UK ~£9k per case, in NL ~€4.4k | The order of magnitude matches. The share of the balance remains an assumption |
| Growing amounts and 2–6 weeks for INVESTMENT/ROMANCE | Romance: 9.7 payments and ~62 days per case (UK) | Romance should be stretched to ~2 months. Investment duration remains an assumption |
| Complaint 3 days after the last payment | No data | Remains an assumption |
| Mules are students and new accounts | 57% of mules are under 30 (Cifas 2026); 47% of closed accounts are under a year old; at EMIs 74% are under 6 months; but 45% of bank mules are accounts older than 2 years (FCA) | Add a scenario "old account recruited later". Mules from new accounts only are not enough |
| Mule cash-out within 24 h | After 24 h less than 15% remains on the account (low), more than half leaves within an hour (medium) | Confirmed |
| Receivers are CRYPTO_VASP and EMI | In the UK, EMIs receive 3–40 times more scam money per £1m of turnover | Confirmed qualitatively. The numeric share for Cyprus remains an assumption |
| Payments without a payee record: 30% of honest new payees, 15% of established honest payees, 30% of scam payees | No data | Remains an assumption. The scam share equals the honest new-payee share on purpose: a missing record alone should not separate fraud from honest payments |

**Computed from two sources, so not recorded as a finding.** Credit transfers in Cyprus per year ≈
27.8 million × 2 / 983 thousand residents ≈ **57 per resident**. This includes business and
government payments. Euro area: ~100 per year (2 × 50.4 per half-year).

**Transferability UK → Cyprus.**
- Scam type shares and average amounts from the UK are usable only as the shape of a distribution.
- In Cyprus there are few marketplace card-style purchases paid by transfer, and the average
  fraudulent transfer is higher.
- UK reimbursement (61–88%) does not transfer to Cyprus: there the customer bears ~95% of losses.

## Technical notes

- Some PDFs (EBA/ECB, CBC) were read through the text proxy `r.jina.ai`. Only public URLs were passed
  to it.
- WebFetch saved copies of some PDFs to a session working folder by itself. We did not download the
  files ourselves.
- Not opened: lloydsbank.com, reportfraud.police.uk, swift.com (IBAN registry), ECB Data Portal (503),
  Revolut help, the PSR and UK Finance PDFs. Either blocked, or a PDF that could not be read.
