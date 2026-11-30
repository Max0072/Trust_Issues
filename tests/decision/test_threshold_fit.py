"""Threshold fitting on synthetic scores shaped like raw CatBoost probabilities on a large dataset:
a tail of near-zero scores, small segments, ties of equal scores (no feature table)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from ti import decision as D
from ti.contracts import (
    DecisionConfig,
    ModelVersions,
    PaymentAction as PA,
    PaymentFacts,
    ThresholdFitPolicy,
    read_feature_table,
)
from ti.decision import _fit as F

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
MODELS = ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
DAYS = 30.0
STOPPING = (PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD)


@pytest.fixture()
def config() -> DecisionConfig:
    return D.default_config(MODELS, version="dc-0001").model_copy(update={"holdout_share": 0.0})


def _facts(customer_type: str, protection_mode: str) -> PaymentFacts:
    return PaymentFacts(
        amount_eur=5000.0, customer_type=customer_type, protection_mode=protection_mode, is_own_account=False,
        payee_is_internal=False, payee_on_watchlist=False, payee_established=False,
        payee_institution_type="BANK", has_trusted_contact=False,
    )


def _rows(prefix: str, scores: np.ndarray, fraud: set[int], customer_type: str = "RETAIL",
          protection_mode: str = "STANDARD") -> list[F.HistoryRow]:
    facts = _facts(customer_type, protection_mode)
    return [F.HistoryRow(f"{prefix}{i}", facts, float(s), "FRAUD" if i in fraud else "HONEST", False)
            for i, s in enumerate(scores)]


def _history(rows: list[F.HistoryRow]) -> F.History:
    manifest, _ = read_feature_table(FIX / "features" / "ft_0004")
    return F.History(manifest, rows, DAYS, None, None)


def _near_zero_tail(rng: np.random.Generator, n: int = 5000) -> tuple[np.ndarray, set[int]]:
    """99% of scores < 1e-4, 1% high; fraud is a third of the high ones."""
    s = rng.uniform(1e-7, 1e-4, n)
    hi = rng.choice(n, n // 100, replace=False)
    s[hi] = rng.uniform(0.05, 0.95, len(hi))
    return s, set(hi[: len(hi) // 3].tolist())


def _mins(cfg: DecisionConfig, name: str) -> dict[PA, float]:
    seg = next(s for s in cfg.segments if s.name == name)
    return {t.action: t.min for t in seg.thresholds}


def _fit(cfg: DecisionConfig, name: str):
    assert cfg.fit_report is not None
    return next(s for s in cfg.fit_report.segments if s.segment == name)


def _assert_strict_ladder(cfg: DecisionConfig) -> None:
    floors = F.floors(cfg)
    for seg in cfg.segments:
        mins = [t.min for t in seg.thresholds]
        assert mins == sorted(set(mins), reverse=True), f"{seg.name}: thresholds coincide: {seg.thresholds}"
        ranks = [t.action.rank for t in seg.thresholds]
        assert ranks == sorted(ranks, reverse=True)
        for t in seg.thresholds:
            if t.action in floors:
                assert t.min >= floors[t.action], f"{seg.name}: {t.action} below the lower bound"


def test_old_fit_was_degenerate_on_near_zero_tail(config: DecisionConfig) -> None:
    """Reproduction: a CHALLENGE budget of 2% over 4950 honest = 99 payments, but honest payments have only
    ~33 high scores — the threshold landed in the tail (~1e-4), HOLD (capacity 40/day) coincided with COOLING_OFF."""
    rng = np.random.default_rng(1)
    s, fraud = _near_zero_tail(rng)
    rows = _rows("a", s, fraud)
    honest = sorted((r.score for r in rows if r.label == "HONEST"), reverse=True)
    k = int(0.02 * len(honest))
    assert honest[k] < 1e-4  # the (k+1)-th honest score is in the zero tail


def test_near_zero_tail_respects_floors_and_order(config: DecisionConfig) -> None:
    rng = np.random.default_rng(1)
    s, fraud = _near_zero_tail(rng)
    cfg = F.fit_history(_history(_rows("a", s, fraud)), config, models=MODELS, version="dc-0002")
    _assert_strict_ladder(cfg)
    mins = _mins(cfg, "retail_payment")
    assert mins[PA.CHALLENGE] == 0.02 and mins[PA.COOLING_OFF] == 0.05 and mins[PA.HOLD] == 0.5
    assert mins[PA.WARN] == 0.01
    fit = _fit(cfg, "retail_payment")
    assert fit.threshold_source == "segment" and fit.payments == 5000
    by = {lv.action: lv for lv in fit.levels}
    for a in STOPPING:
        assert by[a].basis == "floor" and by[a].budget_min is not None and by[a].budget_min < 1e-3
    assert fit.challenge_or_above_share <= 0.02 and not fit.unreachable_budgets


def test_small_segment_takes_customer_type_pool(config: DecisionConfig) -> None:
    rng = np.random.default_rng(2)
    big, fraud = _near_zero_tail(rng)
    small = rng.uniform(1e-7, 5e-5, 80)
    small[0] = 0.62
    rows = _rows("a", big, fraud) + _rows("e", small, {0}, protection_mode="ENHANCED")
    cfg = F.fit_history(_history(rows), config, models=MODELS, version="dc-0002")
    _assert_strict_ladder(cfg)
    fit = _fit(cfg, "retail_enhanced")
    assert fit.threshold_source == "customer_type" and fit.payments == 80 and fit.fraud_payments == 1
    assert fit.fitted_on == ["retail_enhanced", "retail_payment"]
    assert any(w.startswith("segment retail_enhanced: too little data") and "retail_payment" in w
               for w in cfg.fit_report.warnings)
    mins = _mins(cfg, "retail_enhanced")
    assert all(mins[a] >= 0.02 for a in STOPPING)  # not 4e-06 / 7e-06 as before


def test_small_segment_zero_fraud_without_parent_uses_all_segments(config: DecisionConfig) -> None:
    rng = np.random.default_rng(3)
    big, fraud = _near_zero_tail(rng)
    sme = rng.uniform(1e-6, 3e-3, 150)  # SME is the only segment of its customer type, no fraud
    rows = _rows("a", big, fraud) + _rows("s", sme, set(), customer_type="SME")
    cfg = F.fit_history(_history(rows), config, models=MODELS, version="dc-0002")
    fit = _fit(cfg, "sme_payment")
    assert fit.threshold_source == "all" and fit.fraud_payments == 0
    assert set(fit.fitted_on) == {"retail_enhanced", "sme_payment", "retail_payment"}
    mins = _mins(cfg, "sme_payment")
    assert mins[PA.HOLD] > mins[PA.COOLING_OFF] > mins[PA.CHALLENGE] >= 0.02


def test_ties_share_never_exceeds_budget(config: DecisionConfig) -> None:
    """Ties: 20% of payments share one score at the budget boundary — the threshold is strictly above the tie."""
    n = 3000
    s = np.full(n, 0.000302)
    s[:600] = 0.3
    s[:20] = 0.6
    s[:5] = 0.9
    cfg = F.fit_history(_history(_rows("c", s, set(range(5)), customer_type="SME")), config, models=MODELS,
                        version="dc-0002", )
    fit = _fit(cfg, "sme_payment")
    assert fit.threshold_source == "segment"
    mins = _mins(cfg, "sme_payment")
    assert mins[PA.CHALLENGE] == pytest.approx(0.300001)  # strictly above the 0.3 tie
    assert fit.challenge_or_above_share <= 0.02 and fit.cooling_off_or_above_share <= 0.01
    _assert_strict_ladder(cfg)


def test_not_separable_action_is_not_assigned(config: DecisionConfig) -> None:
    """A 0.3 tie covers both the CHALLENGE budget (2%) and the COOLING_OFF budget (1%): both give threshold 0.300001 —
    COOLING_OFF cannot be separated from CHALLENGE and is not assigned; instead of equal thresholds — a warning."""
    n = 5000
    s = np.full(n, 1e-5)
    s[:250] = 0.3  # 5% of honest payments at one score
    s[:25] = 0.8  # 0.5% above
    fraud = set(range(n - 30, n))
    s[n - 30:] = 0.9
    cfg = F.fit_history(_history(_rows("t", s, fraud)), config, models=MODELS, version="dc-0002")
    seg = next(x for x in cfg.segments if x.name == "retail_payment")
    actions = [t.action for t in seg.thresholds]
    assert PA.COOLING_OFF not in actions and PA.CHALLENGE in actions and PA.HOLD in actions
    _assert_strict_ladder(cfg)
    fit = _fit(cfg, "retail_payment")
    co = next(lv for lv in fit.levels if lv.action == PA.COOLING_OFF)
    assert co.min is None and co.basis == "not_separable" and co.budget_min == pytest.approx(0.300001)
    assert any("COOLING_OFF is not assigned by threshold" in w and "CHALLENGE" in w for w in cfg.fit_report.warnings)
    assert fit.cooling_off_or_above_share <= 0.01  # an unassigned level does not break the budget


def test_hold_floor_separates_hold_from_cooling_off(config: DecisionConfig) -> None:
    """HOLD capacity exceeds the pause budget: by budget HOLD would land below COOLING_OFF (was: HOLD = COOLING_OFF);
    now HOLD starts from the 0.5 lower bound, above the pause."""
    rng = np.random.default_rng(5)
    n = 6000
    s = rng.beta(1, 30, n)
    fraud = set(range(60))
    s[:60] = rng.uniform(0.4, 0.99, 60)
    cfg = F.fit_history(_history(_rows("h", s, fraud)), config, models=MODELS, version="dc-0002")
    fit = _fit(cfg, "retail_payment")
    by = {lv.action: lv for lv in fit.levels}
    assert by[PA.COOLING_OFF].basis == "budget"
    assert by[PA.HOLD].budget_min is None or by[PA.HOLD].budget_min < by[PA.COOLING_OFF].min
    assert by[PA.HOLD].min == 0.5 and by[PA.HOLD].basis == "floor"
    _assert_strict_ladder(cfg)


def test_hold_raised_above_cooling_off_instead_of_dropped(config: DecisionConfig) -> None:
    """A 0.7 tie of honest payments lifts the pause above min_hold_score (0.700001), while HOLD capacity
    allows threshold 0.5: before, HOLD was not_separable and dropped, a 0.99 payment got COOLING_OFF.
    Now HOLD is strictly above the pause."""
    n = 5000
    s = np.full(n, 1e-5)
    s[:60] = 0.7  # 1.2% of honest payments at one score — above the 1% pause budget
    fraud = set(range(n - 30, n))
    s[n - 30:] = 0.99
    cfg = F.fit_history(_history(_rows("p", s, fraud)), config, models=MODELS, version="dc-0002")
    _assert_strict_ladder(cfg)
    fit = _fit(cfg, "retail_payment")
    by = {lv.action: lv for lv in fit.levels}
    assert by[PA.COOLING_OFF].min == pytest.approx(0.700001)
    assert by[PA.HOLD].basis == "above_cooling_off" and by[PA.HOLD].min == pytest.approx(0.700002)
    assert by[PA.HOLD].budget_min is None or by[PA.HOLD].budget_min <= by[PA.COOLING_OFF].min
    assert any("HOLD threshold raised to the pause threshold" in w for w in cfg.fit_report.warnings)
    seg = next(x for x in cfg.segments if x.name == "retail_payment")
    top = next(t for t in seg.thresholds if 0.99 >= t.min)
    assert top.action == PA.HOLD


def test_policy_floors_configurable_and_validated(config: DecisionConfig) -> None:
    rng = np.random.default_rng(1)
    s, fraud = _near_zero_tail(rng)
    custom = config.model_copy(update={"threshold_fit": ThresholdFitPolicy(
        min_challenge_score=0.1, min_cooling_off_score=0.2, min_hold_score=0.7, min_segment_payments=10,
        min_segment_fraud=1)})
    cfg = F.fit_history(_history(_rows("a", s, fraud)), custom, models=MODELS, version="dc-0002")
    mins = _mins(cfg, "retail_payment")
    assert (mins[PA.CHALLENGE], mins[PA.COOLING_OFF], mins[PA.HOLD]) == (0.1, 0.2, 0.7)
    with pytest.raises(ValidationError):
        ThresholdFitPolicy(min_challenge_score=0.3, min_cooling_off_score=0.2, min_hold_score=0.7)
    # an old configuration file without threshold_fit is read with default values
    assert DecisionConfig.model_validate(
        {k: v for k, v in config.model_dump().items() if k != "threshold_fit"}).threshold_fit == ThresholdFitPolicy()


def test_simulate_shows_origin_and_flags_degenerate_config(config: DecisionConfig) -> None:
    rng = np.random.default_rng(2)
    big, fraud = _near_zero_tail(rng)
    small = rng.uniform(1e-7, 5e-5, 80)
    hist = _history(_rows("a", big, fraud) + _rows("e", small, set(), protection_mode="ENHANCED"))
    fitted = F.fit_history(hist, config, models=MODELS, version="dc-0002")
    # simulate of the fitted configuration repeats the fit report (where the thresholds come from — fit_report)
    sim = F.simulate_report(hist, fitted)
    assert [s.model_dump() for s in sim.segments] == [s.model_dump() for s in fitted.fit_report.segments]
    # degenerate thresholds as in dc-0001 on real data: a coincidence and the tail
    bad = fitted.model_copy(deep=True)
    seg = next(s for s in bad.segments if s.name == "retail_enhanced")
    seg.thresholds = [t.model_copy(update={"min": m}) for t, m in zip(seg.thresholds, [0.62, 7e-6, 4e-6, 2e-6, 0.0])]
    seg2 = next(s for s in bad.segments if s.name == "retail_payment")
    seg2.thresholds = [t.model_copy(update={"min": m}) for t, m in zip(seg2.thresholds, [0.287242, 0.287242, 0.1, 0.05, 0.0])]
    rep = F.simulate_report(hist, bad)
    by = {s.segment: s for s in rep.segments}
    assert by["retail_enhanced"].threshold_source == "config" and by["retail_payment"].threshold_source == "config"
    assert by["sme_payment"].threshold_source == fitted.fit_report.segments[1].threshold_source
    w = rep.warnings
    assert any("retail_payment" in x and "HOLD, COOLING_OFF coincide" in x for x in w)
    assert any("retail_enhanced" in x and "COOLING_OFF threshold 7e-06 is below the lower bound" in x for x in w)
    assert any("retail_enhanced" in x and "80 payments and 0 FRAUD" in x for x in w)


# --- correction for unreported fraud: class HONEST = «no complaint» -----------------------------------


def _with_unreported(cfg: DecisionConfig, name: str, share: float, source: str | None = None) -> DecisionConfig:
    out = cfg.model_copy(deep=True)
    seg = next(s for s in out.segments if s.name == name)
    seg.budgets = seg.budgets.model_copy(update={"expected_unreported_fraud_share": share,
                                                 "expected_unreported_fraud_source": source})
    return out


def _no_complaint_mix(rng: np.random.Generator, n: int, p: float) -> tuple[list[F.HistoryRow], set[str]]:
    """«No complaint» = honest payments with low scores + a share p of unreported fraud with high scores
    (label HONEST) and a little reported FRAUD. → rows and ids of the unreported fraud."""
    s = rng.beta(2, 60, n)  # honest: scores ~0.03, tail up to ~0.15
    hidden = set(range(int(round(p * n))))
    for i in hidden:
        s[i] = rng.uniform(0.3, 0.95)
    reported = set(range(n, n + 40))
    s = np.concatenate([s, rng.uniform(0.4, 0.99, 40)])
    rows = _rows("u", s, reported)
    return rows, {f"u{i}" for i in hidden}


def test_zero_unreported_share_keeps_thresholds(config: DecisionConfig) -> None:
    rng = np.random.default_rng(7)
    rows, _ = _no_complaint_mix(rng, 8000, 0.01)
    hist = _history(rows)
    base = F.fit_history(hist, config, models=MODELS, version="dc-0002")
    zero = F.fit_history(hist, _with_unreported(config, "retail_payment", 0.0, "no data"), models=MODELS,
                         version="dc-0002")
    assert [s.thresholds for s in base.segments] == [s.thresholds for s in zero.segments]
    b = _fit(zero, "retail_payment").budget
    assert b is not None and b.expected_unreported_fraud_share == 0.0
    assert b.effective_challenge_or_above == b.challenge_or_above == 0.02
    assert b.effective_cooling_off_or_above == b.cooling_off_or_above == 0.01


def test_unreported_share_lowers_pause_by_budget_increase(config: DecisionConfig) -> None:
    """With expected_unreported_fraud_share = p the pause threshold drops by exactly p no-complaint payments:
    the pause covers unreported fraud, and stops no more honest payments than the original budget."""
    p = 0.00937
    rng = np.random.default_rng(11)
    rows, hidden = _no_complaint_mix(rng, 8000, p)
    hist = _history(rows)
    no_complaint = sorted((r.score for r in rows if r.label == "HONEST"), reverse=True)
    n = len(no_complaint)
    seg = next(s for s in config.segments if s.name == "retail_payment")
    b0 = seg.budgets.cooling_off_or_above

    base = F.fit_history(hist, config, models=MODELS, version="dc-0002")
    adj = F.fit_history(hist, _with_unreported(config, "retail_payment", p, "holdout estimate"),
                        models=MODELS, version="dc-0003")
    co0 = _mins(base, "retail_payment")[PA.COOLING_OFF]
    co1 = _mins(adj, "retail_payment")[PA.COOLING_OFF]
    # threshold = strictly above the (k+1)-th no-complaint score, k = floor(budget · n):
    # the budget grew by p → k by floor(p·n)
    assert co0 == pytest.approx(F._strictly_above(no_complaint[int(b0 * n)]))
    assert co1 == pytest.approx(F._strictly_above(no_complaint[int((b0 + p) * n + 1e-9)]))
    assert co1 < co0

    paused = {r.payment_id for r in rows if r.label == "HONEST" and r.score >= co1}
    assert hidden <= paused  # unreported fraud is paused
    honest = [r for r in rows if r.label == "HONEST" and r.payment_id not in hidden]
    honest_paused = sum(1 for r in honest if r.score >= co1)
    assert honest_paused <= b0 * n  # friction for honest payments stays within the original budget

    fit = _fit(adj, "retail_payment")
    assert fit.budget.cooling_off_or_above == b0 and fit.budget.expected_unreported_fraud_share == p
    assert fit.budget.effective_cooling_off_or_above == pytest.approx(b0 + p)
    assert fit.budget.expected_unreported_fraud_source == "holdout estimate"
    # «budget met» is checked against the effective budget: the share is above the original budget
    # but not above the effective one
    assert b0 < fit.cooling_off_or_above_share <= b0 + p
    assert "cooling_off_or_above" not in fit.unreachable_budgets
    # the same threshold under the original budget — exceeded
    sim = F.simulate_report(hist, _with_unreported(adj, "retail_payment", 0.0))
    s0 = next(s for s in sim.segments if s.segment == "retail_payment")
    assert "cooling_off_or_above" in s0.unreachable_budgets
    assert any("retail_payment" in w and "cooling_off_or_above exceeded" in w for w in sim.warnings)
    # simulate shows the original budget, the correction and the effective one
    s1 = next(s for s in F.simulate_report(hist, adj).segments if s.segment == "retail_payment")
    assert s1.budget == fit.budget and not s1.unreachable_budgets


def test_unreported_share_does_not_touch_hold(config: DecisionConfig) -> None:
    rng = np.random.default_rng(5)
    n = 6000
    s = rng.beta(1, 30, n)
    s[:60] = rng.uniform(0.4, 0.99, 60)
    rows = _rows("h", s, set(range(60)))
    hist = _history(rows)
    cfg = config.model_copy(deep=True)
    cfg.threshold_fit = ThresholdFitPolicy(min_hold_score=0.06)  # HOLD from capacity, not from the lower bound
    for seg in cfg.segments:
        seg.budgets = seg.budgets.model_copy(update={"hold_cases_per_day": 1})
    base = F.fit_history(hist, cfg, models=MODELS, version="dc-0002")
    adj = F.fit_history(hist, _with_unreported(cfg, "retail_payment", 0.02), models=MODELS, version="dc-0003")
    hb = next(lv for lv in _fit(base, "retail_payment").levels if lv.action == PA.HOLD)
    ha = next(lv for lv in _fit(adj, "retail_payment").levels if lv.action == PA.HOLD)
    assert hb.basis == "budget" and (ha.min, ha.budget_min) == (hb.min, hb.budget_min)
    assert _fit(adj, "retail_payment").budget.hold_cases_per_day == 1
    assert _mins(adj, "retail_payment")[PA.COOLING_OFF] < _mins(base, "retail_payment")[PA.COOLING_OFF]


def test_effective_budget_capped_and_old_config_reads_zero(config: DecisionConfig) -> None:
    from ti.contracts import Budgets
    b = Budgets(challenge_or_above=0.5, cooling_off_or_above=0.3, hold_cases_per_day=1,
                expected_unreported_fraud_share=0.8)
    assert b.effective_challenge_or_above == 1.0 and b.effective_cooling_off_or_above == 1.0
    with pytest.raises(ValidationError):
        Budgets(challenge_or_above=0.1, cooling_off_or_above=0.1, hold_cases_per_day=1,
                expected_unreported_fraud_share=1.5)
    # an old file without the correction (and without a report with budget) is read with share 0
    data = config.model_dump(mode="json")
    for seg in data["segments"]:
        seg["budgets"].pop("expected_unreported_fraud_share")
        seg["budgets"].pop("expected_unreported_fraud_source")
    old = DecisionConfig.model_validate(data)
    assert all(s.budgets.expected_unreported_fraud_share == 0.0 for s in old.segments)
    assert all(s.budgets.expected_unreported_fraud_source is None for s in old.segments)
    assert old.segments[0].budgets.effective_challenge_or_above == old.segments[0].budgets.challenge_or_above
