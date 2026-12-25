"""Risk of ruin, counting metrics and Kelly ramps."""

import math
import random

import pytest

from blackjack_sim import Candidate, ExperimentConfig, Rules, SessionSettings, run_experiment
from blackjack_sim.__main__ import main
from blackjack_sim.engine import game_rules
from blackjack_sim.simulation.experiment import SUMMARY_COLUMNS
from blackjack_sim.simulation.risk import (
    RISK_KEYS,
    CountBin,
    CountProfile,
    counting_metrics,
    kelly_ramp,
    profile_counts,
    ramp_outlook,
    risk_of_ruin,
    session_risk,
)
from blackjack_sim.simulation.session import SessionResult
from blackjack_sim.strategies import create_bet
from blackjack_sim.strategies.betting.ramp import bet_at, format_ramp, parse_ramp


def test_risk_of_ruin_known_values():
    # A full Kelly bettor: ev * bankroll / variance = 1, so e^-2 = 13.5%.
    assert risk_of_ruin(1, 10, 100) == pytest.approx(math.exp(-2))
    assert risk_of_ruin(-0.1, 10, 100) == 1.0
    assert risk_of_ruin(0, 10, 100) == 1.0
    # Without drift the reflection principle gives 2 * P(end below the barrier).
    assert risk_of_ruin(0, 1, 10, 100) == pytest.approx(math.erfc(1 / math.sqrt(2)))
    # A long horizon approaches the never-ending answer from below.
    assert risk_of_ruin(1, 10, 100, 1e7) == pytest.approx(math.exp(-2))
    assert risk_of_ruin(1, 10, 100, 50) < risk_of_ruin(1, 10, 100, 500) < math.exp(-2)


def test_risk_of_ruin_edge_cases():
    assert risk_of_ruin(1, 10, 0) == 1.0
    assert risk_of_ruin(1, 10, 100, 0) == 0.0
    assert risk_of_ruin(-1, 0, 100, 99) == 0.0 and risk_of_ruin(-1, 0, 100, 100) == 1.0
    assert risk_of_ruin(1, 0, 100) == 0.0
    # exp() of the reflected term alone would overflow here.
    assert risk_of_ruin(-5, 1, 1e6, 1000) == 0.0
    assert risk_of_ruin(-5, 1, 1000, 1000) == pytest.approx(1.0)


def test_finite_risk_of_ruin_matches_a_random_walk():
    rng = random.Random(1)
    ev, sd, bankroll, rounds, trials = -0.02, 1.0, 15, 200, 4000
    p_up = (1 + ev) / 2
    ruined = 0
    for _ in range(trials):
        x = bankroll
        for _ in range(rounds):
            x += 1 if rng.random() < p_up else -1
            if x <= 0:
                ruined += 1
                break
    se = math.sqrt(0.35 * 0.65 / trials)
    assert risk_of_ruin(ev, sd, bankroll, rounds) == pytest.approx(ruined / trials, abs=4 * se)


def test_counting_metrics():
    m = counting_metrics(2.0, 100.0)
    assert m == pytest.approx({"di": 20, "score": 400, "n0": 2500})
    # SCORE's definition: profit per 100 rounds of a Kelly bettor with $10,000.
    scale = 10_000 * 2.0 / 100.0**2
    assert m["score"] == pytest.approx(100 * 2.0 * scale)
    assert counting_metrics(-1, 50) == {"di": -20, "score": None, "n0": None}
    assert counting_metrics(1, 0) == {"di": None, "score": None, "n0": None}


def test_session_risk_counts_rounds_sat_out():
    s = SessionResult(path=[100, 110, 110, 105, 105], hands=2, net_sq_total=125.0)
    ev, sd = 5 / 4, math.sqrt(125 / 4 - (5 / 4) ** 2)
    out = session_risk([s])
    assert set(out) == set(RISK_KEYS)
    assert out["di"] == pytest.approx(1000 * ev / sd)
    assert out["di_ci_low"] is None  # one session has no spread
    assert out["ror_analytic"] == pytest.approx(risk_of_ruin(ev, sd, 100, 4))
    assert session_risk([SessionResult(path=[100])]) == dict.fromkeys(RISK_KEYS)


def test_summary_reports_the_metrics_and_they_match_monte_carlo():
    cfg = ExperimentConfig(
        Rules(), SessionSettings(rounds=1000, sessions=300, bankroll=1000, seed=4),
        [Candidate("flat50", bet={"type": "flat", "params": {"unit": 50}})],
    )
    s = run_experiment(cfg, workers=None, log_first_session=False).candidates[0].summary
    assert set(RISK_KEYS) <= set(s) and set(s) <= set(SUMMARY_COLUMNS)
    assert 0.3 < s["prob_ruin"] < 0.9
    assert s["ror_analytic"] == pytest.approx(s["prob_ruin"], abs=0.1)
    assert s["di_ci_low"] < s["di"] < s["di_ci_high"]


# ------------------------------------------------------------------- ramps
def linear_profile(n=1_000_000):
    """An edge of exactly 0.5% per count, variance 1.25, zero at count 0."""
    bins = []
    for c in range(-4, 5):
        ev = 0.005 * c
        bins.append(CountBin(c, n, n * ev, n * (1.25 + ev**2)))
    return CountProfile("hi_lo", bins)


def test_kelly_ramp_is_bankroll_times_edge_over_variance():
    p = linear_profile()
    assert p.slope == pytest.approx(0.005)
    ramp = kelly_ramp(p, 10_000, min_bet=10, max_bet=130, chip=1)
    assert ramp == {-4: 10, -3: 10, -2: 10, -1: 10, 0: 10, 1: 40, 2: 80, 3: 120, 4: 130}
    half = kelly_ramp(p, 10_000, 0.5, min_bet=10, max_bet=1000, chip=25, sit_out=True)
    assert half == {-4: 0, -3: 0, -2: 0, -1: 0, 0: 0, 1: 10, 2: 25, 3: 50, 4: 75}
    for bad in ({"bankroll": 0}, {"fraction": 0}, {"chip": 0}, {"min_bet": 50, "max_bet": 20}):
        with pytest.raises(ValueError):
            kelly_ramp(p, **{"bankroll": 1000, **bad})


def test_rare_counts_follow_the_line_and_common_ones_the_data():
    bins = linear_profile().bins + [CountBin(8, 10, -10.0, 10.0)]
    p = CountProfile("hi_lo", bins)
    assert p.edge(p.bins[-1]) == pytest.approx(0.04, abs=0.002)  # not the measured -100%
    common = CountBin(2, 100_000_000, 1_500_000.0, 1.25e8)
    assert p.edge(common) == pytest.approx(0.015, abs=1e-4)


def test_full_kelly_with_no_limits_has_the_textbook_risk():
    p = linear_profile()
    ramp = kelly_ramp(p, 1e6, min_bet=0.001, max_bet=1e9, chip=0.001, sit_out=True)
    o = ramp_outlook(p, ramp, 1e6, rounds=1000)
    assert o["ror_forever"] == pytest.approx(math.exp(-2), rel=0.01)
    assert o["ror"] < o["ror_forever"]
    assert o["rounds_played_pct"] == pytest.approx(100 * 4 / 9)
    assert o["score"] == pytest.approx(o["di"] ** 2)
    # Any other scale of the same ramp has the same SCORE, by definition.
    double = ramp_outlook(p, {c: 2 * b for c, b in ramp.items()}, 1e6)
    assert double["score"] == pytest.approx(o["score"], rel=1e-3)


def test_profile_does_not_depend_on_workers():
    args = dict(rules=Rules(num_decks=2), rounds=6_000, chunk_rounds=2_000, seed=9)
    one, two = profile_counts(workers=1, **args), profile_counts(workers=2, **args)
    assert one.bins == two.bins and one.rounds == 6_000
    assert profile_counts(system="ko", **args).bins != one.bins


def test_outlook_agrees_with_simulating_the_ramp():
    rules = Rules()
    ramp = {-1: 10, 1: 30, 2: 60, 3: 90}
    o = ramp_outlook(profile_counts(rules, rounds=150_000, workers=None), ramp, 1e6)
    bet = {"type": "count_table", "params": {"bets": format_ramp(ramp)}}
    cfg = ExperimentConfig(rules, SessionSettings(rounds=1000, sessions=150, bankroll=1e6),
                           [Candidate("ramp", bet=bet)])
    s = run_experiment(cfg, workers=None, log_first_session=False).candidates[0].summary
    assert s["avg_bet"] == pytest.approx(o["avg_bet"], rel=0.05)
    assert s["sd_per_hand"] == pytest.approx(o["sd_per_round"], rel=0.05)
    assert abs(s["ev_per_hand"] - o["ev_per_round"]) < 4 * math.hypot(s["ev_per_hand_se"], o["ev_se"])


def test_switch_bets_twice_per_round():
    profile = profile_counts(game_rules("switch"), "switch_basic", rounds=2000)
    outlook = ramp_outlook(profile, {0: 10.0}, 10_000)
    assert outlook["avg_bet"] == pytest.approx(20)  # the initial bet a session reports
    assert outlook["edge_pct"] == pytest.approx(100 * outlook["ev_per_round"] / 20)


def test_ramp_text_and_lookup():
    ramp = {-1: 0.0, 2: 33.3, 0: 10.0}
    assert parse_ramp(format_ramp(ramp)) == ramp
    ordered = parse_ramp(format_ramp(ramp))
    assert [bet_at(ordered, c) for c in (-9, -1, 0, 1, 2, 50)] == [0, 0, 10, 10, 33.3, 33.3]
    for bad in ("", "1", "x:5", "1:-5", "1:5, 1:6", "1:nan"):
        with pytest.raises(ValueError, match="bets"):
            create_bet({"type": "count_table", "params": {"bets": bad}})


def test_ramp_text_skips_repeated_bets():
    assert format_ramp({-2: 10, -1: 10, 0: 10.0, 1: 12.5, 2: 12.5, 3: 10}) == "-2:10, 1:12.5, 3:10"


def test_kelly_command(tmp_path, capsys):
    path = tmp_path / "c.json"
    ExperimentConfig(session=SessionSettings(rounds=50, sessions=3)).save(path)
    args = ["kelly", str(path), "--rounds", "3000", "--workers", "1", "--sit-out"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "simulated" in out and '"type": "count_table"' in out
    assert main([*args, "--no-check"]) == 0
    assert "simulated  " not in capsys.readouterr().out
    assert main([*args, "--candidate", "nobody"]) == 2
