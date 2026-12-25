"""Replaying shared cards must give exactly what simulating each candidate gives."""

import pytest

from blackjack_sim import Candidate, ExperimentConfig, Rules, SessionSettings, run_experiment
from blackjack_sim.engine import game_rules
from blackjack_sim.simulation import replay
from blackjack_sim.simulation.config import SessionSettings as Settings
from blackjack_sim.simulation.replay import Tape, ignores_bet, share_groups
from blackjack_sim.simulation.session import run_session, session_rngs
from blackjack_sim.strategies import BET_STRATEGIES, BetStrategy, create_play
from blackjack_sim.strategies.play.basic import BasicStrategy

BETS = [{"type": key} for key in BET_STRATEGIES] + [
    {"type": "flat", "params": {"unit": 7.3, "units": 3}},
    {"type": "proportional", "params": {"fraction": 0.037}},
    {"type": "count_spread", "params": {"wong_out_below": 0}},
    {"type": "count_spread", "params": {"system": "ko", "max_units": 20}},
]

RULES = {
    "default": Rules(),
    "late surrender 6:5": Rules(surrender="late", blackjack_payout=1.2, num_decks=2),
    "no peek": Rules(dealer_peeks=False),
    "original bets only": Rules(dealer_peeks=False, no_peek_original_bets_only=True, resplit_aces=True),
    "csm": Rules(continuous_shuffle=True, num_decks=1),
    "early surrender, rescue": Rules(surrender="early", double_rescue=True, double_any_cards=True),
    "free bet": game_rules("free_bet"),
    "spanish 21": game_rules("spanish_21"),
    "switch": game_rules("switch"),
    "deep single deck": Rules(num_decks=1, penetration=1.0, charlie_cards=5),
}


def run_both(rules, play, bankroll, rounds=250, sessions=4, others=0, bets=BETS):
    cfg = ExperimentConfig(
        rules,
        SessionSettings(rounds=rounds, sessions=sessions, bankroll=bankroll, other_players=others, seed=11),
        [Candidate(str(i), play=play, bet=b) for i, b in enumerate(bets)],
    )
    return [run_experiment(cfg, share_cards=s, log_first_session=False) for s in (False, True)]


@pytest.mark.parametrize("rules", RULES.values(), ids=RULES)
@pytest.mark.parametrize("bankroll", [150, 1234.5, 1e6])
def test_replay_is_bit_identical(rules, bankroll):
    play = {"type": "basic", "params": {"deviations": True}}  # takes insurance too
    live, shared = run_both(rules, play, bankroll)
    for a, b in zip(live.candidates, shared.candidates):
        assert a.sessions == b.sessions, a.candidate.bet


@pytest.mark.parametrize("play", ["threshold", "mimic_dealer"])
def test_other_play_strategies_and_a_full_table(play):
    live, shared = run_both(Rules(penetration=0.95, num_decks=1), {"type": play}, 400, others=5)
    for a, b in zip(live.candidates, shared.candidates):
        assert a.sessions == b.sessions


def test_the_tape_is_actually_used(monkeypatch):
    settings = Settings(rounds=300, bankroll=1e6, seed=3)
    cand = Candidate("a")
    tape = Tape(Rules(), settings, cand, session_rngs(3, 0)[0])
    tape.round(299)
    monkeypatch.setattr(replay, "play_round", None)
    monkeypatch.setattr("blackjack_sim.simulation.session.play_round", None)
    assert run_session(Rules(), settings, cand, 0, tape=tape).hands == 300


def test_bet_strategies_see_the_same_hands_and_shoe():
    seen = []

    class Spy(BetStrategy):
        key = "spy"

        def bet(self, ctx):
            s = ctx.shoe
            seen.append((s.seen, s.seen_total, s.dealt, s.needs_shuffle, s.shuffles, s.decks_remaining,
                         ctx.bankroll, ctx.round_index))
            return 30

        def update(self, r):
            seen.append((r.seat, r.initial_bet, r.insurance_bet, r.insurance_net, r.net, r.wagered, r.won, r.lost,
                         [[getattr(h, n) for n in h.__slots__] for h in r.hands]))

    BET_STRATEGIES["spy"] = Spy
    try:
        settings = Settings(rounds=400, bankroll=900, seed=8)
        cand = Candidate("spy", play={"type": "basic", "params": {"deviations": True}}, bet={"type": "spy"})
        live = run_session(Rules(), settings, cand, 2)
        expected, seen[:] = list(seen), []
        tape = Tape(Rules(), settings, cand, session_rngs(8, 2)[0])
        assert run_session(Rules(), settings, cand, 2, tape=tape) == live
        assert seen == expected
    finally:
        del BET_STRATEGIES["spy"]


def test_side_bets_keep_a_candidate_out_of_the_shared_cards():
    side = Candidate("side", side_bets={"21+3": 5})
    assert share_groups([Candidate("a"), side, Candidate("b"), side]) == [[0, 2], [1], [3]]


def test_only_declared_strategies_share_cards():
    class Mine(BasicStrategy):
        """Might look at d.hand.bet, so it doesn't inherit the promise."""

    assert ignores_bet(create_play("basic"))
    assert not ignores_bet(Mine())
    assert not ignores_bet(create_play("sigmoid"))
    cands = [
        Candidate("a"), Candidate("b", play={"type": "sigmoid"}),
        Candidate("c", play={"type": "basic", "params": {"deviations": False}}),
        Candidate("d", play={"type": "basic", "params": {"deviations": True}}),
        Candidate("e", play={"type": "sigmoid"}),
    ]
    assert share_groups(cands) == [[0, 2], [1], [3], [4]]
    with pytest.raises(ValueError, match="ignores_bet"):
        Tape(Rules(), Settings(), cands[1], session_rngs(1, 0)[0])
