"""Strategies get read-only views of the hand and shoe (issue #16)."""

import math
import random

import pytest

from blackjack_sim.engine import (
    HI_LO,
    Action,
    Decision,
    Hand,
    HandView,
    Rules,
    ShoeView,
    Table,
    play_round,
)
from blackjack_sim.simulation import Candidate, SessionSettings
from blackjack_sim.simulation.session import run_session
from blackjack_sim.strategies import BetContext, BetStrategy, PlayStrategy
from blackjack_sim.strategies.registry import BET_STRATEGIES, PLAY_STRATEGIES


def _decisions(seed=1, rounds=50):
    table = Table(Rules(), 1, random.Random(seed))
    seen = []

    def policy(d):
        seen.append(d)
        if d.kind == "insurance":
            return Action.NO_INSURANCE
        return Action.HIT if d.hand.total < 12 and Action.HIT in d.legal else Action.STAND

    for _ in range(rounds):
        play_round(table, [10], [policy])
    return table, seen


def test_decisions_carry_views_not_engine_objects():
    table, decisions = _decisions()
    assert decisions
    for d in decisions:
        assert type(d.hand) is HandView and type(d.shoe) is ShoeView
        assert d.rules is table.rules
        assert not hasattr(d, "table")
        assert not hasattr(d.shoe, "rng") and not hasattr(d.shoe, "draw")


def test_shoe_view_matches_the_shoe_and_cannot_change_it():
    table = Table(Rules(), 1, random.Random(2))
    for _ in range(5):
        play_round(table, [10], [lambda d: Action.STAND if d.kind == "play" else Action.NO_INSURANCE])
    shoe, view = table.shoe, table.shoe_view
    for name in ("seen_total", "unseen_cards", "decks_remaining", "num_decks", "total_cards",
                 "penetration", "dealt", "needs_shuffle", "shuffles", "burn_cards"):
        assert getattr(view, name) == getattr(shoe, name), name
    assert view.seen == tuple(shoe.seen)
    assert HI_LO.true_count(view) == HI_LO.true_count(shoe)
    with pytest.raises(TypeError):
        view.seen[5] += 1  # a tuple
    with pytest.raises(AttributeError):
        view.dealt = 0
    with pytest.raises(AttributeError):
        view.cards_left = 3  # no new attributes either
    assert view.seen == tuple(shoe.seen)


def test_hand_view_matches_the_hand_and_cannot_change_it():
    hand = Hand(bet=10)
    for c in (1, 6):
        hand.add(c)
    view = HandView(hand)
    for name in ("total", "is_soft", "hard", "is_pair", "is_blackjack", "is_split",
                 "split_depth", "from_split_aces", "bet", "doubled", "is_bust"):
        assert getattr(view, name) == getattr(hand, name), name
    assert view.cards == (1, 6) and view.total == 17 and view.is_soft
    with pytest.raises(AttributeError):
        view.bet = 1000
    with pytest.raises(AttributeError):
        view.cards.append(10)
    assert hand.cards == [1, 6] and repr(view) == repr(hand)


def test_decision_built_by_hand_wraps_plain_objects_and_accepts_the_old_form():
    table = Table(Rules(), 1, random.Random(0))
    hand = Hand(bet=10)
    hand.add(10)
    hand.add(2)
    legal = table.legal_actions(hand, 1, math.inf)
    new = Decision("play", 0, 0, hand, 1, 4, legal, table.rules, table.shoe)
    old = Decision("play", 0, 0, hand, 1, 4, legal, table)  # before #16
    for d in (new, old):
        assert type(d.hand) is HandView and type(d.shoe) is ShoeView
        assert d.rules is table.rules and d.hand.total == 12 and d.dealer_value == 4


def test_bet_strategies_get_a_shoe_view():
    got = []

    class Spy(BetStrategy):
        key = "__spy_bet__"

        def bet(self, ctx: BetContext) -> float:
            got.append(ctx.shoe)
            return 10

    class Meddler(PlayStrategy):
        key = "__meddler__"

        def play(self, d):
            with pytest.raises((AttributeError, TypeError)):
                d.hand.cards.append(10)
            return Action.STAND

    BET_STRATEGIES[Spy.key] = Spy
    PLAY_STRATEGIES[Meddler.key] = Meddler
    try:
        cand = Candidate("spy", play={"type": Meddler.key}, bet={"type": Spy.key})
        run_session(Rules(), SessionSettings(rounds=20, sessions=1, seed=1), cand, 0)
    finally:
        del BET_STRATEGIES[Spy.key], PLAY_STRATEGIES[Meddler.key]
    assert got and all(type(s) is ShoeView for s in got)
