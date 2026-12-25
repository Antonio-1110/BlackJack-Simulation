"""Replay one simulated card sequence under many bet strategies.

When a play strategy ignores the size of the bet, the cards of a session don't
depend on the bets either, and each round's result is the bet times a fixed
number. Candidates that share such a play strategy (say, eight progressions on
basic strategy) can therefore share one simulation: a :class:`Tape` plays the
session once with a bet of 1 and unlimited money, and
:func:`~.session.run_session` reads the rounds back at each candidate's stakes.

The results are identical, bit for bit, to simulating every candidate on its
own. Two things break the "same cards" assumption, and both make the session
leave the tape and continue live from that round:

* the player sits a round out (no cards are dealt to them), or
* the bankroll may be too small for a double, split or insurance bet.

Pure Python, like the rest of the hot loop.
"""

from __future__ import annotations

import pickle
import random
from typing import Any

from ..engine import Hand, Rules, SeatResult, ShoeView, Table, basic_strategy_key, play_round
from ..engine.cards import Shoe
from ..strategies import create_play
from ..strategies.base import PlayStrategy
from .config import Candidate, SessionSettings

CHECKPOINT_ROUNDS = 100
"""Least number of rounds between two saved shoes (a trade between memory and
the rounds to play again when a session leaves the tape)."""

# Shoe state a bet strategy can't see, so round snapshots leave it out.
_HIDDEN_LISTS = ("_cards", "_in_play", "_in_play_seen", "_suits", "_in_play_suits")


def ignores_bet(play: PlayStrategy) -> bool:
    """Whether ``play``'s own class declares ``ignores_bet = True``. The flag is
    not inherited: a subclass may well look at the bet."""
    return vars(type(play)).get("ignores_bet") is True


def share_groups(candidates: list[Candidate]) -> list[list[int]]:
    """Indices of the candidates, grouped by shared card sequence. A candidate
    whose play strategy may depend on the bet, or who places side bets (they
    don't scale with the main bet), is a group of its own."""
    groups: dict[Any, list[int]] = {}
    for i, cand in enumerate(candidates):
        play = create_play(cand.play)
        key = (type(play), tuple(sorted(play.config().items()))) if ignores_bet(play) and not cand.side_bets else i
        groups.setdefault(key, []).append(i)
    return list(groups.values())


class ReplayedSeat(SeatResult):
    """A recorded seat scaled to a bet. ``hands`` is built on first use, since
    few bet strategies look at it."""

    __slots__ = ("_bet", "_unit_hands", "_built")

    def __init__(self, unit: SeatResult, bet: float, net: float, insurance_net: float) -> None:
        self.seat = unit.seat
        self.initial_bet = bet * unit.initial_bet  # two bets in Blackjack Switch
        self.insurance_bet = bet * unit.insurance_bet
        self.insurance_net = insurance_net
        self.net = net
        self.wagered = bet * unit.wagered
        self.side_bets, self.side_net = (), 0.0
        self._bet = bet
        self._unit_hands = unit.hands
        self._built: list[Hand] | None = None

    @property
    def hands(self) -> list[Hand]:
        if self._built is None:
            self._built = [_scaled_hand(h, self._bet) for h in self._unit_hands]
        return self._built


def _scaled_hand(hand: Hand, bet: float) -> Hand:
    out = Hand.__new__(Hand)
    for name in Hand.__slots__:
        setattr(out, name, getattr(hand, name))
    out.cards = list(hand.cards)
    out.suits = hand.suits[:]
    out.bet = bet * hand.bet
    out.free_bet = bet * hand.free_bet
    out.net = bet * hand.net
    return out


class TapeRound:
    """One recorded round: what the bet strategy saw before it, and the seat's
    result for a bet of 1."""

    __slots__ = ("shuffled", "shoe_view", "unit", "nets", "need")

    def __init__(self, shuffled: bool, shoe_view: ShoeView, unit: SeatResult) -> None:
        self.shuffled = shuffled
        self.shoe_view = shoe_view
        self.unit = unit
        self.nets = [h.net for h in unit.hands]
        # Enough money, in bets, for every option that came up: what was
        # committed by the end plus one more hand. The margin covers rounding.
        self.need = (unit.wagered + max(h.bet for h in unit.hands)) * (1 + 1e-6)

    def seat(self, bet: float) -> SeatResult:
        # Scale each hand, then add in the engine's order, so the total is the
        # same float the engine would have produced.
        net = 0
        for x in self.nets:
            net += bet * x
        insurance_net = bet * self.unit.insurance_net
        return ReplayedSeat(self.unit, bet, net + insurance_net, insurance_net)


class Tape:
    """A session's rounds, recorded as they are first asked for."""

    def __init__(
        self, rules: Rules, settings: SessionSettings, candidate: Candidate, shoe_rng: random.Random
    ) -> None:
        play = create_play(candidate.play)
        if not ignores_bet(play):
            raise ValueError(f"play strategy {play.key!r} does not declare ignores_bet")
        others = settings.other_players
        self._bets = [1.0] + [rules.table_min] * others
        self._policies = [play] + [create_play(basic_strategy_key(rules))] * others
        self._table = Table(rules, 1 + others, shoe_rng)
        self._rounds: list[TapeRound] = []
        self._checkpoints: list[tuple[int, bytes]] = []
        self._seen_lists = [
            k for k, v in vars(self._table.shoe).items() if type(v) is list and k not in _HIDDEN_LISTS
        ]

    def round(self, index: int) -> TapeRound:
        while len(self._rounds) <= index:
            self._record()
        return self._rounds[index]

    def _record(self) -> None:
        table, n = self._table, len(self._rounds)
        shuffled = table.prepare_round()
        if not n or (shuffled and n - self._checkpoints[-1][0] >= CHECKPOINT_ROUNDS):
            self._checkpoints.append((n, pickle.dumps(table.shoe, pickle.HIGHEST_PROTOCOL)))
        view = self._snapshot(table.shoe)
        result = play_round(table, self._bets, self._policies)
        self._rounds.append(TapeRound(shuffled, view, result.seats[0]))

    def _snapshot(self, shoe: Shoe) -> ShoeView:
        copy = Shoe.__new__(Shoe)
        state = copy.__dict__
        state.update(shoe.__dict__)
        for name in _HIDDEN_LISTS:
            state[name] = ()
        for name in self._seen_lists:
            state[name] = state[name][:]
        return ShoeView(copy)

    def resume(self, index: int) -> Table:
        """A live table as it stood just before round ``index`` was dealt."""
        start, saved = next(c for c in reversed(self._checkpoints) if c[0] <= index)
        shoe = pickle.loads(saved)
        table = Table(self._table.rules, self._table.num_seats, random.Random(0))
        table.shoe, table.shoe_view, table.rng = shoe, ShoeView(shoe), shoe.rng
        table._prepared, table._shuffled = True, self._rounds[start].shuffled
        for _ in range(start, index):
            play_round(table, self._bets, self._policies)
        table.prepare_round()
        return table
