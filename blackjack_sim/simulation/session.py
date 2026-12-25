"""Run one session: a single player with a bankroll sitting at a table."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..engine import HI_LO, Rules, SeatResult, Table, basic_strategy_key, format_cards, play_round
from ..strategies import BetContext, create_bet, create_play
from .config import Candidate, SessionSettings

if TYPE_CHECKING:
    from .replay import Tape

_EPS = 1e-9


@dataclass
class SessionResult:
    path: list[float]  # bankroll before round 1, then after every round
    hands: int = 0  # rounds the player actually had a bet in
    initial_bet_total: float = 0.0
    wagered_total: float = 0.0  # incl. doubles, splits and insurance
    net_sq_total: float = 0.0  # sum of squared per-round results (for volatility)
    max_bet: float = 0.0
    ruined: bool = False
    hit_target: bool = False
    hit_stop_loss: bool = False
    shuffles: int = 0
    side_bets: dict[str, list[float]] = field(default_factory=dict)
    """Per side bet: ``[rounds, wagered, net]``."""
    log: list[dict[str, Any]] | None = field(default=None, repr=False)

    @property
    def start(self) -> float:
        return self.path[0]

    @property
    def final(self) -> float:
        return self.path[-1]

    @property
    def net(self) -> float:
        return self.path[-1] - self.path[0]

    @property
    def side_net(self) -> float:
        return sum(net for _, _, net in self.side_bets.values())

    @property
    def main_net(self) -> float:
        """``net`` without the side bets: what the player's edge is about."""
        return self.net - self.side_net if self.side_bets else self.net

    @property
    def rounds(self) -> int:
        return len(self.path) - 1

    @property
    def max_drawdown(self) -> float:
        peak, worst = -math.inf, 0.0
        for v in self.path:
            peak = max(peak, v)
            worst = max(worst, peak - v)
        return worst


def session_rngs(seed: int, session_index: int) -> tuple[random.Random, random.Random]:
    """Independent RNG streams for the shoe and for the player's strategies.

    Every candidate gets the same shoe stream for the same session index, so
    candidates are compared on identical cards (common random numbers) as long
    as they draw the same number of cards.
    """
    return (
        random.Random(f"{seed}:{session_index}:shoe"),
        random.Random(f"{seed}:{session_index}:player"),
    )


def affordable_side_bets(side_bets: dict[str, float], left: float) -> dict[str, float]:
    """The side bets, in order, that ``left`` (after the main bet) pays for."""
    placed = {}
    for name, amount in side_bets.items():
        if 0 < amount <= left + _EPS:
            placed[name] = amount
            left -= amount
    return placed


def record_side_bets(res: SessionResult, seat: SeatResult) -> None:
    for side in seat.side_bets:
        totals = res.side_bets.setdefault(side.name, [0, 0.0, 0.0])
        totals[0] += 1
        totals[1] += side.bet
        totals[2] += side.net


def run_session(
    rules: Rules,
    settings: SessionSettings,
    candidate: Candidate,
    session_index: int = 0,
    record_log: bool = False,
    tape: Tape | None = None,
) -> SessionResult:
    """Play one session.

    ``tape`` (see :mod:`.replay`) supplies already simulated rounds of this same
    session. It makes the run faster and never changes the result. A session
    that records its hand log is always played live. A candidate with side bets
    must not get one: a tape holds the main game only.
    """
    shoe_rng, player_rng = session_rngs(settings.seed, session_index)
    others = settings.other_players
    suited = bool(candidate.side_bets)
    if record_log:
        tape = None
    table = Table(rules, 1 + others, shoe_rng, suited=suited) if tape is None else None
    play = create_play(candidate.play, player_rng)
    bet_strategy = create_bet(candidate.bet, player_rng)
    filler = create_play(basic_strategy_key(rules))
    policies = [play] + [filler] * others
    other_bets = [rules.table_min] * others
    other_funds = [math.inf] * others

    boxes = rules.hands_per_seat  # each gets the full bet
    min_bankroll = rules.table_min * boxes
    side_bets = None

    start = bankroll = float(settings.bankroll)
    res = SessionResult(path=[start], log=[] if record_log else None)

    for r in range(settings.rounds):
        if bankroll < min_bankroll - _EPS:
            res.ruined = True
            break
        if tape is None:
            shuffled = table.prepare_round()
            shoe_view = table.shoe_view
        else:
            recorded = tape.round(r)
            shuffled, shoe_view = recorded.shuffled, recorded.shoe_view
        ctx = BetContext(r, bankroll, start, rules, shoe_view)
        wanted = bet_strategy.bet(ctx)
        if wanted > 0:
            stake = min(max(wanted, rules.table_min), rules.table_max, bankroll / boxes)
        else:
            stake = 0.0
        if candidate.side_bets:
            left = bankroll - stake * boxes
            side_bets = [affordable_side_bets(candidate.side_bets, left)] + [None] * others
        tc = HI_LO.true_count(table.shoe) if record_log else 0.0

        if tape is not None and (stake <= 0 or bankroll < stake * recorded.need):
            table, tape = tape.resume(r), None  # the cards may differ from here on
        if tape is None:
            result = play_round(table, [stake] + other_bets, policies, [bankroll] + other_funds, side_bets)
            seat = result.seats[0]
        else:
            seat = recorded.seat(stake)
        res.shuffles += shuffled
        if seat is not None:
            round_net = seat.net + seat.side_net
            bankroll += round_net
            res.hands += 1
            res.initial_bet_total += seat.initial_bet
            res.wagered_total += seat.wagered
            res.net_sq_total += round_net * round_net
            if seat.side_bets:
                record_side_bets(res, seat)
            res.max_bet = max(res.max_bet, seat.initial_bet)
            bet_strategy.update(seat)
        res.path.append(bankroll)

        if record_log:
            res.log.append(_log_row(r + 1, shuffled, tc, stake, seat, result, bankroll))

        profit = bankroll - start
        if settings.win_target and profit >= settings.win_target - _EPS:
            res.hit_target = True
            break
        if settings.stop_loss and -profit >= settings.stop_loss - _EPS:
            res.hit_stop_loss = True
            break
    else:
        if bankroll < min_bankroll - _EPS:
            res.ruined = True

    return res


def _log_row(rnd, shuffled, tc, stake, seat, result, bankroll) -> dict[str, Any]:
    if seat is None:
        hands, outcomes, net = "(sat out)", "", 0.0
    else:
        hands = " | ".join(
            format_cards(h.cards, h.suits)
            + (" (D)" if h.doubled else "") + (" (free bet)" if h.free_bet else "")
            for h in seat.hands
        )
        outcomes = " | ".join(h.outcome.value for h in seat.hands)
        if seat.insurance_bet:
            outcomes += f" + insurance {seat.insurance_net:+g}"
        for side in seat.side_bets:
            outcomes += f" + {side.name} {side.outcome or 'lose'} {side.net:+g}"
        net = seat.net + seat.side_net
    return {
        "round": rnd,
        "shuffled": shuffled,
        "true_count": round(tc, 2),
        "bet": stake,
        "player": hands,
        "dealer": format_cards(result.dealer_cards, result.dealer_suits),
        "dealer_total": result.dealer_total,
        "outcome": outcomes,
        "net": net,
        "bankroll": bankroll,
    }
