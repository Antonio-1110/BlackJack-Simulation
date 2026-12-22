"""Run one session with several candidates sitting at the same table.

Normally every candidate plays alone (:func:`.session.run_session`) and only
shares the shoe *seed* with the others. Here they share the shoe itself: they
face the same dealer hands, see each other's cards, and use up the shoe
together.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from ..engine import HI_LO, Rules, Table, play_round
from ..strategies import BetContext, create_bet, create_play
from ..strategies.play.basic import BasicStrategy
from .config import Candidate, SessionSettings
from .session import _EPS, SessionResult, _log_row, session_rngs


def run_shared_session(
    rules: Rules,
    settings: SessionSettings,
    candidates: Sequence[Candidate],
    session_index: int = 0,
    record_log: bool = False,
) -> list[SessionResult]:
    """One session with ``candidates[i]`` in seat ``i``, then
    ``settings.other_players`` filler seats. Returns one result per candidate.

    A candidate who goes broke, or hits the win target or stop loss, leaves:
    the seat stays empty and the others play on. With a single candidate the
    result is identical to :func:`.session.run_session`.
    """
    settings.check_seats(len(candidates))
    n, others = len(candidates), settings.other_players
    shoe_rng, first_rng = session_rngs(settings.seed, session_index)
    # Each seat draws its own random numbers, so two copies of a strategy that
    # uses randomness don't make the same choices.
    rngs = [first_rng] + [
        random.Random(f"{settings.seed}:{session_index}:player:{i}") for i in range(1, n)
    ]
    table = Table(rules, n + others, shoe_rng)
    plays = [create_play(c.play, rng) for c, rng in zip(candidates, rngs)]
    bet_strategies = [create_bet(c.bet, rng) for c, rng in zip(candidates, rngs)]
    policies = plays + [BasicStrategy()] * others

    start = float(settings.bankroll)
    results = [SessionResult(path=[start], log=[] if record_log else None) for _ in candidates]
    bankrolls = [start] * n + [math.inf] * others
    seated = list(range(n))

    for r in range(settings.rounds):
        for i in seated:
            results[i].ruined = bankrolls[i] < rules.table_min - _EPS
        seated = [i for i in seated if not results[i].ruined]
        if not seated:
            break

        shuffled = table.prepare_round()
        bets = [0.0] * n + [rules.table_min] * others
        for i in seated:
            ctx = BetContext(r, bankrolls[i], start, rules, table.shoe_view)
            wanted = bet_strategies[i].bet(ctx)
            if wanted > 0:
                bets[i] = min(max(wanted, rules.table_min), rules.table_max, bankrolls[i])
        tc = HI_LO.true_count(table.shoe) if record_log else 0.0

        result = play_round(table, bets, policies, bankrolls)
        staying = []
        for i in seated:
            res, seat = results[i], result.seats[i]
            res.shuffles += shuffled
            if seat is not None:
                bankrolls[i] += seat.net
                res.hands += 1
                res.initial_bet_total += seat.initial_bet
                res.wagered_total += seat.wagered
                res.net_sq_total += seat.net * seat.net
                res.max_bet = max(res.max_bet, seat.initial_bet)
                bet_strategies[i].update(seat)
            res.path.append(bankrolls[i])
            if record_log:
                res.log.append(_log_row(r + 1, shuffled, tc, bets[i], seat, result, bankrolls[i]))

            profit = bankrolls[i] - start
            if settings.win_target and profit >= settings.win_target - _EPS:
                res.hit_target = True
            elif settings.stop_loss and -profit >= settings.stop_loss - _EPS:
                res.hit_stop_loss = True
            else:
                staying.append(i)
        seated = staying

    for i in seated:
        results[i].ruined = bankrolls[i] < rules.table_min - _EPS
    return results
