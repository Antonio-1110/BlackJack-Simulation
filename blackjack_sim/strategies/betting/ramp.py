"""Bet a fixed amount for each count: the form in which counters memorise a bet
ramp, and what :func:`blackjack_sim.simulation.risk.kelly_ramp` produces."""

from __future__ import annotations

import math

from ...engine import SYSTEMS, CountSystem, ShoeView, get_system
from ..base import BetContext, BetStrategy, Param
from ..registry import register_bet


def whole_count(system: CountSystem, shoe: ShoeView) -> int:
    """The count to bet on, rounded down: the true count, or the running count
    for an unbalanced system such as KO."""
    return math.floor(system.true_count(shoe) if system.balanced else system.running_count(shoe))


def parse_ramp(text: str) -> dict[int, float]:
    """``"0:10, 1:25, 2:50"`` -> ``{0: 10.0, 1: 25.0, 2: 50.0}``, sorted by count."""
    ramp: dict[int, float] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        try:
            count, bet = part.split(":")
            key, value = int(count), float(bet)
        except ValueError:
            raise ValueError(f"bets: cannot parse {part.strip()!r}, expected count:bet such as 2:50") from None
        if key in ramp:
            raise ValueError(f"bets: count {key} is listed twice")
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"bets: the bet at count {key} must be 0 or more")
        ramp[key] = value
    if not ramp:
        raise ValueError("bets: need at least one count:bet pair")
    return dict(sorted(ramp.items()))


def format_ramp(ramp: dict[int, float]) -> str:
    """The text :func:`parse_ramp` reads. Counts that bet the same as the count
    before them are left out, since the lower entry already covers them."""
    parts, last = [], None
    for count, bet in sorted(ramp.items()):
        if bet != last:
            parts.append(f"{count}:{int(bet) if bet == int(bet) else repr(bet)}")
        last = bet
    return ", ".join(parts)


@register_bet
class CountTable(BetStrategy):
    key = "count_table"
    label = "Bet table by count"
    description = (
        "Bet the amount listed for the current count (rounded down). Counts between two entries use the "
        "lower one, counts below the first entry use the first. A bet of 0 sits the round out."
    )
    params = (
        Param("bets", str, "0:10, 1:20, 2:40, 3:60, 4:80", "count:bet pairs, in money, separated by commas."),
        Param("system", str, "hi_lo", "Counting system.", choices=tuple(SYSTEMS)),
    )

    def validate(self) -> None:
        self._system = get_system(self.system)
        self._ramp = parse_ramp(self.bets)

    def bet(self, ctx: BetContext) -> float:
        return bet_at(self._ramp, whole_count(self._system, ctx.shoe))


def bet_at(ramp: dict[int, float], count: int) -> float:
    """The bet for ``count`` from a ramp sorted by count."""
    chosen = None
    for start, bet in ramp.items():
        if chosen is None or start <= count:
            chosen = bet
        else:
            break
    return chosen
