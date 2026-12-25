"""Side bets settled from the first cards: 21+3 and Perfect Pairs.

A side bet is placed before the deal and settled from the player's first two
cards and the dealer's upcard, whatever happens to the main hand. Each one is a
function that names the outcome (or returns ``None`` for a loss) plus paytables
that say what every outcome pays, to one.

To add a side bet, write its function, list its outcomes in ``PAYTABLES`` (the
first table is the default) and add it to ``SIDE_BETS``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .cards import RED_SUITS

Classifier = Callable[[Sequence[int], Sequence[int], int, int], "str | None"]


def classify_21_3(cards: Sequence[int], suits: Sequence[int], up: int, up_suit: int) -> str | None:
    """Three-card poker hand made of the player's two cards and the upcard."""
    a, b, c = sorted((cards[0], cards[1], up))
    flush = suits[0] == suits[1] == up_suit
    if a == c:
        return "suited_trips" if flush else "three_of_a_kind"
    if (a + 1 == b and b + 1 == c) or (a, b, c) == (1, 12, 13):  # the Ace is high or low
        return "straight_flush" if flush else "straight"
    return "flush" if flush else None


def classify_perfect_pairs(cards: Sequence[int], suits: Sequence[int], up: int, up_suit: int) -> str | None:
    """Pair in the player's first two cards (same rank: K-Q is not a pair)."""
    if cards[0] != cards[1]:
        return None
    if suits[0] == suits[1]:
        return "perfect_pair"
    same_colour = (suits[0] in RED_SUITS) == (suits[1] in RED_SUITS)
    return "coloured_pair" if same_colour else "mixed_pair"


SIDE_BETS: dict[str, Classifier] = {
    "21+3": classify_21_3,
    "perfect_pairs": classify_perfect_pairs,
}

PAYTABLES: dict[str, dict[str, dict[str, float]]] = {
    "21+3": {
        "9-1": {"suited_trips": 9, "straight_flush": 9, "three_of_a_kind": 9, "straight": 9, "flush": 9},
        "100-40-30-10-5": {
            "suited_trips": 100, "straight_flush": 40, "three_of_a_kind": 30, "straight": 10, "flush": 5,
        },
    },
    "perfect_pairs": {
        "25-12-6": {"perfect_pair": 25, "coloured_pair": 12, "mixed_pair": 6},
        "30-10-5": {"perfect_pair": 30, "coloured_pair": 10, "mixed_pair": 5},
    },
}


@dataclass(frozen=True, slots=True)
class SideBetResult:
    name: str
    bet: float
    outcome: str | None  # None = lost
    net: float


def resolve_paytable(name: str, paytable: str | dict[str, Any] | None = None) -> dict[str, float]:
    """The payouts for side bet ``name``: a named table, a custom dict (outcomes
    left out lose), or the default when ``paytable`` is None."""
    if name not in SIDE_BETS:
        raise ValueError(f"unknown side bet {name!r}; available: {list(SIDE_BETS)}")
    tables = PAYTABLES[name]
    if paytable is None:
        return next(iter(tables.values()))
    if isinstance(paytable, str):
        if paytable not in tables:
            raise ValueError(f"unknown {name} paytable {paytable!r}; available: {list(tables)}")
        return tables[paytable]
    outcomes = next(iter(tables.values()))
    if not isinstance(paytable, dict) or not paytable or set(paytable) - set(outcomes):
        raise ValueError(f"a {name} paytable maps some of {list(outcomes)} to payouts")
    if not all(isinstance(p, (int, float)) and p >= 0 for p in paytable.values()):
        raise ValueError(f"{name} payouts must be numbers >= 0")
    return paytable


def validate_side_bets(side_bets: dict[str, float]) -> None:
    for name, amount in side_bets.items():
        resolve_paytable(name)
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount < float("inf"):
            raise ValueError(f"side bet {name!r} needs an amount >= 0, got {amount!r}")


def settle_side_bet(
    name: str,
    bet: float,
    paytable: dict[str, float],
    cards: Sequence[int],
    suits: Sequence[int],
    up: int,
    up_suit: int,
) -> SideBetResult:
    outcome = SIDE_BETS[name](cards, suits, up, up_suit)
    if outcome not in paytable:
        return SideBetResult(name, bet, None, -bet)
    return SideBetResult(name, bet, outcome, bet * paytable[outcome])
