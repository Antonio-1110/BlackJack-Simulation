"""Stand-alone analyses that are handy for sanity-checking the engine."""

from __future__ import annotations

import random
from functools import lru_cache

from ..engine import SIDE_BETS, Hand, Rules, Shoe
from ..engine.side_bets import resolve_paytable

DEALER_COLUMNS = ("17", "18", "19", "20", "21", "blackjack", "bust")


def dealer_outcomes(rules: Rules, trials: int = 100_000, seed: int = 0) -> dict[int, dict[str, float]]:
    """Probability of each dealer final result by upcard (1 = Ace .. 10).

    The dealer draws from a real shoe (reshuffled at the cut card) with the
    upcard removed, following the ``dealer_hits_soft_17`` rule. Blackjacks are
    reported separately, i.e. these are *unconditional* probabilities (not
    conditioned on the dealer having peeked).
    """
    rng = random.Random(seed)
    table: dict[int, dict[str, float]] = {}
    h17 = rules.dealer_hits_soft_17
    for up in range(1, 11):
        counts = dict.fromkeys(DEALER_COLUMNS, 0)
        shoe = Shoe(rules.num_decks, rules.penetration, rng, rules.burn_cards,
                    spanish=rules.spanish_deck)
        for _ in range(trials):
            if shoe.needs_shuffle:
                shoe.shuffle()
            hand = Hand()
            hand.add(up)
            hand.add(shoe.draw())
            if hand.total == 21:
                counts["blackjack"] += 1
                continue
            while hand.total < 17 or (h17 and hand.total == 17 and hand.is_soft):
                hand.add(shoe.draw())
            counts["bust" if hand.is_bust else str(hand.total)] += 1
        table[up] = {k: v / trials for k, v in counts.items()}
    return table


@lru_cache(maxsize=32)
def side_bet_odds(name: str, num_decks: int, spanish: bool = False) -> dict[str, float]:
    """Exact probability of each winning outcome of a side bet, from a full
    shoe: every combination of two player cards and an upcard is counted."""
    classify = SIDE_BETS[name]
    deck = [(rank, suit) for suit in range(4) for rank in range(1, 14) if not (spanish and rank == 10)]
    counts: dict[str, int] = {}
    for a in deck:
        for b in deck:
            ways_ab = num_decks * (num_decks - (a == b))
            if not ways_ab:
                continue
            for up in deck:
                outcome = classify((a[0], b[0]), (a[1], b[1]), *up)
                if outcome:
                    ways = ways_ab * (num_decks - (a == up) - (b == up))
                    counts[outcome] = counts.get(outcome, 0) + max(ways, 0)
    n = num_decks * len(deck)
    return {k: v / (n * (n - 1) * (n - 2)) for k, v in counts.items()}


def side_bet_edge(name: str, rules: Rules) -> float:
    """Exact expected return per unit of a side bet under ``rules``."""
    paytable = resolve_paytable(name, rules.side_bet_paytables.get(name))
    odds = side_bet_odds(name, rules.num_decks, rules.spanish_deck)
    return sum(p * (paytable[k] + 1) for k, p in odds.items() if k in paytable) - 1
