"""When basic strategy surrenders early or gives up a doubled hand.

Derived with ``scripts/derive_charts.py --mode surrender``. Early surrender is
right when the hand loses more than half a bet on average *before* the dealer
has checked for blackjack, so it covers more hands than late surrender.
"""

from __future__ import annotations

from ...engine import HandView

_VS_ACE = frozenset({5, 6, 7, 12, 13, 14, 15, 16, 17})
_PAIRS_VS_ACE = frozenset({3, 6, 7, 8})

# (decks: 1, 2 or 3+; dealer hits soft 17) -> (hard totals, pairs) against an Ace
EARLY_VS_ACE = {
    (1, False): (_VS_ACE, _PAIRS_VS_ACE | {2}),
    (1, True): (_VS_ACE | {8}, _PAIRS_VS_ACE | {2, 4}),
    (2, False): (_VS_ACE, _PAIRS_VS_ACE),
    (2, True): (_VS_ACE | {8}, _PAIRS_VS_ACE | {2}),
    (3, False): (_VS_ACE, _PAIRS_VS_ACE),
    (3, True): (_VS_ACE, _PAIRS_VS_ACE | {2}),
}
# Against a ten the soft 17 rule makes no difference.
EARLY_VS_TEN = {
    1: (frozenset({15, 16}), frozenset({7, 8})),
    2: (frozenset({14, 15, 16}), frozenset({7, 8})),
    3: (frozenset({14, 15, 16}), frozenset({7, 8})),
}


def surrender_early(hand: HandView, up: int, num_decks: int, h17: bool) -> bool:
    """``up`` is the dealer's upcard value: 1 (Ace) or 10."""
    if hand.is_soft:
        return False
    decks = min(num_decks, 3)
    totals, pairs = EARLY_VS_ACE[decks, h17] if up == 1 else EARLY_VS_TEN[decks]
    return hand.pair_value in pairs if hand.is_pair else hand.total in totals


def rescue_doubled(total: int, up: int, seventeen_vs_ace: bool) -> bool:
    """Give up the original bet after doubling: standing on ``total`` would lose
    more than half of the doubled bet. That is 16 or less against an 8 or
    better, plus 17 against an Ace if the dealer hits soft 17 (and always in
    Spanish 21)."""
    if up == 1:
        return total <= (17 if seventeen_vs_ace else 16)
    return up >= 8 and total <= 16
