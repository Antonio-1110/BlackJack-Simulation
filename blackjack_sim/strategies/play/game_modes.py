"""Basic strategy for the other games: Free Bet, Spanish 21 and Switch.

The charts are for six decks and come from ``scripts/derive_charts.py``; rerun it
to check or extend them. They use the codes of :mod:`.basic`: ``D`` double (else
hit), ``Ds`` double (else stand), ``Rh`` / ``Rs`` / ``Rp`` surrender (else hit /
stand / split), and ``-`` in the pair chart for "play it as a total".

A digit is the number of cards from which to hit instead. Spanish 21 pays extra
for a 21 with five or more cards, so ``S5`` stands with up to four cards and
hits with five or more; ``D3`` doubles two cards and hits three or more.
"""

from __future__ import annotations

from ...engine import Action, Decision, HandView
from ..base import PlayStrategy
from ..registry import register_play
from .basic import _parse, _resolve
from .surrender import rescue_doubled, surrender_early

ChartTable = dict[int, list[str]]


def _parse_values(text: str) -> dict[str, list[int]]:
    rows = (line.split(":") for line in text.strip().splitlines())
    return {label.strip(): [int(v) for v in cells.split()] for label, cells in rows}


# Dealer upcard columns: 2 3 4 5 6 7 8 9 T A

# --- Free Bet Blackjack -----------------------------------------------------
# Every free double and free split is worth taking.
FREE_BET_PAIR = _parse(
    """
     A: P  P  P  P  P  P  P  P  P  P
     T: -  -  -  -  -  -  -  -  -  -
     9: P  P  P  P  P  P  P  P  P  P
     8: P  P  P  P  P  P  P  P  P  P
     7: P  P  P  P  P  P  P  P  P  P
     6: P  P  P  P  P  P  P  P  P  P
     5: -  -  -  -  -  -  -  -  -  -
     4: P  P  P  P  P  P  P  P  P  P
     3: P  P  P  P  P  P  P  P  P  P
     2: P  P  P  P  P  P  P  P  P  P
    """
)

FREE_BET_H17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: D  D  D  D  D  D  D  D  D  D
    10: D  D  D  D  D  D  D  D  D  D
    11: D  D  D  D  D  D  D  D  D  D
    12: H  H  H  S  S  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: S  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  Rh Rh
    16: S  S  S  S  S  H  H  Rh Rh Rh
    17: S  S  S  S  S  S  S  S  S  Rs
    """
)

FREE_BET_H17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  D  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: S  S  S  Ds Ds S  S  H  H  H
    19: S  S  S  S  S  S  S  S  S  S
    20: S  S  S  S  S  S  S  S  S  S
    """
)

FREE_BET_S17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: D  D  D  D  D  D  D  D  D  D
    10: D  D  D  D  D  D  D  D  D  D
    11: D  D  D  D  D  D  D  D  D  D
    12: H  H  H  H  H  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: H  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  Rh H
    16: S  S  S  S  S  H  H  Rh Rh Rh
    17: S  S  S  S  S  S  S  S  S  Rs
    """
)

FREE_BET_S17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  H  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: S  S  S  Ds Ds S  S  H  H  H
    19: S  S  S  S  S  S  S  S  S  S
    20: S  S  S  S  S  S  S  S  S  S
    """
)

# Hands from a free split: the player has nothing to lose on them, so a push is
# as bad as a loss and they are played for the win.
FREE_HAND_H17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: D  D  D  D  D  D  D  D  D  D
    10: D  D  D  D  D  D  D  D  D  D
    11: D  D  D  D  D  D  D  D  D  D
    12: H  H  H  S  S  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: H  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  H  H
    16: S  S  S  S  S  H  H  H  H  H
    17: S  S  S  S  S  H  H  H  S  H
    """
)

FREE_HAND_H17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  D  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: H  H  D  D  D  S  H  H  H  H
    19: S  S  S  Ds Ds S  S  S  S  S
    20: S  S  S  S  Ds S  S  S  S  S
    """
)

FREE_HAND_S17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: D  D  D  D  D  D  D  D  D  D
    10: D  D  D  D  D  D  D  D  D  D
    11: D  D  D  D  D  D  D  D  D  D
    12: H  H  H  S  S  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: H  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  H  H
    16: S  S  S  S  S  H  H  H  H  H
    17: S  S  S  S  S  H  H  H  S  H
    """
)

FREE_HAND_S17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  D  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: H  S  Ds Ds Ds S  H  H  H  H
    19: S  S  S  Ds Ds S  S  S  S  S
    20: S  S  S  S  Ds S  S  S  S  S
    """
)

# --- Spanish 21 --------------------------------------------------------------
SPANISH_H17_HARD = _parse(
    """
     5: H  H  H  H  H  H  H  H  H  H
     6: H  H  H  H  H  H  H  H  H  H
     7: H  H  H  H  H  H  H  H  H  H
     8: H  H  H  H  H  H  H  H  H  H
     9: H  H  H  H  D3 H  H  H  H  H
    10: D5 D5 D6 D6 D6 D4 D3 H  H  H
    11: D4 D5 D5 D5 D5 D4 D4 D3 D3 D3
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  S4 S5 S5 H  H  H  H  H
    15: S4 S5 S5 S6 S6 H  H  H  H  H
    16: S5 S6 S6 S  S  H  H  H  H  Rh
    17: S  S  S  S  S  S  S6 S6 S6 Rh
    """
)

SPANISH_H17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  D3 H  H  H  H  H
    16: H  H  H  D3 D4 H  H  H  H  H
    17: H  H  D3 D4 D5 H  H  H  H  H
    18: S4 S4 Ds4 Ds5 Ds6 S6 S4 H  H  H
    19: S  S  S  S  S  S  S  S  S6 S6
    20: S  S  S  S  S  S  S  S  S  S
    """
)

SPANISH_H17_PAIR = _parse(
    """
     A: P  P  P  P  P  P  P  P  P  P
     T: -  -  -  -  -  -  -  -  -  -
     9: -  P  P  P  P  -  P  P  -  -
     8: P  P  P  P  P  P  P  P  P  -
     7: P  P  P  P  P  P  -  -  -  -
     6: -  -  P  P  P  -  -  -  -  -
     5: -  -  -  -  -  -  -  -  -  -
     4: -  -  -  -  -  -  -  -  -  -
     3: P  P  P  P  P  P  P  -  -  -
     2: P  P  P  P  P  P  P  -  -  -
    """
)

SPANISH_S17_HARD = _parse(
    """
     5: H  H  H  H  H  H  H  H  H  H
     6: H  H  H  H  H  H  H  H  H  H
     7: H  H  H  H  H  H  H  H  H  H
     8: H  H  H  H  H  H  H  H  H  H
     9: H  H  H  H  D3 H  H  H  H  H
    10: D4 D5 D6 D6 D6 D4 D3 H  H  H
    11: D4 D5 D5 D5 D5 D4 D4 D3 D3 D3
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  S4 S5 S4 H  H  H  H  H
    15: S4 S4 S5 S6 S6 H  H  H  H  H
    16: S5 S6 S6 S  S6 H  H  H  H  H
    17: S  S  S  S  S  S  S6 S6 S6 Rh
    """
)

SPANISH_S17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  D3 D4 H  H  H  H  H
    17: H  H  D3 D4 D5 H  H  H  H  H
    18: S4 S4 Ds4 Ds5 Ds5 S6 S4 H  H  H
    19: S  S  S  S  S  S  S  S  S6 S6
    20: S  S  S  S  S  S  S  S  S  S
    """
)

SPANISH_S17_PAIR = _parse(
    """
     A: P  P  P  P  P  P  P  P  P  P
     T: -  -  -  -  -  -  -  -  -  -
     9: -  P  P  P  P  -  P  P  -  -
     8: P  P  P  P  P  P  P  P  P  P
     7: P  P  P  P  P  P  -  -  -  -
     6: -  -  P  P  P  -  -  -  -  -
     5: -  -  -  -  -  -  -  -  -  -
     4: -  -  -  -  -  -  -  -  -  -
     3: P  P  P  P  P  P  P  -  -  -
     2: P  P  P  P  P  P  P  -  -  -
    """
)

# (6, 8) and (7, 8) hit against these upcards although the chart stands: a 7 or 6
# makes a 6-7-8. Keyed by (dealer hits soft 17, low card, high card).
SPANISH_678_HITS = {
    (True, 6, 8): (4,),
    (False, 6, 8): (4, 5, 6),
    (True, 7, 8): (2, 3),
    (False, 7, 8): (2, 3),
}

# --- Blackjack Switch --------------------------------------------------------
SWITCH_H17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: H  H  H  D  D  H  H  H  H  H
    10: D  D  D  D  D  D  D  H  H  H
    11: D  D  D  D  D  D  D  D  H  H
    12: H  H  H  S  S  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: S  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  Rh Rh
    16: S  S  S  S  S  H  H  Rh Rh Rh
    17: S  S  S  S  S  S  S  S  S  Rs
    """
)

SWITCH_H17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  D  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: S  S  S  Ds Ds S  S  H  H  H
    19: S  S  S  S  S  S  S  S  S  S
    20: S  S  S  S  S  S  S  S  S  S
    """
)

SWITCH_H17_PAIR = _parse(
    """
     A: P  P  P  P  P  P  P  P  P  P
     T: -  -  -  -  -  -  -  -  -  -
     9: -  -  P  P  P  -  P  P  -  -
     8: P  P  P  P  P  P  P  Rp -  -
     7: -  P  P  P  P  P  -  -  -  -
     6: -  -  P  P  P  -  -  -  -  -
     5: -  -  -  -  -  -  -  -  -  -
     4: -  -  -  -  -  -  -  -  -  -
     3: -  -  -  P  P  P  -  -  -  -
     2: -  -  -  P  P  P  -  -  -  -
    """
)

SWITCH_S17_HARD = _parse(
    """
     8: H  H  H  H  H  H  H  H  H  H
     9: H  H  H  D  D  H  H  H  H  H
    10: D  D  D  D  D  D  D  H  H  H
    11: D  D  D  D  D  D  D  D  H  H
    12: H  H  H  H  H  H  H  H  H  H
    13: H  S  S  S  S  H  H  H  H  H
    14: H  S  S  S  S  H  H  H  H  H
    15: S  S  S  S  S  H  H  H  Rh H
    16: S  S  S  S  S  H  H  Rh Rh Rh
    17: S  S  S  S  S  S  S  S  S  Rs
    """
)

SWITCH_S17_SOFT = _parse(
    """
    12: H  H  H  H  H  H  H  H  H  H
    13: H  H  H  H  H  H  H  H  H  H
    14: H  H  H  H  H  H  H  H  H  H
    15: H  H  H  H  H  H  H  H  H  H
    16: H  H  H  H  H  H  H  H  H  H
    17: H  H  H  D  D  H  H  H  H  H
    18: S  S  S  Ds Ds S  S  H  H  H
    19: S  S  S  S  S  S  S  S  S  S
    20: S  S  S  S  S  S  S  S  S  S
    """
)

SWITCH_S17_PAIR = _parse(
    """
     A: P  P  P  P  P  P  P  P  P  P
     T: -  -  -  -  -  -  -  -  -  -
     9: -  -  P  P  P  -  P  P  -  -
     8: P  P  P  P  P  P  P  Rp -  P
     7: -  P  P  P  P  P  -  -  -  -
     6: -  -  P  P  P  -  -  -  -  -
     5: -  -  -  -  -  -  -  -  -  -
     4: -  -  -  -  -  -  -  -  -  -
     3: -  -  -  P  P  P  -  -  -  -
     2: -  -  -  P  P  P  -  -  -  -
    """
)

# What a two-card hand is worth when played well, in % of the bet: h = hard
# total, s = soft total, p = pair (p1 = Aces).
SWITCH_VALUES = _parse_values(
    """
    h5:  -27  -19  -15  -11   -7  -16  -22  -30  -35  -35
    h6:  -28  -20  -16  -12   -8  -19  -25  -33  -37  -37
    h7:  -26  -17  -13   -9   -5  -12  -26  -33  -36  -39
    h8:  -17   -9   -5   -1    2    4  -10  -25  -29  -31
    h9:   -7    1    4    8   14   13    6  -10  -20  -17
    h10:    6   22   28   34   40   27   17    7   -2   -1
    h11:   17   33   39   44   49   34   23   11    7    6
    h12:  -36  -30  -28  -25  -21  -25  -31  -37  -41  -41
    h13:  -40  -34  -30  -25  -21  -30  -36  -41  -45  -45
    h14:  -44  -34  -30  -25  -21  -35  -40  -45  -49  -49
    h15:  -44  -34  -30  -25  -21  -40  -44  -50  -53  -53
    h16:  -44  -34  -30  -25  -21  -43  -48  -53  -56  -56
    h17:  -31  -22  -18  -14  -10  -17  -45  -48  -48  -57
    h18:   -4    4    7   10   13   33    4  -24  -23  -28
    h19:   23   30   32   34   36   55   53   23    1   14
    s13:   -9   -2    1    4    8    7    1   -7  -14  -14
    s14:  -12   -4   -1    2    6    3   -3  -11  -17  -17
    s15:  -15   -7   -3    0    4   -1   -7  -15  -21  -21
    s16:  -17   -9   -5   -2    2   -5  -11  -19  -25  -24
    s17:  -15   -7   -3    1    8    0  -12  -19  -24  -26
    s18:   -4    4    8   12   18   34    5  -14  -19  -20
    s19:   23   30   32   35   36   55   54   23    1   14
    s20:   48   55   56   58   59   71   73   70   50   55
    s21:   73   79   79   80   80   86   87   88   91   85
    p1:   18   33   39   44   50   34   24   12    7    1
    p2:  -25  -17  -14   -8    2  -11  -19  -27  -32  -33
    p3:  -28  -20  -16  -11   -1  -17  -25  -33  -37  -37
    p4:  -17   -9   -5   -1    2    4  -10  -25  -29  -30
    p5:    6   23   29   35   41   28   17    7   -2   -1
    p6:  -36  -30  -26  -16   -6  -25  -31  -38  -41  -41
    p7:  -44  -28  -19  -10   -1  -19  -40  -46  -50  -50
    p8:  -30  -10   -2    6   14   17  -16  -51  -56  -56
    p9:   -4    4   10   17   24   34   12  -19  -23  -27
    p10:   48   55   56   58   59   71   73   70   50   55
    """
)


class _ChartStrategy(PlayStrategy):
    """Plays a hard, a soft and a pair chart, one set per soft 17 rule."""

    def charts(self, d: Decision) -> tuple[ChartTable, ChartTable, ChartTable]:
        raise NotImplementedError

    def play(self, d: Decision) -> Action:
        hand, legal = d.hand, d.legal
        hard, soft, pair = self.charts(d)
        column = _column(d.dealer_value)
        if Action.SPLIT in legal:
            code = pair[hand.pair_value][column]
            if code == "P":
                return Action.SPLIT
            if code == "Rp":
                return Action.SURRENDER if Action.SURRENDER in legal else Action.SPLIT
        total = hand.total
        if total > (20 if hand.is_soft else 17):
            return Action.STAND
        code = soft[total][column] if hand.is_soft else hard[max(total, min(hard))][column]
        if code[-1].isdigit():
            code = "H" if len(hand.cards) >= int(code[-1]) else code[:-1]
        return _resolve(code, legal)

    def take_early_surrender(self, d: Decision) -> bool:
        return surrender_early(d.hand, d.dealer_value, d.rules.num_decks, d.rules.dealer_hits_soft_17)

    def rescue_double(self, d: Decision) -> bool:
        if d.hand.free_bet:
            return False  # half the bet is the casino's: standing costs no more
        return rescue_doubled(
            d.hand.total, d.dealer_value, d.rules.dealer_hits_soft_17 or d.rules.spanish_deck
        )


@register_play
class FreeBetStrategy(_ChartStrategy):
    key = "free_bet_basic"
    label = "Free Bet basic strategy"
    description = (
        "Basic strategy for Free Bet Blackjack: takes every free double and free split, "
        "and plays hands from a free split more aggressively."
    )

    def charts(self, d: Decision) -> tuple[ChartTable, ChartTable, ChartTable]:
        h17 = d.rules.dealer_hits_soft_17
        if d.hand.free_bet:
            if h17:
                return FREE_HAND_H17_HARD, FREE_HAND_H17_SOFT, FREE_BET_PAIR
            return FREE_HAND_S17_HARD, FREE_HAND_S17_SOFT, FREE_BET_PAIR
        if h17:
            return FREE_BET_H17_HARD, FREE_BET_H17_SOFT, FREE_BET_PAIR
        return FREE_BET_S17_HARD, FREE_BET_S17_SOFT, FREE_BET_PAIR


@register_play
class Spanish21Strategy(_ChartStrategy):
    key = "spanish_21_basic"
    label = "Spanish 21 basic strategy"
    description = (
        "Basic strategy for Spanish 21: hits more because the tens are gone, and draws to "
        "multi-card and 6-7-8 bonuses when they are worth it."
    )

    def charts(self, d: Decision) -> tuple[ChartTable, ChartTable, ChartTable]:
        if d.rules.dealer_hits_soft_17:
            return SPANISH_H17_HARD, SPANISH_H17_SOFT, SPANISH_H17_PAIR
        return SPANISH_S17_HARD, SPANISH_S17_SOFT, SPANISH_S17_PAIR

    def play(self, d: Decision) -> Action:
        cards = d.hand.cards
        if d.rules.bonus_21 and len(cards) == 2:
            key = (d.rules.dealer_hits_soft_17, min(cards), max(cards))
            if d.dealer_value in SPANISH_678_HITS.get(key, ()):
                return Action.HIT
        return super().play(d)


@register_play
class SwitchStrategy(_ChartStrategy):
    key = "switch_basic"
    label = "Blackjack Switch basic strategy"
    description = (
        "Basic strategy for Blackjack Switch: swaps the second cards when the two new hands "
        "are worth more together, then plays each hand by the Switch chart."
    )

    def charts(self, d: Decision) -> tuple[ChartTable, ChartTable, ChartTable]:
        if d.rules.dealer_hits_soft_17:
            return SWITCH_H17_HARD, SWITCH_H17_SOFT, SWITCH_H17_PAIR
        return SWITCH_S17_HARD, SWITCH_S17_SOFT, SWITCH_S17_PAIR

    def switch_cards(self, d: Decision) -> bool:
        (a, b), (x, y) = d.hand.cards, d.other_hand.cards
        up = d.dealer_value
        keep = _dealt_value(d.hand, up) + _dealt_value(d.other_hand, up)
        return two_card_value(a, y, up) + two_card_value(x, b, up) > keep


def two_card_value(a: int, b: int, up: int) -> int:
    """Worth of a two-card Switch hand that is not a natural, in % of the bet."""
    a, b = min(a, 10), min(b, 10)
    if a == b:
        row = f"p{a}"
    elif 1 in (a, b):
        row = f"s{a + b + 10}"
    else:
        row = f"h{a + b}"
    return SWITCH_VALUES[row][_column(up)]


def _dealt_value(hand: HandView, up: int) -> int:
    # A natural is a certain win here: the dealer has already checked.
    return 100 if hand.is_blackjack else two_card_value(*hand.cards, up)


def _column(up: int) -> int:
    return 9 if up == 1 else up - 2
