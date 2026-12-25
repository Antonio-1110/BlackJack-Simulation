"""Index plays for every counting system, and the counts behind them."""

import math
import random
import sys
from pathlib import Path

import pytest

from blackjack_sim.engine import SYSTEMS, Action, Decision, Hand, Rules, Shoe, Table
from blackjack_sim.optimal import full_shoe, insurance_count, shoe_at_count
from blackjack_sim.strategies import create_play
from blackjack_sim.strategies.play.indices import INDICES, PAIR_PLAYS, PLAYS, SURRENDERS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from compute_indices import compute  # noqa: E402

LATE = Rules(surrender="late")
LATE_H17 = Rules(surrender="late", dealer_hits_soft_17=True)
H, S, R = Action.HIT, Action.STAND, Action.SURRENDER


def decide(cards, up, true_count, rules=LATE, system="hi_lo", kind="play"):
    """Ask the strategy with the system's count pinned to ``true_count``."""
    strategy = create_play({"type": "basic", "params": {"deviations": True, "system": system}})
    strategy._count = lambda shoe: true_count
    table = Table(rules, 1, random.Random(0))
    hand = Hand(10)
    for c in cards:
        hand.add(c)
    if kind == "insurance":
        legal = (Action.INSURANCE, Action.NO_INSURANCE)
    else:
        legal = table.legal_actions(hand, 1, math.inf)
    return strategy(Decision(kind, 0, 0, hand, 1, up, legal, table))


@pytest.mark.parametrize("cards,up,tc,rules,expected", [
    ((10, 4), 10, 3, LATE, R), ((10, 4), 10, 2.9, LATE, H),
    ((10, 5), 10, 0, LATE, R), ((10, 5), 10, -0.1, LATE, H),
    ((10, 5), 9, 2, LATE, R), ((10, 5), 9, 1.9, LATE, H),
    ((10, 5), 1, 1, LATE, R), ((10, 5), 1, 0.9, LATE, H),
    ((10, 5), 1, -1, LATE_H17, R), ((10, 5), 1, -1.1, LATE_H17, H),
    ((10, 6), 10, -5, LATE, R),  # always surrendered, whatever the count
    ((10, 5), 10, 4, Rules(), S), ((10, 5), 10, 3.9, Rules(), H),  # no surrender: stand on +4
    ((5, 5, 5), 10, 5, LATE, S),  # three cards can't surrender
])
def test_fab_4(cards, up, tc, rules, expected):
    assert decide(cards, up, tc, rules) is expected


def test_every_system_has_every_index():
    assert set(INDICES) == {(name, h17) for name in SYSTEMS for h17 in (False, True)}
    for indices in INDICES.values():
        assert set(indices.plays) == set(PLAYS)
        assert set(indices.surrenders) == set(SURRENDERS)
        assert set(indices.pairs) == set(PAIR_PLAYS)


@pytest.mark.parametrize("system", SYSTEMS)
def test_index_plays_follow_the_chosen_system(system):
    index = INDICES[system, False].plays[16, 9]
    assert decide((10, 6), 9, index, Rules(), system) is S
    assert decide((10, 6), 9, index - 0.1, Rules(), system) is H
    insurance = INDICES[system, False].insurance
    assert decide((10, 9), 1, insurance, system=system, kind="insurance") is Action.INSURANCE
    assert decide((10, 9), 1, insurance - 0.1, system=system, kind="insurance") is Action.NO_INSURANCE


@pytest.mark.parametrize("system", SYSTEMS)
def test_stored_indices_match_the_calculator(system):
    """A sample; ``scripts/compute_indices.py`` recomputes them all."""
    assert INDICES[system, False].insurance == round(insurance_count(SYSTEMS[system], 6))
    for table, cell in (("plays", (15, 10)), ("plays", (16, 9)), ("surrenders", (15, 10))):
        stored = getattr(INDICES[system, False], table)[cell]
        assert stored == round(compute((system, False, table, cell)))


def test_unbalanced_count_is_centred():
    shoe = Shoe(6, 0.75, random.Random(3))
    # Half of every value seen: a neutral shoe, though KO's running count is +12.
    shoe.seen = [n // 2 for n in full_shoe(6)]
    shoe.seen_total = sum(shoe.seen)
    ko = SYSTEMS["ko"]
    assert ko.running_count(shoe) == 12
    assert ko.balanced_true_count(shoe) == pytest.approx(0)
    hi_lo = SYSTEMS["hi_lo"]
    shoe.seen[5] += 6
    shoe.seen_total += 6
    assert hi_lo.balanced_true_count(shoe) == hi_lo.true_count(shoe) == pytest.approx(6 / (150 / 52))


@pytest.mark.parametrize("system", SYSTEMS)
def test_shoe_at_count_has_that_count(system):
    count = SYSTEMS[system]
    unseen = shoe_at_count(count, 3, 6, 156)
    assert sum(unseen) == pytest.approx(156)
    shoe = Shoe(6, 0.75, random.Random(0))
    shoe.seen = [total - left for total, left in zip(full_shoe(6), unseen)]
    shoe.seen_total = sum(shoe.seen)
    assert count.balanced_true_count(shoe) == pytest.approx(3)
