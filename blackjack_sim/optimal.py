"""Work out the best play from the rules and the shoe, without simulating.

This is a combinatorial analysis: for a player hand and a dealer upcard it
adds up every way the rest of the round can go, weighted by its exact
probability in the finite shoe, and returns the expected value (EV) of each
action. It only needs :class:`~.engine.Rules`, so rule sets no printed chart
covers get a correct baseline.

    from blackjack_sim import Rules
    from blackjack_sim.optimal import Calculator, optimal_chart

    calc = Calculator(Rules(num_decks=6))
    calc.action_evs((10, 6), 10)          # {Action.STAND: -0.54, ...}
    calc.edge()                           # player's edge with perfect play
    print(optimal_chart(calc.rules))      # the total-dependent chart

What is exact and what is not:

* Hit, stand, double, surrender, and splitting without resplits are exact for
  a shoe the player knows only from their own cards and the upcard. The burn
  card changes nothing, because nobody sees it.
* Resplits use the exact chance of drawing another pair card, but value every
  split hand as if only the first pair had left the shoe.
* The edge is for the first round after a shuffle. Rounds dealt deeper from a
  shoe behind a cut card come out up to about 0.02% worse at 6 decks (more
  with fewer decks), whoever plays them.

Pure Python on purpose, so it also runs in the browser Strategy Lab.

**Units.** With a peeking dealer, decisions only happen when the dealer has no
blackjack. Internally every value is ``E[payoff x (dealer has no blackjack)]``
rather than a conditional expectation: the draws then use plain shoe
probabilities, and actions still compare correctly because they share the same
factor. ``action_evs`` divides the factor out again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import fields
from functools import cache, lru_cache
from itertools import combinations_with_replacement
from math import factorial

from .engine import Action, CountSystem, Rules
from .engine.cards import card_value

Cards = tuple[int, ...]  # card values 1 (Ace) .. 10, sorted
Policy = Callable[[Cards, int, tuple[Action, ...], bool], Action]
"""``policy(cards, upcard, legal, is_split) -> action``, for ``Calculator``."""

UPCARDS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 1)  # the usual chart order
_VALUES = range(1, 11)
_COPIES = 16  # more of one value than a dealer hand can hold without busting
_BUST, _BLACKJACK = 5, 6  # dealer outcomes; 0..4 are totals 17..21


# Rules that don't change how to play, and the ones the calculator models. Any
# other rule must keep its default: a wrong answer would be worse than none.
_IRRELEVANT = (
    "penetration", "burn_cards", "continuous_shuffle", "table_min", "table_max", "side_bet_paytables",
)
_MODELLED = (
    "num_decks", "dealer_hits_soft_17", "dealer_peeks", "no_peek_original_bets_only",
    "blackjack_payout", "insurance", "double_on", "double_after_split", "max_split_hands",
    "resplit_aces", "hit_split_aces", "surrender", "charlie_cards",
)


def _check_modelled(rules: Rules) -> None:
    unknown = [
        f.name for f in fields(rules)
        if f.name not in _IRRELEVANT + _MODELLED and getattr(rules, f.name) != f.default
    ]
    if rules.surrender not in ("none", "late"):
        unknown.append(f"surrender={rules.surrender!r}")
    if unknown:
        raise ValueError(f"The optimal-strategy calculator doesn't model: {', '.join(unknown)}")


def full_shoe(num_decks: int) -> tuple[float, ...]:
    """Cards of each value in a fresh shoe; index 1 = Ace .. 10, index 0 unused."""
    return (0,) + (4 * num_decks,) * 9 + (16 * num_decks,)


def _total(cards: Sequence[int]) -> tuple[int, bool]:
    hard = sum(cards)
    return (hard + 10, True) if hard <= 11 and 1 in cards else (hard, False)


_Level = tuple[
    tuple[tuple[int, int], ...],  # (parent's index in the level above, factor) per node
    tuple[tuple[int, tuple[tuple[int, int], ...]], ...],  # outcome -> (node index, orders)
]


@cache
def _dealer_tree(up: int, h17: bool) -> tuple[_Level, ...]:
    """Every set of cards the dealer can draw to ``up`` without busting.

    The probability of drawing a set of cards doesn't depend on their order, so
    each set is visited once, weighted by the number of orders the dealer could
    draw it in. The sets form a prefix tree, stored one level (number of cards)
    at a time. A node's *factor* ``16 * value + n`` says that it takes the
    ``n``-th copy (from 0) of that value. Busts are left out, because their
    chance is whatever remains.
    """
    final: dict[Cards, tuple[int, int]] = {}
    layer: dict[Cards, int] = {(): 1}
    while layer:
        following: dict[Cards, int] = {}
        for drawn, orders in layer.items():
            for v in _VALUES:
                cards = tuple(sorted((*drawn, v)))
                following[cards] = following.get(cards, 0) + orders
        layer = {}
        for cards, orders in following.items():
            total, soft = _total((up, *cards))
            if total < 17 or (h17 and soft and total == 17):
                layer[cards] = orders
            elif total == 21 and len(cards) == 1:
                final[cards] = (_BLACKJACK, orders)
            elif total <= 21:
                final[cards] = (total - 17, orders)

    prefixes = sorted({c[:i] for c in final for i in range(1, len(c) + 1)})
    levels: list[_Level] = []
    above = {(): 0}
    for depth in range(1, max(map(len, prefixes)) + 1):
        nodes = [c for c in prefixes if len(c) == depth]
        finals: dict[int, list[tuple[int, int]]] = {}
        for i, c in enumerate(nodes):
            if c in final:
                outcome, orders = final[c]
                finals.setdefault(outcome, []).append((i, orders))
        levels.append((
            tuple((above[c[:-1]], _COPIES * c[-1] + c.count(c[-1]) - 1) for c in nodes),
            tuple((outcome, tuple(items)) for outcome, items in finals.items()),
        ))
        above = {c: i for i, c in enumerate(nodes)}
    return tuple(levels)


class Calculator:
    """Expected values for one rule set and one shoe.

    ``shoe`` is the number of cards of each value before the round (index 1 =
    Ace .. 10); fractions are fine, and the default is a fresh shoe. With a
    ``policy`` the calculator values that way of playing instead of the best
    one, which gives the exact cost of a chart.
    """

    def __init__(
        self,
        rules: Rules | None = None,
        shoe: Sequence[float] | None = None,
        policy: Policy | None = None,
    ) -> None:
        self.rules = rules or Rules()
        _check_modelled(self.rules)
        self.shoe = tuple(shoe) if shoe is not None else full_shoe(self.rules.num_decks)
        if len(self.shoe) != 11:
            raise ValueError("shoe needs 11 entries: index 0 unused, 1 = Ace .. 10")
        self.policy = policy
        # A dealer blackjack takes doubles and splits too. Otherwise it costs
        # one bet whatever the player did, so it can't affect a decision.
        self._bj_takes_all = not (self.rules.dealer_peeks or self.rules.no_peek_original_bets_only)
        self._dealer_cache: dict[tuple, tuple[float, ...]] = {}
        self._best_cache: dict[tuple, float] = {}
        self._split_cache: dict[tuple[int, int], float] = {}

    # ---------------------------------------------------------------- public
    def action_evs(self, cards: Sequence[int], up: int, split: bool = False) -> dict[Action, float]:
        """EV of each allowed action per unit bet, playing on optimally. As at
        the table, it assumes the dealer has already checked for blackjack if
        the rules say they do. ``split`` marks a hand made by splitting a pair
        of ``cards[0]``; splitting it again is not among the actions then."""
        pair = card_value(cards[0]) if split else None
        hand, up = self._clean(cards, up)
        shoe = self._without(hand if pair is None else (*hand, pair), up)
        values = self._action_values(hand, up, shoe, pair)
        if self._bj_takes_all:
            return values
        bj = self._p_blackjack(shoe, up)
        if not self.rules.dealer_peeks:  # original bets only: the blackjack costs one bet
            return {a: v - bj for a, v in values.items()}
        if bj >= 1:
            raise ValueError("the dealer is certain to have blackjack")
        return {a: v / (1 - bj) for a, v in values.items()}

    def best_action(self, cards: Sequence[int], up: int) -> Action:
        evs = self.action_evs(cards, up)
        return max(evs, key=evs.__getitem__)

    def insurance_ev(self, cards: Sequence[int]) -> float:
        """EV of insurance per unit staked on it, given the player's cards."""
        shoe = self._without(self._clean(cards, 1)[0], 1)
        return 3 * shoe[10] / sum(shoe) - 1

    def dealer_probabilities(self, up: int, seen: Sequence[int] = ()) -> dict[str, float]:
        """Chance of each dealer result, before any check for blackjack."""
        hand, up = self._clean(seen, up)
        probs = self._dealer(self._without(hand, up), up)
        return dict(zip(("17", "18", "19", "20", "21", "bust", "blackjack"), probs))

    def edge(self) -> float:
        """Player's expected profit per unit of initial bet (negative = house edge)."""
        total = 0.0
        cards_left = sum(self.shoe)
        for up in UPCARDS:
            for hand in combinations_with_replacement(_VALUES, 2):
                p, shoe, left = 1.0, list(self.shoe), cards_left
                for v in (up, *hand):
                    p *= max(shoe[v], 0) / left
                    shoe[v] -= 1
                    left -= 1
                if p <= 0:
                    continue
                if hand[0] != hand[1]:
                    p *= 2
                total += p * self._round_value(hand, up, tuple(shoe))
        return total

    # ------------------------------------------------------------- the round
    def _round_value(self, hand: Cards, up: int, shoe: tuple[float, ...]) -> float:
        bj = self._p_blackjack(shoe, up)
        if hand == (1, 10):
            value = self.rules.blackjack_payout * (1 - bj)
        else:
            value = self._best(hand, up, shoe, None) - (0.0 if self._bj_takes_all else bj)
        if up == 1 and self.rules.insurance and self.policy is None:
            value += max(0.0, 0.5 * (3 * bj - 1))
        return value

    def _best(self, hand: Cards, up: int, shoe: tuple[float, ...], pair: int | None) -> float:
        """Value of playing ``hand`` on. ``pair`` is the split card, if any."""
        key = (hand, up, pair)
        value = self._best_cache.get(key)
        if value is None:
            value = self._best_cache[key] = self._best_uncached(hand, up, shoe, pair)
        return value

    def _best_uncached(self, hand: Cards, up: int, shoe: tuple[float, ...], pair: int | None) -> float:
        total, soft = _total(hand)
        if total > 21:
            return -self._loss(shoe, up)
        charlie = self.rules.charlie_cards
        if total == 21 or (charlie and len(hand) >= charlie):
            return self._stand(hand, up, shoe)
        if pair == 1 and not self.rules.hit_split_aces:
            return self._stand(hand, up, shoe)
        if self.policy is not None:
            legal = self._legal(hand, pair)
            action = self.policy(hand, up, legal, pair is not None)
            if action not in legal:
                raise ValueError(f"policy chose illegal {action} (legal: {legal})")
            return self._value(action, hand, up, shoe, pair)
        if not charlie and len(hand) > 2:
            # Shortcuts for the common case: a hit that can't hurt, or a made
            # hand no real shoe makes worth hitting.
            if total <= 11 or (soft and total <= 16):
                return self._hit(hand, up, shoe, pair)
            if total >= (19 if soft else 17):
                return self._stand(hand, up, shoe)
        return max(self._action_values(hand, up, shoe, pair).values())

    def _legal(self, hand: Cards, pair: int | None) -> tuple[Action, ...]:
        """Like ``Table.legal_actions`` with unlimited funds. Resplits are
        handled in ``_split``, so a split hand never lists SPLIT here."""
        actions = [Action.STAND, Action.HIT]
        if len(hand) == 2:
            r = self.rules
            if r.can_double_total(*_total(hand)) and (pair is None or r.double_after_split):
                actions.append(Action.DOUBLE)
            if pair is None:
                if hand[0] == hand[1] and r.max_split_hands > 1:
                    actions.append(Action.SPLIT)
                if r.surrender != "none":
                    actions.append(Action.SURRENDER)
        return tuple(actions)

    def _action_values(
        self, hand: Cards, up: int, shoe: tuple[float, ...], pair: int | None
    ) -> dict[Action, float]:
        return {a: self._value(a, hand, up, shoe, pair) for a in self._legal(hand, pair)}

    def _value(
        self, action: Action, hand: Cards, up: int, shoe: tuple[float, ...], pair: int | None
    ) -> float:
        if action is Action.STAND:
            return self._stand(hand, up, shoe)
        if action is Action.HIT:
            return self._hit(hand, up, shoe, pair)
        if action is Action.DOUBLE:
            return self._double(hand, up, shoe)
        if action is Action.SPLIT:
            return self._split(hand[0], up, shoe)
        bj = self._p_blackjack(shoe, up)
        return -0.5 * (1 - bj) - (bj if self._bj_takes_all else 0.0)

    # --------------------------------------------------------------- actions
    def _stand(self, hand: Cards, up: int, shoe: tuple[float, ...]) -> float:
        total, _ = _total(hand)
        bj = self._p_blackjack(shoe, up)
        charlie = self.rules.charlie_cards
        if charlie and len(hand) >= charlie:
            value = 1 - bj
        else:
            dealer = self._dealer(shoe, up)
            value = dealer[_BUST]
            for i in range(5):
                if total > i + 17:
                    value += dealer[i]
                elif total < i + 17:
                    value -= dealer[i]
        return value - bj if self._bj_takes_all else value

    def _draws(self, hand: Cards, shoe: tuple[float, ...]):
        left = sum(shoe)
        for v in _VALUES:
            n = shoe[v]
            if n > 0:
                yield v, n / left, tuple(sorted((*hand, v))), (*shoe[:v], n - 1, *shoe[v + 1:])

    def _hit(self, hand: Cards, up: int, shoe: tuple[float, ...], pair: int | None) -> float:
        return sum(p * self._best(h, up, s, pair) for _, p, h, s in self._draws(hand, shoe))

    def _double(self, hand: Cards, up: int, shoe: tuple[float, ...]) -> float:
        value = 0.0
        for _, p, h, s in self._draws(hand, shoe):
            value += p * (-self._loss(s, up) if sum(h) > 21 else self._stand(h, up, s))
        return 2 * value

    def _split(self, card: int, up: int, shoe: tuple[float, ...]) -> float:
        key = (card, up)
        if key not in self._split_cache:
            self._split_cache[key] = self._split_uncached(card, up, shoe)
        return self._split_cache[key]

    def _split_uncached(self, card: int, up: int, shoe: tuple[float, ...]) -> float:
        other = paired = p_pair = 0.0
        for v, p, h, s in self._draws((card,), shoe):
            value = self._best(h, up, s, card)
            if v == card:
                paired, p_pair = value, p
            else:
                other += p * value
        no_resplit = 2 * (other + p_pair * paired)
        most = self.rules.max_split_hands
        if most <= 2 or p_pair in (0.0, 1.0) or (card == 1 and not self.rules.resplit_aces):
            return no_resplit
        other /= 1 - p_pair
        left = sum(shoe)

        @cache
        def play(waiting: int, hands: int, drawn: int, pairs: int) -> float:
            """Value of ``waiting`` one-card hands, after ``drawn`` draws."""
            if not waiting:
                return 0.0
            p = max(shoe[card] - pairs, 0) / (left - drawn)
            value = (1 - p) * (other + play(waiting - 1, hands, drawn + 1, pairs))
            if p:
                if hands < most:  # split again: this hand waits for a card, and so does a new one
                    value += p * play(waiting + 1, hands + 1, drawn + 1, pairs + 1)
                else:
                    value += p * (paired + play(waiting - 1, hands, drawn + 1, pairs + 1))
            return value

        resplit = play(2, 2, 0, 0)
        return resplit if self.policy is not None else max(resplit, no_resplit)

    # ---------------------------------------------------------------- dealer
    def _dealer(self, shoe: tuple[float, ...], up: int) -> tuple[float, ...]:
        key = (shoe, up)
        probs = self._dealer_cache.get(key)
        if probs is None:
            left = sum(shoe)
            result = [0.0] * 7
            factors = [n - i if n > i else 0 for n in shoe for i in range(_COPIES)]
            reach: list[float] = [1.0]
            for depth, (nodes, finals) in enumerate(_dealer_tree(up, self.rules.dealer_hits_soft_17)):
                if left <= depth:
                    break  # the shoe is empty
                scale = 1 / (left - depth)
                reach = [reach[parent] * factors[f] * scale for parent, f in nodes]
                for outcome, items in finals:
                    result[outcome] += sum([reach[i] * orders for i, orders in items])
            result[_BUST] = max(0.0, 1.0 - sum(result))
            probs = self._dealer_cache[key] = tuple(result)
        return probs

    @staticmethod
    def _p_blackjack(shoe: tuple[float, ...], up: int) -> float:
        if up == 1:
            return shoe[10] / sum(shoe)
        return shoe[1] / sum(shoe) if up == 10 else 0.0

    def _loss(self, shoe: tuple[float, ...], up: int) -> float:
        """What a busted hand loses, in the module's units."""
        return 1.0 if self._bj_takes_all else 1.0 - self._p_blackjack(shoe, up)

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _clean(cards: Sequence[int], up: int) -> tuple[Cards, int]:
        return tuple(sorted(card_value(c) for c in cards)), card_value(up)

    def _without(self, hand: Cards, up: int) -> tuple[float, ...]:
        shoe = list(self.shoe)
        for v in (up, *hand):
            shoe[v] -= 1
            if shoe[v] < 0:
                raise ValueError(f"the shoe doesn't hold enough cards of value {v}")
        return tuple(shoe)


class Chart:
    """The best total-dependent strategy: one ranking of actions per hand total
    (or pair) and upcard.

    Each cell averages the exact EVs of the two-card hands that make up that
    total, weighted by how often they are dealt. The ranking covers every
    action, so when the best one isn't allowed (doubling three cards, say) the
    next best is used. Cells are worked out when first needed.

    With a Charlie rule the number of cards matters as well, so hands of three
    or more cards get cells of their own.
    """

    def __init__(self, calculator: Calculator) -> None:
        if calculator.policy is not None:
            raise ValueError("a chart needs a Calculator without a policy")
        self.calculator = calculator
        self.rules = calculator.rules
        self._cells: dict[tuple, dict[Action, float]] = {}

    def evs(self, kind: str, row: int, up: int, num_cards: int = 2) -> dict[Action, float]:
        """EV per action, best first. ``kind`` is ``"hard"``, ``"soft"`` (``row``
        is the total) or ``"pair"`` (``row`` is the card value, 1 = Ace)."""
        if not self.rules.charlie_cards:
            num_cards = 2
        key = (kind, row, up, num_cards)
        if key not in self._cells:
            self._cells[key] = self._cell(*key)
        return self._cells[key]

    def _cell(self, kind: str, row: int, up: int, num_cards: int) -> dict[Action, float]:
        if kind == "pair":
            hands = [(row, row)]
        else:
            hands = [
                h for h in combinations_with_replacement(_VALUES, num_cards)
                if _total(h) == (row, kind == "soft") and (num_cards > 2 or h[0] != h[1])
            ]
            if not hands and num_cards == 2 and row % 2 == 0:  # hard 4, hard 20, soft 12
                hands = [(1, 1)] if kind == "soft" else [(row // 2, row // 2)]
        sums: dict[Action, float] = {}
        weights = 0.0
        for hand in hands:
            weight = self._weight(hand, up)
            if weight <= 0:
                continue
            weights += weight
            for action, ev in self.calculator.action_evs(hand, up).items():
                sums[action] = sums.get(action, 0.0) + weight * ev
        if not weights:
            raise ValueError(f"no {num_cards}-card hand makes {kind} {row}")
        evs = {a: v / weights for a, v in sums.items()}
        return dict(sorted(evs.items(), key=lambda item: -item[1]))

    def _weight(self, hand: Cards, up: int) -> float:
        shoe = list(self.calculator.shoe)
        shoe[up] -= 1
        weight = float(factorial(len(hand)))
        for v in set(hand):
            weight /= factorial(hand.count(v))
        for v in hand:
            weight *= max(shoe[v], 0)
            shoe[v] -= 1
        return weight

    def action(
        self, cards: Sequence[int], up: int, legal: Sequence[Action], split: bool = False, exact: bool = False
    ) -> Action:
        """The best of ``legal`` for this hand. ``exact`` goes by the cards
        themselves instead of the total; ``split`` then says that the hand came
        from splitting a pair of ``cards[0]``."""
        for action in self._ranking(tuple(cards), up, split and exact, exact, tuple(legal)):
            if action in legal:
                return action
        return legal[0]

    def _ranking(
        self, cards: Cards, up: int, split: bool, exact: bool, legal: tuple[Action, ...]
    ) -> Sequence[Action]:
        hand, up = Calculator._clean(cards, up)
        pair = len(hand) == 2 and hand[0] == hand[1]
        if exact:
            card = card_value(cards[0])
            if pair and split and Action.SPLIT in legal:
                split = False  # a pair again: split it if that was right the first time
            key = ("exact", hand, up, card if split else 0)
            if key not in self._cells:
                evs = self.calculator.action_evs((card, *cards[1:]), up, split)
                self._cells[key] = dict(sorted(evs.items(), key=lambda item: -item[1]))
            return tuple(self._cells[key])
        if pair:
            return tuple(self.evs("pair", hand[0], up))
        total, soft = _total(hand)
        return tuple(self.evs("soft" if soft else "hard", total, up, len(hand)))

    def policy(self, cards: Cards, up: int, legal: tuple[Action, ...], is_split: bool) -> Action:
        """This chart as a ``Calculator`` policy."""
        return self.action(cards, up, legal)

    def edge(self) -> float:
        """Player's edge when playing exactly by this chart."""
        return Calculator(self.rules, self.calculator.shoe, self.policy).edge()

    def code(self, kind: str, row: int, up: int) -> str:
        """The cell as a chart code: H, S, D (else hit), Ds (else stand), P,
        and Rh / Rs / Rp (surrender, else hit / stand / split)."""
        ranked = list(self.evs(kind, row, up))
        fallback = next(a for a in ranked if a in (Action.HIT, Action.STAND))
        best = ranked[0]
        if best is Action.DOUBLE:
            return "Ds" if fallback is Action.STAND else "D"
        if best is Action.SURRENDER:
            after = next(a for a in ranked if a in (Action.HIT, Action.STAND, Action.SPLIT))
            return {"hit": "Rh", "stand": "Rs", "split": "Rp"}[after.value]
        return {"hit": "H", "stand": "S", "split": "P"}[best.value]

    def rows(self) -> dict[str, dict[int, list[str]]]:
        """The whole chart: ``{"hard": {total: codes}, "soft": ..., "pair": ...}``,
        with codes in ``UPCARDS`` order."""
        layout = {"hard": range(5, 20), "soft": range(13, 21), "pair": range(1, 11)}
        return {
            kind: {row: [self.code(kind, row, up) for up in UPCARDS] for row in rows}
            for kind, rows in layout.items()
        }

    def __str__(self) -> str:
        names = {1: "A", 10: "T"}
        lines = []
        for kind, rows in self.rows().items():
            lines.append(f"{kind:<5}" + "".join(f"{names.get(u, u):>4}" for u in UPCARDS))
            for row, codes in rows.items():
                label = f"{names.get(row, row)},{names.get(row, row)}" if kind == "pair" else row
                lines.append(f"{label:>5}" + "".join(f"{c:>4}" for c in codes))
            lines.append("")
        return "\n".join(lines).rstrip()


def optimal_chart(rules: Rules | None = None) -> Chart:
    """The best total-dependent chart for ``rules`` and a fresh shoe. Cached,
    so every session of an experiment shares one calculation."""
    rules = rules or Rules()
    return _chart(_play_rules(rules))


@lru_cache(maxsize=64)
def _chart(rules: Rules) -> Chart:
    return Chart(Calculator(rules))


def _play_rules(rules: Rules) -> Rules:
    """``rules`` with the fields that can't affect play set to their defaults,
    so they don't cause a recalculation."""
    data = rules.to_dict()
    for name in _IRRELEVANT:
        del data[name]
    return Rules(**data)


# ------------------------------------------------------------- card counting
def shoe_at_count(
    system: CountSystem, true_count: float, num_decks: int, unseen: float, known: Sequence[int] = ()
) -> tuple[float, ...]:
    """The average make-up of the ``unseen`` cards at a true count, for a player
    who has also seen the ``known`` cards of this round (already counted).

    A count shifts each card's share in proportion to its tag. Unbalanced
    systems use :meth:`~.engine.CountSystem.balanced_true_count`.
    """
    base = list(full_shoe(num_decks))
    mean = sum(n * t for n, t in zip(base[1:], system.tags)) / sum(base)
    for card in known:
        base[card_value(card)] -= 1
    share = [n / sum(base) for n in base]
    tags = [0.0] + [t - mean for t in system.tags]
    centre = sum(p * t for p, t in zip(share, tags))
    spread = sum(p * (t - centre) ** 2 for p, t in zip(share, tags))
    shift = (-true_count / 52 - centre) / spread
    return tuple(max(0.0, unseen * p * (1 + shift * (t - centre))) for p, t in zip(share, tags))


def critical_count(
    system: CountSystem,
    rules: Rules,
    hands: Sequence[Sequence[int]],
    up: int,
    above: Action,
    below: Sequence[Action],
    decks_left: float | None = None,
) -> float | None:
    """The true count from which ``above`` beats the best of ``below``, averaged
    over ``hands``. ``None`` if that doesn't change between -12 and +16."""
    unseen = 52 * (decks_left if decks_left is not None else rules.num_decks / 2)

    def gain(tc: float) -> float:
        total = 0.0
        for hand in hands:
            shoe = list(shoe_at_count(system, tc, rules.num_decks, unseen, (*hand, up)))
            for card in (*hand, up):
                shoe[card_value(card)] += 1  # the calculator takes them out again
            evs = Calculator(rules, shoe).action_evs(hand, up)
            total += evs[above] - max(evs[a] for a in below)
        return total

    # Far from zero the count can stop being informative (no low cards left to
    # remove), so look for the switch in steps outwards from zero.
    seen: dict[int, float] = {}
    for low, high in ((0, 4), (-4, 0), (4, 8), (-8, -4), (8, 12), (-12, -8), (12, 16)):
        for tc in (low, high):
            if tc not in seen:
                seen[tc] = gain(tc)
        if seen[low] < 0 <= seen[high]:
            break
    else:
        return None
    at_low, at_high = seen[low], seen[high]
    # The gain is nearly a straight line, so interpolating homes in quickly;
    # halving the kept end's value stops it stalling (the Illinois method).
    side = 0
    guess = float(low)
    for _ in range(30):
        previous, guess = guess, (low * at_high - high * at_low) / (at_high - at_low)
        if abs(guess - previous) < 0.005:
            break
        value = gain(guess)
        if value < 0:
            low, at_low = guess, value
            at_high *= 0.5 if side < 0 else 1.0
            side = -1
        else:
            high, at_high = guess, value
            at_low *= 0.5 if side > 0 else 1.0
            side = 1
    return guess


def insurance_count(system: CountSystem, num_decks: int, decks_left: float | None = None) -> float:
    """The true count from which insurance pays (more than a third of the
    unseen cards are tens)."""
    unseen = 52 * (decks_left if decks_left is not None else num_decks / 2)
    low, high = -15.0, 25.0
    for _ in range(40):
        mid = (low + high) / 2
        if shoe_at_count(system, mid, num_decks, unseen, (1,))[10] * 3 > unseen:
            high = mid
        else:
            low = mid
    return high
