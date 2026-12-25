"""The round engine.

A round is written as a generator: it *yields* a :class:`Decision` whenever a
player has to choose something and receives the chosen :class:`Action` back
via ``send()``. When the round is over the generator returns a
:class:`RoundResult`.

This keeps the rules readable as plain top-to-bottom code while still letting
an outside driver step through a round one decision at a time -- which is
exactly what a Gymnasium environment needs later. For normal simulations use
:func:`play_round`, which drives the generator with strategy objects.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field

from .cards import SPADES, Shoe
from .hand import Action, Hand, Outcome
from .rules import Rules
from .side_bets import SideBetResult, resolve_paytable, settle_side_bet
from .views import HandView, ShoeView

_EPS = 1e-9


class IllegalAction(ValueError):
    pass


@dataclass(slots=True, init=False)
class Decision:
    """Everything a strategy may look at when it has to act.

    ``hand`` and ``shoe`` are read-only views (:mod:`.views`): a strategy sees
    what a real player could see, never the engine's own objects. Building a
    Decision by hand (to test a strategy) may pass a plain :class:`Hand` and
    :class:`Shoe`; they are wrapped. The old form, with the :class:`Table` in
    place of ``rules, shoe``, still works.
    """

    kind: str  # "play", "insurance", "early_surrender", "rescue" or "switch"
    seat: int
    hand_index: int
    hand: HandView
    num_hands: int
    dealer_up: int  # rank of the dealer's upcard (1 = Ace)
    legal: tuple[Action, ...]
    rules: Rules
    shoe: ShoeView
    other_hand: HandView | None  # the seat's second hand, for a "switch" decision

    def __init__(
        self,
        kind: str,
        seat: int,
        hand_index: int,
        hand: HandView | Hand,
        num_hands: int,
        dealer_up: int,
        legal: tuple[Action, ...],
        rules: Rules | Table,
        shoe: ShoeView | Shoe | None = None,
        other_hand: HandView | None = None,
    ) -> None:
        if shoe is None:  # Decision(..., legal, table), the pre-view form
            shoe = rules.shoe_view
            rules = rules.rules
        elif type(shoe) is not ShoeView:
            shoe = ShoeView(shoe)
        self.kind = kind
        self.seat = seat
        self.hand_index = hand_index
        self.hand = hand if type(hand) is HandView else HandView(hand)
        self.num_hands = num_hands
        self.dealer_up = dealer_up
        self.legal = legal
        self.rules = rules
        self.shoe = shoe
        self.other_hand = other_hand

    @property
    def dealer_value(self) -> int:
        """Upcard value 1..10 (1 = Ace)."""
        return 10 if self.dealer_up >= 10 else self.dealer_up


@dataclass(slots=True)
class SeatResult:
    """What a seat won. ``net``, ``wagered`` and ``initial_bet`` cover the main
    game only; side bets are kept apart in ``side_bets`` and ``side_net``."""

    seat: int
    initial_bet: float
    hands: list[Hand]
    insurance_bet: float = 0.0
    insurance_net: float = 0.0
    net: float = 0.0
    wagered: float = 0.0  # own money put at risk: hand bets incl. doubles/splits + insurance
    side_bets: Sequence[SideBetResult] = ()
    side_net: float = 0.0

    @property
    def won(self) -> bool:
        return self.net > _EPS

    @property
    def lost(self) -> bool:
        return self.net < -_EPS


@dataclass(slots=True)
class RoundResult:
    seats: list[SeatResult | None]
    dealer_cards: list[int]
    dealer_total: int
    dealer_blackjack: bool
    shuffled: bool = False
    extra: dict = field(default_factory=dict)
    dealer_suits: Sequence[int] = ()  # empty unless the shoe deals suits

    @property
    def dealer_bust(self) -> bool:
        return self.dealer_total > 21


RoundGenerator = Generator[Decision, Action, RoundResult]

_STAND_ONLY = (Action.STAND,)
_STAND_SPLIT = (Action.STAND, Action.SPLIT)
_STAND_HIT = (Action.STAND, Action.HIT)
_STAND_HIT_DOUBLE = (Action.STAND, Action.HIT, Action.DOUBLE)
# First-decision actions, indexed by can_double + 2 * can_split + 4 * can_surrender.
_FIRST_ACTIONS = tuple(
    (Action.STAND, Action.HIT)
    + (Action.DOUBLE,) * (i & 1) + (Action.SPLIT,) * (i >> 1 & 1) + (Action.SURRENDER,) * (i >> 2)
    for i in range(8)
)
_SURRENDER_OR_NOT = (Action.SURRENDER, Action.NO_SURRENDER)
_SWITCH_OR_NOT = (Action.SWITCH, Action.NO_SWITCH)


def bonus_21_payout(cards: Sequence[int], suits: Sequence[int]) -> float:
    """What an undoubled 21 pays in Spanish 21, to one."""
    n = len(cards)
    if n >= 5:
        return {5: 1.5, 6: 2.0}.get(n, 3.0)
    if n == 3 and sorted(cards) in ([6, 7, 8], [7, 7, 7]):
        if len(set(suits)) > 1:
            return 1.5
        return 3.0 if suits[0] == SPADES else 2.0
    return 1.0


class Table:
    """A blackjack table with ``num_seats`` player spots sharing one shoe.

    ``suited`` makes the shoe deal suits, which side bets need. It is always on
    when the rules need suits themselves (``bonus_21``).
    """

    def __init__(
        self,
        rules: Rules | None = None,
        num_seats: int = 1,
        rng: random.Random | None = None,
        suited: bool = False,
    ) -> None:
        if num_seats < 1:
            raise ValueError("num_seats must be >= 1")
        self.rules = rules or Rules()
        self.num_seats = num_seats
        self.rng = rng or random.Random()
        self.shoe = Shoe(
            self.rules.num_decks,
            self.rules.penetration,
            self.rng,
            self.rules.burn_cards,
            spanish=self.rules.spanish_deck,
            suited=suited or self.rules.bonus_21,
        )
        self.shoe_view = ShoeView(self.shoe)  # what strategies get to see
        self.rounds_played = 0
        self._prepared = False
        self._shuffled = False

    def prepare_round(self) -> bool:
        """Shuffle if the cut card was reached (or on every round with a
        continuous shuffler). Returns True if a shuffle happened.

        Call this *before* asking a betting strategy for its wager so that it
        sees the post-shuffle count. It is idempotent until the next round is
        played, and :meth:`play_round` calls it itself if you did not.
        """
        if not self._prepared:
            self._shuffled = self.rules.continuous_shuffle or self.shoe.needs_shuffle
            if self._shuffled:
                self.shoe.shuffle()
            self._prepared = True
        return self._shuffled

    # ------------------------------------------------------------------ rules
    def legal_actions(self, hand: Hand, num_hands: int, available: float) -> tuple[Action, ...]:
        """Actions allowed for ``hand`` given the seat's uncommitted funds."""
        # Called before every decision, so Hand properties are read directly
        # from their fields (is_pair, is_split, total, is_soft).
        r = self.rules
        cards = hand.cards
        two_cards = len(cards) == 2
        can_afford = available + _EPS >= hand.bet
        split_depth = hand.split_depth
        can_split = False
        if two_cards and num_hands < r.max_split_hands:
            a, b = cards
            pair_value = 10 if a >= 10 else a
            if pair_value == (10 if b >= 10 else b) and (can_afford or r.is_free_split(pair_value)):
                can_split = not (pair_value == 1 and split_depth and not r.resplit_aces)
        if hand.from_split_aces and not r.hit_split_aces:
            return _STAND_SPLIT if can_split else _STAND_ONLY

        if not two_cards and not r.double_any_cards:
            return _STAND_HIT
        can_double = not split_depth or r.double_after_split
        if can_double and (not can_afford or r.double_on != "any"):
            hard = hand.hard
            soft = hand.has_ace and hard <= 11
            total = hard + 10 if soft else hard
            can_double = r.can_double_total(total, soft) and (
                can_afford or r.is_free_double(len(cards), total, soft)
            )
        if not two_cards:
            return _STAND_HIT_DOUBLE if can_double else _STAND_HIT
        can_surrender = not split_depth and r.surrender != "none"
        return _FIRST_ACTIONS[can_double + 2 * can_split + 4 * can_surrender]

    def _hand_finished(self, hand: Hand) -> bool:
        hard = hand.hard
        if hard > 21 or hard == 21 or (hard == 11 and hand.has_ace):
            return True
        charlie = self.rules.charlie_cards
        return bool(charlie) and len(hand.cards) >= charlie

    # ------------------------------------------------------------------ round
    def play_round(
        self,
        bets: Sequence[float],
        bankrolls: Sequence[float] | None = None,
        side_bets: Sequence[Mapping[str, float] | None] | None = None,
    ) -> RoundGenerator:
        """Play one round. ``bets[i] == 0`` means seat ``i`` sits out.

        ``bankrolls`` caps how much each seat can commit (for doubles, splits
        and insurance); ``None`` means unlimited. In Blackjack Switch
        ``bets[i]`` is placed on both of the seat's hands. ``side_bets[i]``
        maps side bet names to amounts; a seat that sits out places none, and
        with two hands they are settled from the first one as dealt.
        """
        rules, shoe, view = self.rules, self.shoe, self.shoe_view
        draw_seen = shoe.draw_seen
        hand_finished, legal_actions = self._hand_finished, self.legal_actions
        n = self.num_seats
        if len(bets) != n:
            raise ValueError(f"expected {n} bets, got {len(bets)}")
        funds = [math.inf] * n if bankrolls is None else list(bankrolls)
        suited = shoe.suited
        if side_bets is not None:
            if len(side_bets) != n:
                raise ValueError(f"expected {n} side bets, got {len(side_bets)}")
            if not suited and any(side_bets):
                raise ValueError("side bets need suits: create the Table with suited=True")

        shuffled = self.prepare_round()
        self._prepared = False
        shoe.start_round()

        active = [i for i in range(n) if bets[i] > 0]
        committed = [0.0] * n
        hands: dict[int, list[Hand]] = {}
        switch = rules.switch
        starting: list[Hand] = []  # every hand that gets dealt, in dealing order
        for i in active:
            bet = bets[i]
            cost = 2 * bet if switch else bet
            if side_bets is not None and side_bets[i]:
                cost += sum(side_bets[i].values())
            if cost > funds[i] + _EPS:
                raise ValueError(f"seat {i} bet {cost} exceeds bankroll {funds[i]}")
            hands[i] = [Hand(bet), Hand(bet)] if switch else [Hand(bet)]
            starting += hands[i]
            committed[i] = cost

        # ---- deal: one card each, dealer up, second card each, dealer hole
        dealer = Hand()
        if suited:
            self._deal_suited(starting, dealer)
        else:
            for hand in starting:
                hand.add(draw_seen())
            dealer.add(draw_seen())
            for hand in starting:
                hand.add(draw_seen())
            if rules.dealer_peeks:
                dealer.add(shoe.draw())  # face down: not observed yet
        up = dealer.cards[0]

        # ---- side bets: settled right away, the main hand doesn't matter
        sides: dict[int, list[SideBetResult]] = {}
        if side_bets is not None:
            for i in active:
                if side_bets[i]:
                    first = hands[i][0]
                    sides[i] = [
                        settle_side_bet(name, amount, resolve_paytable(name, rules.side_bet_paytables.get(name)),
                                        first.cards, first.suits, up, dealer.suits[0])
                        for name, amount in side_bets[i].items() if amount > 0
                    ]

        # ---- early surrender: only against an Ace or ten, before the dealer
        # checks for blackjack (against anything else it is the same as late)
        asked_early = rules.surrender == "early" and (up == 1 or up >= 10)
        if asked_early:
            for i in active:
                hand = hands[i][0]
                if hand.is_blackjack:
                    continue
                action = yield Decision(
                    "early_surrender", i, 0, HandView(hand), 1, up, _SURRENDER_OR_NOT, rules, view
                )
                if action not in _SURRENDER_OR_NOT:
                    raise IllegalAction(f"{action!r} not in {_SURRENDER_OR_NOT}")
                hand.surrendered = action is Action.SURRENDER

        # ---- insurance / even money
        insurance = [0.0] * n
        if rules.insurance and up == 1:
            legal = (Action.INSURANCE, Action.NO_INSURANCE)
            for i in active:
                for h, hand in enumerate(hands[i]):
                    cost = hand.bet / 2
                    if hand.surrendered or funds[i] - committed[i] + _EPS < cost:
                        continue
                    action = yield Decision(
                        "insurance", i, h, HandView(hand), len(hands[i]), up, legal, rules, view
                    )
                    if action not in legal:
                        raise IllegalAction(f"{action!r} not in {legal}")
                    if action is Action.INSURANCE:
                        insurance[i] += cost
                        committed[i] += cost

        # ---- dealer peek (hole-card games only)
        if rules.dealer_peeks and dealer.total == 21:
            shoe.observe(dealer.cards[1])
            return self._settle(bets, hands, insurance, dealer, True, shuffled, sides)

        # ---- players act
        for i in active:
            seat_hands = hands[i]
            if switch:
                first, second = seat_hands
                if first.cards[1] != second.cards[1]:  # otherwise nothing would change
                    action = yield Decision(
                        "switch", i, 0, HandView(first), 2, up, _SWITCH_OR_NOT, rules, view, HandView(second)
                    )
                    if action not in _SWITCH_OR_NOT:
                        raise IllegalAction(f"{action!r} not in {_SWITCH_OR_NOT}")
                    if action is Action.SWITCH:
                        first.switch_second_card(second)
            h = group_end = group_size = 0
            while h < len(seat_hands):
                if h == group_end:  # a dealt hand; splits below grow its group
                    group_end, group_size = h + 1, 1
                hand = seat_hands[h]
                while not hand.surrendered:
                    if len(hand.cards) == 1:  # split hand waiting for its 2nd card
                        hand.add(draw_seen())
                        if suited:
                            hand.suits.append(shoe.last_suit)
                    if hand_finished(hand):
                        break
                    legal = legal_actions(hand, group_size, funds[i] - committed[i])
                    if asked_early and Action.SURRENDER in legal:
                        legal = tuple(a for a in legal if a is not Action.SURRENDER)
                    if len(legal) == 1:
                        break
                    action = yield Decision(
                        "play", i, h, HandView(hand), len(seat_hands), up, legal, rules, view
                    )
                    if action not in legal:
                        raise IllegalAction(f"{action!r} not in {legal} for {hand!r}")
                    if action is Action.STAND:
                        break
                    if action is Action.HIT:
                        hand.add(draw_seen())
                        if suited:
                            hand.suits.append(shoe.last_suit)
                    elif action is Action.DOUBLE:
                        if rules.is_free_double(len(hand.cards), hand.total, hand.is_soft):
                            hand.free_bet += hand.bet
                        else:
                            committed[i] += hand.bet
                        hand.bet *= 2
                        hand.doubled = True
                        hand.add(draw_seen())
                        if suited:
                            hand.suits.append(shoe.last_suit)
                        if rules.double_rescue and not hand_finished(hand):
                            action = yield Decision(
                                "rescue", i, h, HandView(hand), len(seat_hands), up,
                                _SURRENDER_OR_NOT, rules, view,
                            )
                            if action not in _SURRENDER_OR_NOT:
                                raise IllegalAction(f"{action!r} not in {_SURRENDER_OR_NOT}")
                            hand.surrendered = action is Action.SURRENDER
                        break
                    elif action is Action.SURRENDER:
                        hand.surrendered = True
                    elif action is Action.SPLIT:
                        pair_value = hand.pair_value
                        aces = pair_value == 1
                        first = Hand(hand.bet, hand.split_depth + 1)
                        second = Hand(hand.bet, hand.split_depth + 1)
                        first.free_bet = hand.free_bet
                        if rules.is_free_split(pair_value):
                            second.free_bet = hand.bet
                        else:
                            committed[i] += hand.bet
                        first.add(hand.cards[0])
                        second.add(hand.cards[1])
                        if suited:
                            first.suits, second.suits = [hand.suits[0]], [hand.suits[1]]
                        first.from_split_aces = second.from_split_aces = aces
                        seat_hands[h] = first
                        seat_hands.insert(h + 1, second)
                        group_end += 1
                        group_size += 1
                        hand = first
                hand.done = True
                h += 1

        # ---- dealer acts
        if not rules.dealer_peeks:
            dealer.add(shoe.draw())
            if suited:
                dealer.suits.append(shoe.last_suit)
        shoe.observe(dealer.cards[1])
        dealer_bj = dealer.is_blackjack
        charlie = rules.charlie_cards
        player_21_wins = rules.player_21_wins
        live = False
        for seat_hands in hands.values():
            for hd in seat_hands:
                if not (
                    hd.hard > 21
                    or hd.surrendered
                    or (hd.hard == 11 and hd.is_blackjack)
                    or (charlie and len(hd.cards) >= charlie)
                    or (player_21_wins and hd.total == 21)
                ):
                    live = True
                    break
            if live:
                break
        if live and not dealer_bj:
            h17 = rules.dealer_hits_soft_17
            while dealer.total < 17 or (h17 and dealer.total == 17 and dealer.is_soft):
                dealer.add(draw_seen())
                if suited:
                    dealer.suits.append(shoe.last_suit)

        return self._settle(bets, hands, insurance, dealer, dealer_bj, shuffled, sides)

    def _deal_suited(self, starting: list[Hand], dealer: Hand) -> None:
        """The initial deal, keeping the suits. Same order as the plain deal."""
        shoe = self.shoe
        for hand in (*starting, dealer, *starting):
            if not hand.suits:
                hand.suits = []
            hand.add(shoe.draw_seen())
            hand.suits.append(shoe.last_suit)
        if self.rules.dealer_peeks:
            dealer.add(shoe.draw())  # face down: not observed yet
            dealer.suits.append(shoe.last_suit)

    # ------------------------------------------------------------- settlement
    def _settle(
        self,
        bets: Sequence[float],
        hands: dict[int, list[Hand]],
        insurance: list[float],
        dealer: Hand,
        dealer_bj: bool,
        shuffled: bool,
        sides: Mapping[int, Sequence[SideBetResult]],
    ) -> RoundResult:
        rules = self.rules
        dealer_total = dealer.total
        dealer_bust = dealer_total > 21
        push_22 = dealer_total == 22 and rules.dealer_22_pushes
        charlie = rules.charlie_cards
        player_21_wins = rules.player_21_wins
        switch = rules.switch
        obo = dealer_bj and not rules.dealer_peeks and rules.no_peek_original_bets_only
        results: list[SeatResult | None] = [None] * self.num_seats

        for i, seat_hands in hands.items():
            original_lost = False
            for hand in seat_hands:
                b = hand.bet  # a loss costs b minus the casino's part, hand.free_bet
                total = hand.hard  # hand.total, inlined: this runs for every hand
                if total <= 11 and hand.has_ace:
                    total += 10
                if hand.surrendered and (
                    not dealer_bj or (rules.surrender == "early" and not hand.doubled)
                ):
                    # Half the bet; after a double that is the original bet.
                    hand.outcome, hand.net = Outcome.SURRENDER, -min(b / 2, b - hand.free_bet)
                elif obo and not hand.is_blackjack:
                    # Original bets only: against a dealer blackjack the seat
                    # loses its original bet once, however many hands it split
                    # into, doubled or busted; the extra money is returned.
                    if original_lost:
                        hand.outcome, hand.net = Outcome.PUSH, 0.0
                    else:
                        hand.outcome = (
                            Outcome.SURRENDER if hand.surrendered
                            else Outcome.BUST if hand.is_bust
                            else Outcome.LOSE
                        )
                        hand.net = -bets[i]
                        original_lost = True
                elif hand.surrendered:
                    hand.outcome, hand.net = Outcome.SURRENDER, hand.free_bet - b
                elif hand.hard > 21:
                    hand.outcome, hand.net = Outcome.BUST, hand.free_bet - b
                elif dealer_bj and not (player_21_wins and hand.is_blackjack):
                    if hand.is_blackjack:
                        hand.outcome, hand.net = Outcome.PUSH, 0.0
                    else:
                        hand.outcome, hand.net = Outcome.LOSE, hand.free_bet - b
                elif total == 21 and hand.is_blackjack:
                    hand.outcome, hand.net = Outcome.BLACKJACK, b * rules.blackjack_payout
                elif charlie and len(hand.cards) >= charlie:
                    hand.outcome, hand.net = Outcome.WIN, b
                elif player_21_wins and total == 21:
                    payout = 1.0
                    if rules.bonus_21 and not hand.doubled:
                        payout = bonus_21_payout(hand.cards, hand.suits)
                    hand.outcome, hand.net = Outcome.WIN, b * payout
                elif push_22:
                    hand.outcome, hand.net = Outcome.PUSH, 0.0
                elif dealer_bust or total > dealer_total:
                    hand.outcome, hand.net = Outcome.WIN, b
                elif total == dealer_total:
                    hand.outcome, hand.net = Outcome.PUSH, 0.0
                else:
                    hand.outcome, hand.net = Outcome.LOSE, hand.free_bet - b

            ins = insurance[i]
            ins_net = (2 * ins if dealer_bj else -ins) if ins else 0.0
            # Plain loops instead of sum(<genexpr>): same order of additions,
            # so identical floats, but noticeably cheaper per round.
            net = wagered = 0
            for hd in seat_hands:
                net += hd.net
                wagered += hd.bet - hd.free_bet
            result = results[i] = SeatResult(
                seat=i,
                initial_bet=bets[i],
                hands=seat_hands,
                insurance_bet=ins,
                insurance_net=ins_net,
                net=net + ins_net,
                wagered=wagered + ins,
            )
            if switch:
                result.initial_bet = 2 * bets[i]
            if i in sides:
                result.side_bets = sides[i]
                result.side_net = sum(s.net for s in sides[i])

        self.rounds_played += 1
        result = RoundResult(results, list(dealer.cards), dealer_total, dealer_bj, shuffled)
        if dealer.suits:
            result.dealer_suits = tuple(dealer.suits)
        return result


Policy = Callable[[Decision], Action]


def play_round(
    table: Table,
    bets: Sequence[float],
    policies: Sequence[Policy],
    bankrolls: Sequence[float] | None = None,
    side_bets: Sequence[Mapping[str, float] | None] | None = None,
) -> RoundResult:
    """Run one full round, asking ``policies[seat](decision)`` for every choice."""
    gen = table.play_round(bets, bankrolls, side_bets)
    try:
        decision = next(gen)
        while True:
            decision = gen.send(policies[decision.seat](decision))
    except StopIteration as stop:
        return stop.value
