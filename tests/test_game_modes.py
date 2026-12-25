"""Rule toggles (early surrender, rescue, any-card doubles) and the game modes:
Free Bet, Spanish 21 and Blackjack Switch."""

import collections
import math
import random

import pytest

from blackjack_sim.engine import (
    GAME_MODES,
    HI_LO,
    Action,
    Decision,
    Hand,
    Outcome,
    Rules,
    Shoe,
    Table,
    basic_strategy_key,
    game_rules,
    play_round,
)
from blackjack_sim.simulation import Candidate, SessionSettings, run_session
from blackjack_sim.strategies import PLAY_STRATEGIES, create_play
from blackjack_sim.strategies.play.game_modes import two_card_value

from test_engine import deal

A, J, Q, K = 1, 11, 12, 13
H, S, D, P, R = Action.HIT, Action.STAND, Action.DOUBLE, Action.SPLIT, Action.SURRENDER
KEEP = Action.NO_SURRENDER

EARLY = Rules(surrender="early", insurance=False)
RESCUE = Rules(double_rescue=True)
FREE = game_rules("free_bet")
SPANISH = game_rules("spanish_21")
SWITCH = game_rules("switch")


def deal_suited(cards, suits, actions, rules):
    """Like ``deal`` with a suit for every card."""
    table = Table(rules, 1, random.Random(0), suited=True)
    table.prepare_round()
    table.shoe.stack(cards, suits)
    todo = list(actions)
    result = play_round(table, [10], [lambda d: todo.pop(0)])
    assert not todo
    return result


def decide(strategy, cards, up, rules, legal=None, kind="play", **fields):
    hand = Hand(10)
    for c in cards:
        hand.add(c)
    for name, value in fields.items():
        setattr(hand, name, value)
    table = Table(rules, 1, random.Random(0))
    legal = legal or table.legal_actions(hand, 1, math.inf)
    return create_play(strategy)(Decision(kind, 0, 0, hand, 1, up, legal, rules, table.shoe))


# --------------------------------------------------------- early surrender
def test_early_surrender_saves_half_against_a_dealer_blackjack():
    res, seen = deal([10, A, 6, K], [R], rules=EARLY)
    assert [d.kind for d in seen] == ["early_surrender"]
    assert res.dealer_blackjack
    assert res.seats[0].hands[0].outcome is Outcome.SURRENDER
    assert res.seats[0].net == -5


def test_declining_early_surrender_plays_on_without_a_second_chance():
    res, seen = deal([10, 10, 6, 7, 10], [KEEP, S], rules=EARLY)
    assert R not in seen[1].legal
    assert res.seats[0].net == -10


def test_early_surrender_against_other_upcards_is_an_ordinary_surrender():
    res, seen = deal([10, 9, 6, 7], [R], rules=EARLY)
    assert [d.kind for d in seen] == ["play"]
    assert res.seats[0].net == -5


def test_early_surrender_is_not_asked_with_a_natural_and_skips_insurance():
    res, seen = deal([A, 10, K, 7], [], rules=EARLY)
    assert res.seats[0].net == 15 and not seen
    _, seen = deal([10, A, 6, 7], [R], rules=Rules(surrender="early"))
    assert [d.kind for d in seen] == ["early_surrender"]


def test_early_surrender_without_a_hole_card():
    for obo in (False, True):
        rules = Rules(surrender="early", dealer_peeks=False, no_peek_original_bets_only=obo)
        res, _ = deal([10, 10, 6, A], [R], rules=rules)
        assert res.dealer_blackjack and res.seats[0].net == -5


@pytest.mark.parametrize(
    "cards,up,rules,expected",
    [
        ((10, 4), 10, EARLY, R),
        ((10, 3), 10, EARLY, KEEP),
        ((8, 8), 10, EARLY, R),
        ((10, 7), A, EARLY, R),
        ((3, 2), A, EARLY, R),
        ((6, 5), A, EARLY, KEEP),
        ((A, 5), A, EARLY, KEEP),
        ((2, 2), A, EARLY, KEEP),
        ((2, 2), A, Rules(surrender="early", dealer_hits_soft_17=True), R),
        ((10, 4), 10, Rules(surrender="early", num_decks=1), KEEP),
    ],
)
def test_basic_strategy_early_surrender(cards, up, rules, expected):
    assert decide("basic", cards, up, rules, (R, KEEP), "early_surrender") is expected


# ---------------------------------------------------- double down rescue
def test_rescue_gives_up_only_the_original_bet():
    res, seen = deal([5, 10, 6, 7, 2], [D, R], rules=RESCUE)
    assert seen[1].kind == "rescue" and seen[1].hand.doubled and seen[1].hand.total == 13
    seat = res.seats[0]
    assert seat.net == -10 and seat.wagered == 20


def test_rescue_declined_or_not_offered():
    res, _ = deal([5, 10, 6, 7, 2], [D, KEEP], rules=RESCUE)
    assert res.seats[0].net == -20
    _, seen = deal([5, 10, 6, 7, 10], [D], rules=RESCUE)  # 21
    assert len(seen) == 1
    res, seen = deal([10, 10, 4, 7, 9], [D], rules=RESCUE)  # bust
    assert len(seen) == 1 and res.seats[0].net == -20


def test_rescue_loses_everything_to_a_later_dealer_blackjack():
    rules = Rules(double_rescue=True, dealer_peeks=False, surrender="early")
    res, _ = deal([5, 10, 6, 2, A], [KEEP, D, R], rules=rules)
    assert res.dealer_blackjack and res.seats[0].net == -20


def test_basic_strategy_rescue():
    def ask(cards, up, rules=RESCUE):
        return decide("basic", cards, up, rules, (R, KEEP), "rescue", doubled=True)

    assert ask((5, 6, 5), 8) is R
    assert ask((5, 6, 5), 7) is KEEP
    assert ask((5, 6, 6), 10) is KEEP
    assert ask((5, 6, 6), A) is KEEP
    assert ask((5, 6, 6), A, Rules(double_rescue=True, dealer_hits_soft_17=True)) is R


# ------------------------------------------- doubling on any number of cards
def test_double_on_three_cards():
    rules = Rules(double_any_cards=True)
    res, seen = deal([2, 6, 3, 10, 6, 10, 10], [H, D], rules=rules)
    assert D in seen[1].legal and res.seats[0].hands[0].cards == [2, 3, 6, 10]
    assert res.seats[0].net == 20
    _, seen = deal([2, 6, 3, 10, 6, 10], [H, S], rules=Rules())
    assert D not in seen[1].legal


def test_double_any_cards_keeps_the_other_double_rules():
    rules = Rules(double_any_cards=True, double_on="10-11")
    _, seen = deal([2, 6, 3, 10, 4, 10, 10], [H, S], rules=rules)
    assert D not in seen[1].legal  # hard 9
    _, seen = deal([2, 6, 3, 10, 6, 10, 10], [H, S], rules=rules, bankrolls=[15])
    assert D not in seen[1].legal  # can't pay for it


def test_basic_strategy_doubles_three_cards_when_it_can():
    assert decide("basic", (2, 3, 6), 6, Rules(double_any_cards=True)) is D
    assert decide("basic", (2, 3, 6), 6, Rules()) is H


# --------------------------------------------------------- dealer 22 pushes
def test_dealer_22_pushes_all_but_a_natural():
    rules = Rules(dealer_22_pushes=True)
    res, _ = deal([10, 6, 9, 6, 10], [S], rules=rules)
    assert res.dealer_total == 22
    assert res.seats[0].net == 0 and res.seats[0].hands[0].outcome is Outcome.PUSH
    res, _ = deal([10, 6, 5, 6, 10, 10], [H], rules=rules)  # a bust still loses
    assert res.seats[0].net == -10
    res, _ = deal([10, 6, 9, 7, 10], [S], rules=rules)
    assert res.dealer_total == 23 and res.seats[0].net == 10


def test_natural_beats_a_dealer_22():
    table = Table(Rules(dealer_22_pushes=True), 2, random.Random(0))
    table.prepare_round()
    table.shoe.stack([A, 10, 6, K, 9, 6, 10])
    res = play_round(table, [10, 10], [lambda d: S] * 2)
    assert res.dealer_total == 22
    assert [s.net for s in res.seats] == [15, 0]


# ---------------------------------------------------------------- Free Bet
def test_free_double_wins_two_bets_and_loses_one():
    res, seen = deal([5, 6, 6, 10, 9, 10], [D], rules=FREE, bankrolls=[10])
    assert D in seen[0].legal  # free: no money needed
    seat = res.seats[0]
    assert seat.net == 20 and seat.wagered == 10
    res, _ = deal([5, 10, 6, 9, 2], [D], rules=FREE)
    assert res.seats[0].net == -10


def test_soft_and_low_doubles_are_not_free():
    res, _ = deal([A, 10, 8, 9, 9], [D], rules=FREE)  # soft 19
    assert res.seats[0].net == -20 and res.seats[0].wagered == 20
    _, seen = deal([A, 10, 8, 9], [S], rules=FREE, bankrolls=[10])
    assert D not in seen[0].legal


def test_free_split_hand_costs_nothing_when_it_loses():
    # 8,8 v 10: both hands make 18 and lose to 19: only the original bet is lost
    res, seen = deal([8, 10, 8, 9, 10, 10], [P, S, S], rules=FREE, bankrolls=[10])
    seat = res.seats[0]
    assert [h.free_bet for h in seat.hands] == [0, 10]
    assert [d.hand.free_bet for d in seen] == [0, 0, 10]
    assert [h.net for h in seat.hands] == [-10, 0]
    assert seat.wagered == 10
    # both win: the free hand pays in full
    res, _ = deal([8, 6, 8, 10, 10, 10, 10], [P, S, S], rules=FREE)
    assert res.seats[0].net == 20


def test_free_split_then_double():
    # second hand 8+3: free double on a free hand risks nothing at all
    res, _ = deal([8, 10, 8, 10, 10, 3, 2], [P, S, D], rules=FREE, bankrolls=[10])
    seat = res.seats[0]
    assert seat.hands[1].bet == seat.hands[1].free_bet == 20
    assert seat.net == -10


def test_splitting_tens_is_not_free():
    res, seen = deal([10, 10, 10, 10, 8, 8], [P, S, S], rules=FREE)
    assert res.seats[0].net == -20
    _, seen = deal([10, 10, 10, 10], [S], rules=FREE, bankrolls=[10])
    assert P not in seen[0].legal


@pytest.mark.parametrize(
    "cards,up,free,expected",
    [
        ((4, 4), 10, 0, P),
        ((5, 5), 10, 0, D),
        ((10, 10), 6, 0, S),
        ((6, 3), A, 0, D),
        ((10, 2), 5, 0, S),
        ((10, 7), 9, 0, S),
        ((10, 7), 9, 10, H),  # nothing to lose
        ((A, 7), 2, 0, S),
        ((A, 7), 2, 10, H),
    ],
)
def test_free_bet_strategy(cards, up, free, expected):
    assert decide("free_bet_basic", cards, up, FREE, free_bet=free) is expected


# -------------------------------------------------------------- Spanish 21
def test_spanish_shoe_has_no_tens():
    shoe = Shoe(6, 1.0, random.Random(0), burn_cards=0, spanish=True)
    counts = collections.Counter(shoe._cards)
    assert shoe.total_cards == len(shoe._cards) == 288
    assert counts[10] == 0 and counts[K] == counts[A] == 24
    assert shoe.decks_remaining == 6
    shoe.observe(5)
    assert HI_LO.true_count(shoe) == pytest.approx(48 / 287)


def test_spanish_blackjack_beats_dealer_blackjack():
    res, _ = deal([A, K, K, A], rules=SPANISH)
    assert res.dealer_blackjack and res.seats[0].net == 15


def test_player_21_beats_dealer_21():
    # 9+5+7 is a plain 21 without a bonus, whatever the dealer would draw
    res, _ = deal([9, 9, 5, 5, 7, 7], [H], rules=SPANISH)
    assert res.seats[0].net == 10
    assert res.dealer_cards == [9, 5]  # nothing left to play for


@pytest.mark.parametrize(
    "cards,suits,payout",
    [
        ((2, 3, 4, 5, 7), (0, 1, 2, 3, 0), 1.5),
        ((2, 2, 3, 4, 4, 6), (0,) * 6, 2),
        ((2, 2, 2, 3, 3, 4, 5), (0,) * 7, 3),
        ((6, 7, 8), (0, 1, 2), 1.5),
        ((8, 6, 7), (1, 1, 1), 2),
        ((7, 8, 6), (3, 3, 3), 3),
        ((7, 7, 7), (0, 3, 3), 1.5),
        ((7, 7, 7), (3, 3, 3), 3),
        ((9, 5, 7), (3, 3, 3), 1),
    ],
)
def test_bonus_21_payouts(cards, suits, payout):
    first, second, *draws = cards
    s1, s2, *rest = suits
    res = deal_suited([first, 9, second, 8, *draws], [s1, 0, s2, 0, *rest], [H] * len(draws), SPANISH)
    assert res.seats[0].net == 10 * payout


def test_no_bonus_after_doubling():
    res = deal_suited([6, 9, 7, 8, 8], [3, 0, 3, 0, 3], [D], SPANISH)
    assert res.seats[0].net == 20


@pytest.mark.parametrize(
    "cards,up,expected",
    [
        ((9, 8), 9, S),
        ((2, 3, 4, 2, 6), 6, S),
        ((2, 3, 4, 2, 2, 4), 9, H),  # six-card 17: draw for the 3:1 bonus
        ((9, 4), 6, H),
        ((6, 5), 6, D),
        ((2, 2, 2, 2, 3), 6, H),  # five-card 11: a 21 pays 2:1 without doubling
        ((6, 8), 4, H),  # a 7 makes 6-7-8
        ((9, 5), 4, S),
        ((9, 8), A, R),
        ((8, 8), A, R),
    ],
)
def test_spanish_21_strategy(cards, up, expected):
    assert decide("spanish_21_basic", cards, up, SPANISH) is expected


# ------------------------------------------------------------------ Switch
YES, NO = Action.SWITCH, Action.NO_SWITCH


def test_switch_swaps_the_second_cards():
    # 10,6 and 5,10 v 6: switching gives 10,10 and 5,6 = 11
    res, seen = deal([10, 5, 6, 6, 10, 10, 10, 9], [YES, S, D], rules=SWITCH)
    assert seen[0].kind == "switch" and seen[0].other_hand.cards[0] == 5
    seat = res.seats[0]
    assert [h.cards for h in seat.hands] == [[10, 10], [5, 6, 10]]
    assert seat.initial_bet == 20 and seat.wagered == 30
    assert res.dealer_total == 25 and seat.net == 30


def test_not_switching_keeps_the_hands():
    res, _ = deal([10, 5, 6, 6, 10, 10, 10], [NO, S, S], rules=SWITCH)
    assert [h.cards for h in res.seats[0].hands] == [[10, 6], [5, 10]]


def test_switched_21_is_not_a_blackjack():
    # A,5 and 6,K v 6: switching makes A,K; the dealer's 22 pushes it
    res, _ = deal([A, 6, 6, 5, K, 6, 10], [YES, S], rules=SWITCH)
    hand = res.seats[0].hands[0]
    assert hand.cards == [A, K] and hand.total == 21 and not hand.is_blackjack
    assert res.dealer_total == 22 and hand.outcome is Outcome.PUSH


def test_dealt_blackjack_pays_even_money_and_beats_22():
    res, _ = deal([A, 9, 6, K, 9, 6, 10], [NO, S], rules=SWITCH)
    assert [h.net for h in res.seats[0].hands] == [10, 0]


def test_switch_is_not_asked_when_it_changes_nothing_or_after_a_dealer_blackjack():
    _, seen = deal([10, 9, 6, 10, 10, 10, 10], [S, S], rules=SWITCH)
    assert [d.kind for d in seen] == ["play", "play"]
    res, seen = deal([10, 9, 10, 6, 5, A], [], rules=SWITCH)
    assert res.dealer_blackjack and not seen and res.seats[0].net == -20


def test_each_switch_hand_can_split_up_to_the_limit():
    rules = game_rules("switch", max_split_hands=2)
    cards = [8, 9, 6, 8, 9, 10, 10, 10, 9, 9, 10]
    res, seen = deal(cards, [NO, P, S, S, P, S, S], rules=rules)
    assert P in seen[4].legal  # the first hand's split doesn't use up the second's
    assert len(res.seats[0].hands) == 4


def test_switch_needs_money_for_both_hands():
    with pytest.raises(ValueError, match="exceeds bankroll"):
        deal([10] * 8, rules=SWITCH, bankrolls=[15])


def test_switch_strategy_switches_when_it_helps():
    def ask(hand, other, up):
        table = Table(SWITCH, 1, random.Random(0))
        hands = []
        for cards in (hand, other):
            hands.append(Hand(10))
            for c in cards:
                hands[-1].add(c)
        d = Decision("switch", 0, 0, hands[0], 2, up, (YES, NO), SWITCH, table.shoe, hands[1])
        return create_play("switch_basic")(d)

    assert ask((10, 6), (5, 10), 6) is YES  # 16 + 15 -> 20 + 11
    assert ask((10, 10), (5, 6), 6) is NO
    assert ask((A, K), (9, 9), 6) is NO
    assert ask((A, 5), (9, K), 6) is YES  # soft 16 + 19 -> 21 + 14


def test_switch_values_cover_every_two_card_hand():
    for up in range(1, 11):
        for a in range(1, 14):
            for b in range(1, 14):
                assert -100 <= two_card_value(a, b, up) <= 100


# --------------------------------------------------------- modes in general
@pytest.mark.parametrize("mode", GAME_MODES)
def test_mode_presets(mode):
    info = GAME_MODES[mode]
    rules = game_rules(mode, table_min=5)
    assert rules.table_min == 5
    assert Rules.from_dict({"game_mode": mode, "table_min": 5}) == rules
    assert Rules.from_dict(rules.to_dict()) == rules
    assert basic_strategy_key(rules) == info.strategy in PLAY_STRATEGIES
    hash(rules)


def test_bad_modes_and_combinations():
    with pytest.raises(ValueError, match="Unknown game mode"):
        Rules.from_dict({"game_mode": "nope"})
    with pytest.raises(ValueError, match="dealer_peeks"):
        game_rules("switch", dealer_peeks=False)
    with pytest.raises(ValueError, match="early surrender"):
        game_rules("switch", surrender="early")


def test_plain_play_strategies_work_in_every_mode():
    """The extra questions default to 'no', so old strategies keep working."""
    for mode in GAME_MODES:
        for key in PLAY_STRATEGIES:
            if key.startswith("__") or key == "optimal":  # it refuses rules it doesn't model
                continue
            rules = game_rules(mode, double_rescue=True)
            table = Table(rules, 2, random.Random(3))
            policy = create_play(key, random.Random(4))
            for _ in range(150):
                play_round(table, [10, 10], [policy] * 2)


@pytest.mark.parametrize("mode", ["free_bet", "spanish_21", "switch"])
@pytest.mark.parametrize("seed", range(3))
def test_random_play_keeps_the_books_straight(mode, seed):
    rng = random.Random(f"{mode}{seed}")
    for _ in range(12):
        rules = game_rules(
            mode,
            num_decks=rng.choice([1, 6]),
            penetration=rng.choice([0.75, 1.0]),
            dealer_hits_soft_17=rng.random() < 0.5,
            surrender=rng.choice(["none", "late"] + ["early"] * (mode != "switch")),
            double_rescue=rng.random() < 0.5,
            double_any_cards=rng.random() < 0.5,
        )
        seats = rng.choice([1, 3])
        table = Table(rules, seats, random.Random(rng.random()), suited=True)
        funds = [rng.choice([20, 35, 1000]) for _ in range(seats)]
        for _ in range(40):
            res = play_round(table, [10] * seats, [lambda d: rng.choice(d.legal)] * seats, funds)
            cards = list(zip(res.dealer_cards, res.dealer_suits, strict=True))
            for seat, fund in zip(res.seats, funds, strict=True):
                assert seat.net == pytest.approx(sum(h.net for h in seat.hands) + seat.insurance_net)
                assert -seat.wagered - 1e-9 <= seat.net
                assert seat.wagered <= fund + 1e-9
                assert len(seat.hands) <= rules.max_split_hands * rules.hands_per_seat
                for h in seat.hands:
                    assert 0 <= h.free_bet <= h.bet and h.net >= -(h.bet - h.free_bet)
                    cards += zip(h.cards, h.suits, strict=True)
            # No card (rank and suit) appears more often than the shoe holds it.
            assert max(collections.Counter(cards).values()) <= rules.num_decks


# ------------------------------------------------------------- house edges
@pytest.mark.parametrize(
    "rules,low,high",
    [
        # published: about -1.04%, -0.78%; no source with these exact rules for Switch
        (FREE, -0.028, 0.007),
        (SPANISH, -0.026, 0.010),
        (SWITCH, -0.024, 0.013),
        (Rules(surrender="early"), -0.014, 0.018),
    ],
    ids=["free_bet", "spanish_21", "switch", "early_surrender"],
)
def test_house_edge_is_in_range(rules, low, high):
    """Wide bands (about four standard errors): they catch payout mistakes, which
    move the edge by whole percents. README section 11 has long runs."""
    table = Table(rules, 1, random.Random(99))
    policy = create_play(basic_strategy_key(rules))
    net = bet = 0.0
    for _ in range(60_000):
        seat = play_round(table, [1], [policy]).seats[0]
        net += seat.net
        bet += seat.initial_bet
    assert low < net / bet < high


def test_the_right_strategy_beats_plain_basic_strategy():
    settings = SessionSettings(rounds=2500, sessions=8, bankroll=1e6, seed=1)
    for mode in ("free_bet", "spanish_21", "switch"):
        rules = game_rules(mode)

        def edge(key, rules=rules):
            runs = [run_session(rules, settings, Candidate("c", play={"type": key}), i) for i in range(8)]
            return sum(s.net for s in runs) / sum(s.initial_bet_total for s in runs)

        assert edge(basic_strategy_key(rules)) > edge("basic")


def test_switch_session_bets_both_hands_and_ends_when_it_cannot():
    settings = SessionSettings(rounds=500, sessions=1, bankroll=100, seed=2)
    res = run_session(SWITCH, settings, Candidate("c", play={"type": "switch_basic"}), 0, record_log=True)
    assert res.initial_bet_total == 20 * res.hands
    assert res.ruined == (res.final < 20)
    assert min(res.path) >= 0
