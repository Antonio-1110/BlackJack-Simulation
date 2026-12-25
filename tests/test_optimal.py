"""The optimal-strategy calculator, against charts, known values and simulation."""

import random

import pytest

from blackjack_sim.__main__ import main
from blackjack_sim.engine import Action, Decision, Hand, Rules, Table, game_rules, play_round
from blackjack_sim.optimal import UPCARDS, Calculator, Chart, optimal_chart
from blackjack_sim.strategies import create_play
from blackjack_sim.strategies.play.basic import chart_for

H, S, D, P, R = Action.HIT, Action.STAND, Action.DOUBLE, Action.SPLIT, Action.SURRENDER


def basic_policy(rules):
    strategy, table = create_play("basic"), Table(rules, 1, random.Random(0))

    def policy(cards, up, legal, is_split):
        hand = Hand(1.0, int(is_split))
        for c in cards:
            hand.add(c)
        return strategy(Decision("play", 0, 0, hand, 1, up, legal, rules, table.shoe))

    return policy


def printed_code(rules, kind, row, up):
    """The printed chart's cell in the calculator's notation."""
    chart = chart_for(rules.num_decks)
    h17, das = rules.dealer_hits_soft_17, rules.double_after_split
    if kind == "pair":
        code = chart.code("pair", row, up, h17, das)
        if code == "P" or (code == "Ph" and das):
            return "P"
        if code == "Rp":
            return "Rp" if rules.surrender == "late" else "P"
        if code in ("-", "Ph"):
            total, soft = (12, True) if row == 1 else (2 * row, False)
            return printed_code(rules, "soft" if soft else "hard", total, up)
    elif kind == "soft" and row >= 20 or row >= 18 and kind == "hard":
        code = "S"
    elif kind == "hard" and row < 8:
        code = "H"
    else:
        code = chart.code(kind, row, up, h17, das)
    return code[1].upper() if code in ("Rh", "Rs") and rules.surrender == "none" else code


@pytest.mark.parametrize("rules", [
    Rules(num_decks=6),
    Rules(num_decks=6, dealer_hits_soft_17=True, surrender="late"),
    Rules(num_decks=2, double_after_split=False),
], ids=["6D S17", "6D H17 LS", "2D S17 noDAS"])
def test_reproduces_the_printed_charts(rules):
    differences = [
        (kind, row, up, code, printed_code(rules, kind, row, up))
        for kind, rows in optimal_chart(rules).rows().items()
        for row, codes in rows.items()
        for up, code in zip(UPCARDS, codes)
        if code != printed_code(rules, kind, row, up)
    ]
    assert differences == []


def test_single_deck_chart_plays_as_well_as_the_computed_one():
    rules = Rules(num_decks=1)
    basic = Calculator(rules, policy=basic_policy(rules)).edge()
    best = optimal_chart(rules).edge()
    assert basic <= best + 1e-12
    assert best - basic < 1e-5


def test_edge_of_the_standard_game():
    chart = optimal_chart(Rules(num_decks=6))
    # Published for 6 decks, S17, DAS, split to 4 hands: about -0.40%.
    assert chart.edge() == pytest.approx(-0.0041, abs=0.0002)
    assert chart.edge() < chart.calculator.edge() < 0


def test_dealer_probabilities():
    calc = Calculator(Rules(num_decks=8))
    for up in UPCARDS:
        probs = calc.dealer_probabilities(up)
        assert sum(probs.values()) == pytest.approx(1)
    assert calc.dealer_probabilities(6)["bust"] == pytest.approx(0.4229, abs=0.002)
    assert calc.dealer_probabilities(1)["blackjack"] == pytest.approx(128 / 415)
    # A shoe of nothing but tens and one six is certain: 6 + 10 + 10 busts.
    tens = Calculator(shoe=[0] * 6 + [1, 0, 0, 0, 20])
    assert tens.dealer_probabilities(6)["bust"] == pytest.approx(1)


def test_values_that_can_be_worked_out_by_hand():
    # Only tens left: 20 v 10 always pushes, doubling 11 v 10 always wins two bets.
    assert Calculator(shoe=[0] * 10 + [40]).action_evs((10, 10), 10)[S] == pytest.approx(0)
    evs = Calculator(shoe=[0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 40]).action_evs((2, 9), 10)
    assert evs[D] == pytest.approx(2) and evs[H] == pytest.approx(1)
    assert Calculator(Rules(surrender="late")).action_evs((10, 6), 10)[R] == pytest.approx(-0.5)
    # 6 decks, ace up, player holds two nines: 96 tens among 309 cards.
    assert Calculator().insurance_ev((9, 9)) == pytest.approx(3 * 96 / 309 - 1)


def test_no_hole_card_changes():
    """Doubles and splits lose to a dealer blackjack too, so do fewer of them.
    With original bets only, play is the same as with a peek."""
    europe = optimal_chart(Rules(dealer_peeks=False))
    assert europe.code("hard", 11, 10) == "H"
    assert europe.code("pair", 8, 10) == "H"
    assert europe.code("pair", 1, 1) == "H"
    peek = optimal_chart(Rules())
    obo = optimal_chart(Rules(dealer_peeks=False, no_peek_original_bets_only=True))
    for cell in (("hard", 11, 10), ("pair", 8, 10), ("pair", 1, 1)):
        assert obo.code(*cell) == peek.code(*cell)


def test_charlie_makes_card_count_matter():
    chart = optimal_chart(Rules(charlie_cards=5))
    assert chart.action((10, 4), 6, (H, S)) is S
    assert chart.action((2, 3, 4, 5), 6, (H, S)) is H  # one more card wins if it doesn't bust


def test_exact_cards_can_beat_the_total():
    rules = Rules(num_decks=1)
    chart = optimal_chart(rules)
    legal = (S, H, D)
    # The textbook single-deck example: 12 v 4 stands, but not when it is 10,2.
    assert chart.action((7, 5), 4, legal, exact=True) is S
    assert chart.action((10, 2), 4, legal, exact=True) is H
    assert chart.action((10, 2), 4, legal) is S


def test_unmodelled_rules_are_refused():
    with pytest.raises(ValueError, match="without a policy"):
        Chart(Calculator(policy=lambda *a: S))
    rules = Rules()
    object.__setattr__(rules, "surrender", "early")
    with pytest.raises(ValueError, match="doesn't model"):
        Calculator(rules)
    for mode in ("free_bet", "spanish_21", "switch"):
        with pytest.raises(ValueError, match="doesn't model"):
            optimal_chart(game_rules(mode))


def test_side_bet_paytables_do_not_matter():
    rules = Rules(side_bet_paytables={"21+3": "100-40-30-10-5"})
    assert optimal_chart(rules) is optimal_chart(Rules())


@pytest.mark.parametrize("exact", [False, True])
def test_simulation_agrees_with_the_exact_edge(exact):
    """An exotic game no printed chart covers, dealt from a fresh deck each round."""
    rules = Rules(
        num_decks=1, continuous_shuffle=True, dealer_peeks=False, charlie_cards=5, surrender="late",
        resplit_aces=True, hit_split_aces=True, blackjack_payout=1.2,
    )
    chart = optimal_chart(rules)
    expected = chart.calculator.edge() if exact else chart.edge()
    strategy = create_play({"type": "optimal", "params": {"exact_cards": exact}})
    table = Table(rules, 1, random.Random(11))
    n, total, squares = 60_000, 0.0, 0.0
    for _ in range(n):
        net = play_round(table, [1.0], [strategy]).seats[0].net
        total += net
        squares += net * net
    mean = total / n
    error = ((squares / n - mean * mean) / n) ** 0.5
    assert abs(mean - expected) < 3.5 * error


def test_cli_prints_the_chart(capsys):
    assert main(["optimal", "--decks", "1"]) == 0
    out = capsys.readouterr().out
    assert "A,A" in out and "Player edge: 0.142% with this chart, 0.181%" in out
