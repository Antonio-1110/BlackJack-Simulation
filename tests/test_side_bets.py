"""Suits in the shoe, and the 21+3 and Perfect Pairs side bets."""

import math
import random

import pytest

from blackjack_sim import playground as pg
from blackjack_sim.engine import Action, Rules, Shoe, Table, play_round
from blackjack_sim.engine.cards import CLUBS, DIAMONDS, HEARTS, SPADES
from blackjack_sim.engine.side_bets import classify_21_3, classify_perfect_pairs, resolve_paytable
from blackjack_sim.simulation import Candidate, ExperimentConfig, SessionSettings, run_experiment
from blackjack_sim.simulation.analysis import side_bet_edge
from blackjack_sim.simulation.session import run_session

A, J, Q, K = 1, 11, 12, 13
STAND = [lambda d: Action.NO_INSURANCE if d.kind == "insurance" else Action.STAND]


# ------------------------------------------------------------------- suits
def test_suits_do_not_change_the_ranks_dealt():
    for spanish in (False, True):
        plain = Shoe(1, 1.0, random.Random(5), spanish=spanish)
        suited = Shoe(1, 1.0, random.Random(5), spanish=spanish, suited=True)
        for i in range(150):  # several mid-round reshuffles
            if i % 20 == 0:
                plain.start_round()
                suited.start_round()
            assert plain.draw() == suited.draw()


def test_suited_shoe_holds_every_card_once_per_deck():
    shoe = Shoe(2, 1.0, random.Random(1), burn_cards=0, suited=True)
    drawn = [(shoe.draw(), shoe.last_suit) for _ in range(104)]
    assert len(set(drawn)) == 52 and all(drawn.count(c) == 2 for c in set(drawn))


def test_mid_round_reshuffle_leaves_out_the_exact_cards_on_the_table():
    shoe = Shoe(1, 1.0, random.Random(2), burn_cards=0, suited=True)
    for _ in range(40):
        shoe.draw()
    shoe.start_round()
    table = [(shoe.draw(), shoe.last_suit) for _ in range(12)]
    rest = [(shoe.draw(), shoe.last_suit) for _ in range(40)]
    assert len(set(table + rest)) == 52


def test_hands_only_carry_suits_when_the_shoe_deals_them():
    for suited in (False, True):
        table = Table(Rules(), 1, random.Random(3), suited=suited)
        res = play_round(table, [10], STAND)
        hand = res.seats[0].hands[0]
        assert len(hand.suits) == (len(hand.cards) if suited else 0)
        assert len(res.dealer_suits) == (len(res.dealer_cards) if suited else 0)


# ---------------------------------------------------------------- outcomes
@pytest.mark.parametrize(
    "cards,suits,up,up_suit,expected",
    [
        ((7, 7), (HEARTS, HEARTS), 7, HEARTS, "suited_trips"),
        ((7, 7), (HEARTS, SPADES), 7, HEARTS, "three_of_a_kind"),
        ((4, 6), (CLUBS, CLUBS), 5, CLUBS, "straight_flush"),
        ((4, 6), (CLUBS, CLUBS), 5, SPADES, "straight"),
        ((A, 3), (CLUBS, HEARTS), 2, SPADES, "straight"),
        ((K, A), (CLUBS, HEARTS), Q, SPADES, "straight"),
        ((K, A), (CLUBS, HEARTS), 2, SPADES, None),  # no wrapping around
        ((2, 9), (SPADES, SPADES), K, SPADES, "flush"),
        ((10, J), (SPADES, SPADES), J, HEARTS, None),
    ],
)
def test_21_plus_3(cards, suits, up, up_suit, expected):
    assert classify_21_3(cards, suits, up, up_suit) == expected


@pytest.mark.parametrize(
    "cards,suits,expected",
    [
        ((9, 9), (HEARTS, HEARTS), "perfect_pair"),
        ((9, 9), (HEARTS, DIAMONDS), "coloured_pair"),
        ((9, 9), (CLUBS, SPADES), "coloured_pair"),
        ((9, 9), (CLUBS, DIAMONDS), "mixed_pair"),
        ((K, Q), (CLUBS, CLUBS), None),
    ],
)
def test_perfect_pairs(cards, suits, expected):
    assert classify_perfect_pairs(cards, suits, 2, CLUBS) == expected


def test_side_bets_settle_apart_from_the_main_game():
    table = Table(Rules(), 1, random.Random(0), suited=True)
    table.prepare_round()
    # 9h 9h v 9h, dealer 9 + 10 = 19 beats 18
    table.shoe.stack([9, 9, 9, 10], [HEARTS] * 4)
    res = play_round(table, [10], STAND, [30], [{"21+3": 5, "perfect_pairs": 2}])
    seat = res.seats[0]
    assert seat.net == -10 and seat.wagered == 10
    assert [(s.name, s.outcome, s.net) for s in seat.side_bets] == [
        ("21+3", "suited_trips", 45), ("perfect_pairs", "perfect_pair", 50)]
    assert seat.side_net == 95


def test_side_bets_pay_even_when_the_dealer_has_blackjack():
    table = Table(Rules(insurance=False), 1, random.Random(0), suited=True)
    table.prepare_round()
    table.shoe.stack([Q, A, K, K], [CLUBS, HEARTS, CLUBS, CLUBS])
    seat = play_round(table, [10], STAND, side_bets=[{"21+3": 5}]).seats[0]
    assert seat.net == -10 and seat.side_net == 45


def test_side_bets_count_against_the_bankroll():
    table = Table(Rules(), 1, random.Random(0), suited=True)
    with pytest.raises(ValueError, match="exceeds bankroll"):
        play_round(table, [10], STAND, [12], [{"21+3": 5}])


def test_side_bets_need_a_suited_table():
    with pytest.raises(ValueError, match="suited"):
        play_round(Table(), [10], STAND, side_bets=[{"21+3": 5}])


# --------------------------------------------------------------- paytables
def test_paytables():
    assert resolve_paytable("21+3")["flush"] == 9
    assert resolve_paytable("21+3", "100-40-30-10-5")["suited_trips"] == 100
    assert resolve_paytable("21+3", {"flush": 7}) == {"flush": 7}
    for name, table in (("nope", None), ("21+3", "nope"), ("21+3", {"royal": 5}), ("21+3", {"flush": -1}), ("21+3", {})):
        with pytest.raises(ValueError):
            resolve_paytable(name, table)
    with pytest.raises(ValueError, match="paytable"):
        Rules(side_bet_paytables={"21+3": "nope"})
    custom = Rules(side_bet_paytables={"21+3": {"flush": 7}})
    assert Rules.from_dict(custom.to_dict()) == custom


def test_exact_edges_match_published_figures():
    six, eight = Rules(), Rules(num_decks=8)
    assert 100 * side_bet_edge("21+3", six) == pytest.approx(-3.24, abs=0.01)
    assert 100 * side_bet_edge("perfect_pairs", six) == pytest.approx(-6.11, abs=0.01)
    assert 100 * side_bet_edge("perfect_pairs", eight) == pytest.approx(-4.10, abs=0.01)


# ------------------------------------------------------------- experiments
SIDE = {"21+3": 5, "perfect_pairs": 5}


def _experiment(**kw):
    return run_experiment(ExperimentConfig(
        Rules(**kw), SessionSettings(rounds=1000, sessions=20, bankroll=1e6, seed=4),
        [Candidate("plain"), Candidate("side", side_bets=SIDE)],
    ))


def test_side_bets_leave_the_main_edge_alone_and_are_reported_apart():
    res = _experiment()
    plain, side = res["plain"], res["side"]
    # Same cards, same play: the main game is identical.
    assert side.summary["edge_pct"] == pytest.approx(plain.summary["edge_pct"])
    assert side.summary["edge_ci_low_pct"] == pytest.approx(plain.summary["edge_ci_low_pct"])
    assert res.compare("side", "plain")["diff_pct"] == pytest.approx(0)
    assert side.summary["mean_net"] == pytest.approx(
        plain.summary["mean_net"] + side.summary["side_mean_net"])
    assert "side_edge_pct" not in plain.summary

    rows = res.side_bet_rows()
    assert [(r["candidate"], r["side_bet"]) for r in rows] == [("side", "21+3"), ("side", "perfect_pairs")]
    for r in rows:
        assert r["rounds"] == 20_000 and r["wagered"] == 100_000
        # about 3.0 and 3.8 bets of standard deviation per round; four standard errors
        assert abs(r["edge_pct"] - r["exact_edge_pct"]) < 4 * 100 * 4 / math.sqrt(r["rounds"])


def test_side_bets_are_skipped_when_the_bankroll_runs_low():
    settings = SessionSettings(rounds=300, sessions=1, bankroll=40, seed=1)
    for i in range(10):
        res = run_session(Rules(), settings, Candidate("c", side_bets=SIDE), i, record_log=True)
        assert min(res.path) >= 0
        assert res.net == pytest.approx(res.main_net + res.side_net)


def test_bad_side_bets_are_rejected():
    for bad in ({"nope": 5}, {"21+3": -5}, {"21+3": "5"}):
        with pytest.raises(ValueError):
            ExperimentConfig(candidates=[Candidate("c", side_bets=bad)]).validate()


def test_side_bets_round_trip_and_export(tmp_path):
    from blackjack_sim.simulation.export import write_results

    cfg = ExperimentConfig(candidates=[Candidate("c", side_bets={"21+3": 5})],
                           session=SessionSettings(rounds=50, sessions=2, bankroll=1e4))
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    out = write_results(run_experiment(cfg), tmp_path)
    assert "21+3" in (out / "side_bets.csv").read_text()


def test_playground_picks_the_baseline_for_the_game_and_takes_side_bets():
    code = "class Mine(PlayStrategy):\n    def play(self, d):\n        return Action.STAND\n"
    code = "from blackjack_sim.engine import Action\nfrom blackjack_sim.strategies import PlayStrategy\n" + code
    settings = {"rules": {"game_mode": "switch"}, "session": {"rounds": 100, "sessions": 5, "bankroll": 1e5},
                "side_bets": {"21+3": 5}}
    out = pg.run(code, settings)
    yours, baseline = (c["summary"] for c in out["candidates"])
    assert "side_edge_pct" in yours and "side_edge_pct" not in baseline
    assert baseline["avg_bet"] == 20
