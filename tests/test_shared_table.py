"""Several profiles at one table (simulation.shared_table and its callers)."""

import pytest

from blackjack_sim import Candidate, ExperimentConfig, Rules, SessionSettings, run_experiment, run_session
from blackjack_sim import playground as pg
from blackjack_sim.engine import game_rules
from blackjack_sim.simulation import run_shared_session

FLAT = Candidate("flat")
FLAT20 = Candidate("flat20", bet={"type": "flat", "params": {"unit": 20}})
MART = Candidate("mart", bet={"type": "martingale", "params": {"unit": 10}})
COUNTER = Candidate("counter", play={"type": "basic", "params": {"deviations": True}}, bet={"type": "count_spread"})
RANDOM = Candidate("random", play={"type": "random"})


@pytest.mark.parametrize("cand", [FLAT, MART, COUNTER, RANDOM], ids=lambda c: c.name)
@pytest.mark.parametrize("extra", [{}, {"win_target": 100, "stop_loss": 100}, {"bankroll": 60}])
def test_one_profile_matches_a_normal_session(cand, extra):
    settings = SessionSettings(**{"rounds": 300, "seed": 4, "other_players": 2, **extra})
    for i in range(3):
        alone = run_session(Rules(), settings, cand, i, record_log=True)
        assert run_shared_session(Rules(), settings, [cand], i, record_log=True) == [alone]


SIDE = Candidate("side", side_bets={"21+3": 5, "perfect_pairs": 5})
SWITCH = Candidate("switch", play={"type": "switch_basic"}, side_bets={"21+3": 5})


@pytest.mark.parametrize("mode, cand", [("standard", SIDE), ("switch", SWITCH), ("spanish_21", SIDE), ("free_bet", MART)])
@pytest.mark.parametrize("bankroll", [60, 1000])
def test_one_profile_matches_a_normal_session_in_every_game(mode, cand, bankroll):
    settings = SessionSettings(rounds=300, seed=4, other_players=1, bankroll=bankroll)
    for i in range(3):
        alone = run_session(game_rules(mode), settings, cand, i, record_log=True)
        assert run_shared_session(game_rules(mode), settings, [cand], i, record_log=True) == [alone]


def test_side_bets_only_touch_the_player_who_placed_them():
    settings = SessionSettings(rounds=200, seed=6, bankroll=1e6)
    plain, side = run_shared_session(Rules(), settings, [FLAT, SIDE])
    assert plain.side_net == 0 and side.side_bets["21+3"][:2] == [200, 1000]
    assert plain.path == run_shared_session(Rules(), settings, [FLAT, FLAT])[0].path


def test_everyone_faces_the_same_dealer():
    settings = SessionSettings(rounds=200, bankroll=1e6, seed=2)
    a, b, c = run_shared_session(Rules(), settings, [FLAT, FLAT20, COUNTER], record_log=True)
    assert len(a.log) == len(b.log) == len(c.log) == 200
    for rows in zip(a.log, b.log, c.log):
        assert len({(r["round"], r["shuffled"], r["true_count"], r["dealer"]) for r in rows}) == 1
    # Same shoe, but each seat gets its own cards.
    assert [r["player"] for r in a.log] != [r["player"] for r in b.log]


def test_a_seat_that_leaves_does_not_stop_the_others():
    settings = SessionSettings(rounds=400, bankroll=100, seed=1)
    quitter, stayer = Candidate("big", bet={"type": "flat", "params": {"unit": 100}}), FLAT
    big, small = run_shared_session(Rules(), settings, [quitter, stayer])
    assert big.ruined and big.rounds < small.rounds
    for s in (big, small):
        assert s.rounds == 400 or s.ruined
        assert (s.final < 10) == s.ruined


def test_copies_of_a_random_strategy_choose_independently():
    settings = SessionSettings(rounds=1, seed=1, bankroll=1e6)
    twins = Candidate("a", bet={"type": "random"}), Candidate("b", bet={"type": "random"})
    pairs = [[s.max_bet for s in run_shared_session(Rules(), settings, twins, i)] for i in range(20)]
    assert any(x != y for x, y in pairs)


def config(**session):
    settings = SessionSettings(**{"rounds": 100, "sessions": 6, "seed": 1, "shared_table": True, **session})
    return ExperimentConfig(Rules(), settings, [FLAT, MART, COUNTER])


def test_experiment_seats_everyone_together_in_any_number_of_processes():
    cfg = config()
    calls = []
    serial = run_experiment(cfg, workers=1, chunk_size=4, progress=lambda *a: calls.append(a))
    parallel = run_experiment(cfg, workers=2, chunk_size=2)
    assert calls == [(12, 18), (18, 18)]
    expected = [run_shared_session(cfg.rules, cfg.session, cfg.candidates, i) for i in range(6)]
    for ci in range(3):
        paths = [s.path for s in serial.candidates[ci].sessions]
        assert paths == [s.path for s in parallel.candidates[ci].sessions]
        assert paths == [table[ci].path for table in expected]
    assert serial["flat"].sessions[0].log[0]["dealer"] == serial["mart"].sessions[0].log[0]["dealer"]


def test_setting_survives_json_and_seats_are_limited():
    assert ExperimentConfig.from_dict(config().to_dict()).session.shared_table is True
    config(other_players=4).validate()
    with pytest.raises(ValueError, match="7 seats"):
        config(other_players=5).validate()
    config(other_players=5, shared_table=False).validate()


BET = """
from blackjack_sim.strategies import BetStrategy

class Double(BetStrategy):
    def bet(self, ctx):
        return 2 * ctx.rules.table_min
"""


def test_lab_seats_the_baseline_at_your_table():
    session = {"rounds": 30, "sessions": 4, "seed": 3, "shared_table": True, "bankroll": 1e5}
    calls = []
    out = pg.run(BET, {"session": session}, lambda *a: calls.append(a))
    assert [c["summary"]["sessions"] for c in out["candidates"]] == [4, 4]
    assert calls[-1] == (8, 8)
    assert sum(r["base_net"] for r in out["log"]) == pytest.approx(out["candidates"][1]["nets"][0])
    assert out["comparison"]["diff_pct"] is not None

    alone = pg.run(BET, {"session": session, "compare": False})
    assert alone["comparison"] is None and "base_net" not in alone["log"][0]
    assert "base_net" not in pg.run(BET, {"session": {**session, "shared_table": False}})["log"][0]
    with pytest.raises(ValueError, match="7 seats"):
        pg.run(BET, {"session": {**session, "other_players": 6}})


def test_a_shared_table_never_replays_cards():
    cfg = config()
    cfg.candidates = [FLAT, FLAT20, MART]  # the same play strategy: they would share cards apart
    a, b = (run_experiment(cfg, share_cards=share) for share in (True, False))
    assert [c.sessions for c in a.candidates] == [c.sessions for c in b.candidates]
    assert a.candidates[0].sessions[1:] == [
        run_shared_session(cfg.rules, cfg.session, cfg.candidates, i)[0] for i in range(1, cfg.session.sessions)
    ]
