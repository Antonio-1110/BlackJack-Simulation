import math
import random

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from blackjack_sim.engine import HI_LO, Rules, Table  # noqa: E402
from blackjack_sim.rl import (  # noqa: E402
    BETTING_ENV_ID,
    BetStrategyAgent,
    BettingEnv,
    KellyCountAgent,
    evaluate_betting,
)
from blackjack_sim.simulation import Candidate, SessionSettings, run_session  # noqa: E402
from blackjack_sim.simulation.session import session_rngs  # noqa: E402

A, K = 1, 13


def stacked(cards, **kw):
    """An env whose next round deals ``cards``: player, dealer, player, hole, draws."""
    env = BettingEnv(**kw)
    env.reset(seed=0)
    env.table.shoe.stack(cards)
    return env


# ------------------------------------------------------------------ checker
@pytest.mark.filterwarnings("ignore:.*Box observation space.*")
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"shoe_composition": True, "bet_units": (0, 1, 5), "reward": "log", "count_system": "omega_ii"},
        {"rules": {"num_decks": 1, "burn_cards": 0}, "rounds": 20, "other_players": 2, "count_system": "ko"},
    ],
)
def test_env_checker(kwargs):
    check_env(BettingEnv(**kwargs), skip_render_check=True)


def test_switch_is_refused():
    with pytest.raises(ValueError, match="Switch"):
        BettingEnv({"game_mode": "switch"})


def test_registered():
    env = gym.make(BETTING_ENV_ID, rules={"num_decks": 2})
    assert env.unwrapped.rules.num_decks == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bet_units": ()},
        {"bet_units": (2, 1)},
        {"bet_units": (1, 1)},
        {"bet_units": (0.5, 1)},
        {"bet_units": (1, 1000)},
        {"bankroll": 5},
        {"rounds": 0},
        {"reward": "sharpe"},
        {"other_players": -1},
        {"count_system": "nope"},
    ],
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        BettingEnv(**kwargs)


# ------------------------------------------------------------------ rounds
def test_net_reward_is_in_units_of_the_starting_bankroll():
    env = stacked([K, 9, 9, 8], bet_units=(1, 5), bankroll=1000)  # 19 beats 17
    obs, reward, term, trunc, info = env.step(1)
    assert reward == pytest.approx(50 / 1000)
    assert info == {"bet": 50, "net": 50, "bankroll": 1050}
    assert obs["bankroll"][0] == pytest.approx(1.05)
    assert not term and not trunc


def test_log_reward():
    env = stacked([K, 9, 8, K], bet_units=(1, 5), bankroll=100, reward="log")  # 18 loses to 19
    _, reward, term, *_ = env.step(1)
    assert reward == pytest.approx(math.log(0.5)) and not term


def test_ruin_terminates_with_a_finite_log_reward():
    env = stacked([K, 9, 8, K], bet_units=(1, 50), bankroll=100, reward="log")
    _, reward, term, trunc, info = env.step(1)  # 500 is capped to the 100 left
    assert info["bet"] == 100 and info["bankroll"] == 0
    assert term and not trunc
    assert reward == pytest.approx(math.log(5 / 100))
    with pytest.raises(RuntimeError):
        env.step(0)


def test_sitting_out_costs_nothing_but_uses_cards():
    env = BettingEnv(bet_units=(0, 1), reward="log")
    env.reset(seed=0)
    dealt = env.table.shoe.dealt
    _, reward, *_, info = env.step(0)
    assert reward == 0 and info["bet"] == 0 and env.last_seat is None
    assert env.table.shoe.dealt > dealt


def test_round_limit_truncates_and_the_shoe_carries_over():
    env = BettingEnv(rounds=3)
    env.reset(seed=0)
    assert [env.step(0)[3] for _ in range(3)] == [False, False, True]
    dealt = env.table.shoe.dealt
    obs, _ = env.reset()
    assert env.table.shoe.dealt == dealt and obs["bankroll"][0] == 1
    obs, _ = env.reset(options={"shuffle": True})
    assert obs["running_count"][0] == 0


def test_observation_matches_the_shoe_after_the_shuffle():
    env = BettingEnv(rounds=400, shoe_composition=True, bankroll=1e6)
    obs, _ = env.reset(seed=1)
    shuffles = env.table.shoe.shuffles
    for _ in range(400):
        obs, *_ = env.step(0)
        shoe = env.table.shoe
        assert obs["true_count"][0] == pytest.approx(HI_LO.true_count(shoe), abs=1e-4)
        assert obs["seen"].tolist() == list(shoe.seen[1:])
        if shoe.shuffles > shuffles:  # the agent bets knowing the shoe is fresh
            shuffles = shoe.shuffles
            assert obs["running_count"][0] == 0 and obs["cards_remaining"][0] == 1
        assert env.observation_space.contains(obs)
    assert shuffles > 1


# ------------------------------------------------- agreement with run_session
@pytest.mark.parametrize(
    ("bet", "units", "bankroll"),
    [
        ({"type": "count_spread", "params": {"unit": 10, "max_units": 7}}, (1, 3, 5, 7), 1000),
        ({"type": "martingale", "params": {}}, (1, 2, 4, 8, 16, 32, 64, 100), 300),
        ({"type": "count_spread", "params": {"unit": 10, "max_units": 3, "wong_out_below": 0}}, (0, 1, 3), 500),
    ],
)
def test_matches_the_experiment_suite(bet, units, bankroll):
    """A bet strategy run through the env gives run_session's exact bankrolls."""
    rules = Rules(surrender="late")
    settings = SessionSettings(rounds=1500, bankroll=bankroll, other_players=1, seed=5)
    expected = run_session(rules, settings, Candidate("x", bet=bet))

    env = BettingEnv(rules, bet_units=units, bankroll=bankroll, rounds=1500, other_players=1)
    env.use_table(Table(rules, 2, session_rngs(5, 0)[0]))
    agent = BetStrategyAgent(env, bet)
    obs, info = env.reset()  # no seed: keeps the table
    path, done = [env.bankroll], False
    while not done:
        obs, r, term, trunc, info = env.step(agent.act(obs, info))
        agent.observe(r, info)
        path.append(info["bankroll"])
        done = term or trunc
    assert path == expected.path
    assert term == expected.ruined


# ------------------------------------------------------------ reproducibility
def rollout(seed, play="basic", n=300):
    env = BettingEnv(play=play, rounds=50)
    rng = random.Random(seed)
    obs, _ = env.reset(seed=seed)
    out = []
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(rng.randrange(env.action_space.n))
        out.append((float(obs["true_count"][0]), r))
        if term or trunc:
            env.reset()
    return out


@pytest.mark.parametrize("play", ["basic", "random"])
def test_seeded_reproducibility(play):
    assert rollout(7, play) == rollout(7, play)
    assert rollout(7, play) != rollout(8, play)


# ------------------------------------------------------------------ agents
def test_kelly_agent_picks_the_kelly_bet():
    env = BettingEnv(bet_units=(0, 1, 2, 3, 4, 5), bankroll=1000)
    obs, info = env.reset(seed=0)

    def bet(tc, **kw):
        agent = KellyCountAgent(env, **kw)
        agent.intercept, agent.slope, agent.variance = -0.005, 0.01, 1.0
        return env.bets[agent.act({**obs, "true_count": np.array([tc])}, info)]

    assert bet(0) == 0  # no edge: sit out
    assert bet(3.5) == 30  # 3% edge / variance 1 = 3% of 1000
    assert bet(4.5, fraction=0.5) == 20
    assert bet(40) == 50  # capped at the top level


def test_kelly_agent_learns_that_a_high_count_is_good():
    env = BettingEnv(rules={"num_decks": 1, "penetration": 0.8}, bankroll=1e6, rounds=10_000)
    agent = KellyCountAgent(env)
    agent.train(60_000, seed=0)
    assert agent.slope > 0.001
    assert 1.0 < agent.variance < 1.7


def test_evaluate_betting():
    env = BettingEnv(rounds=100, bankroll=100)
    res = evaluate_betting(BetStrategyAgent(env, "flat"), env, 40, seed=0)
    assert res.sessions == 40 and 0 < res.ruined < 1
    assert res == evaluate_betting(BetStrategyAgent(env, "flat"), env, 40, seed=0)
    assert "ruin" in str(res)
