import json
import random

import pytest

from blackjack_sim.engine import Action, Hand, Rules, Shoe
from blackjack_sim.engine.table import Decision
from blackjack_sim.simulation import Candidate, ExperimentConfig, SessionSettings, run_experiment
from blackjack_sim.strategies import create_play
from blackjack_sim.strategies.play.trained import BUNDLED, decision_key

HSD = (Action.STAND, Action.HIT, Action.DOUBLE)


def decision(cards, up, legal=HSD, kind="play", num_hands=1):
    hand = Hand(10)
    for c in cards:
        hand.add(c)
    return Decision(kind, 0, 0, hand, num_hands, up, legal, Rules(), Shoe(6, 0.75, random.Random(0)))


def table_file(tmp_path, states, **overrides):
    path = tmp_path / "p.json"
    data = {"format": "blackjack-sim-policy", "version": 1, "kind": "table", "states": states, **overrides}
    path.write_text(json.dumps(data))
    return str(path)


def trained(path):
    return create_play({"type": "trained", "params": {"policy": str(path)}})


# ------------------------------------------------------------------ tables
def test_plays_the_best_legal_action(tmp_path):
    d = decision([5, 6], 6)
    assert decision_key(d) == "11,0,0,6,1,0"
    strat = trained(table_file(tmp_path, {"11,0,0,6,1,0": "PSDH"}))
    assert strat(d) is Action.STAND
    assert strat(decision([5, 6], 6, (Action.HIT, Action.DOUBLE))) is Action.DOUBLE


def test_unknown_states_fall_back_to_basic_strategy(tmp_path):
    strat = trained(table_file(tmp_path, {}))
    assert strat(decision([5, 6], 6)) is Action.DOUBLE
    assert strat(decision([10, 6], 10)) is Action.HIT


def test_a_table_never_insures(tmp_path):
    legal = (Action.INSURANCE, Action.NO_INSURANCE)
    strat = trained(table_file(tmp_path, {}))
    assert strat(decision([10, 9], 1, legal, "insurance")) is Action.NO_INSURANCE


def test_bad_policies_are_rejected(tmp_path):
    bad = [
        "no_such_policy",
        tmp_path / "missing.json",
        table_file(tmp_path, {}, version=99),
    ]
    for path in bad:
        with pytest.raises(ValueError):
            trained(path)
    with pytest.raises(ValueError, match="kind"):
        trained(table_file(tmp_path, {}, kind="oracle"))
    with pytest.raises(ValueError, match="action code"):
        trained(table_file(tmp_path, {"11,0,0,6,1,0": "SX"}))
    (tmp_path / "p.json").write_text("{nope")
    with pytest.raises(ValueError, match="JSON"):
        trained(tmp_path / "p.json")


def test_a_changed_file_is_reloaded(tmp_path):
    import os

    d = decision([5, 6], 6)
    path = table_file(tmp_path, {"11,0,0,6,1,0": "S"})
    assert trained(path)(d) is Action.STAND
    table_file(tmp_path, {"11,0,0,6,1,0": "H"})
    os.utime(path, ns=(1, 1))
    assert trained(path)(d) is Action.HIT


# ------------------------------------------------------- in the experiment suite
def test_bundled_policy_plays_close_to_basic_strategy():
    data = json.loads((BUNDLED / "monte_carlo.json").read_text())
    config = ExperimentConfig(
        rules=Rules.from_dict(data["info"]["rules"]),
        session=SessionSettings(rounds=500, sessions=60, bankroll=100_000),
        candidates=[
            Candidate("trained", play={"type": "trained", "params": {}}),
            Candidate("basic"),
            Candidate("mimic", play={"type": "mimic_dealer", "params": {}}),
        ],
    )
    result = run_experiment(config, workers=2)
    edge = {c.name: c.summary["edge_pct"] for c in result.candidates}
    assert edge["trained"] > edge["mimic"] + 2
    assert abs(edge["trained"] - edge["basic"]) < 2


def test_example_config_runs():
    config = ExperimentConfig.load("configs/trained_policy.json")
    assert "trained" in {c.play["type"] for c in config.candidates}
    config.session.sessions, config.session.rounds = 2, 50
    assert len(run_experiment(config).candidates) == len(config.candidates)


# ------------------------------------------------------------ saving from rl/
def test_saved_agent_plays_like_the_agent(tmp_path):
    pytest.importorskip("gymnasium")
    from blackjack_sim.rl import BlackjackEnv, QLearningAgent, save_agent
    from blackjack_sim.rl.agents import state_key

    env = BlackjackEnv(rules={"surrender": "late"})
    agent = QLearningAgent(env.action_space.n, seed=0)
    agent.train(env, 20_000, seed=0)
    save_agent(agent, tmp_path / "agent.json", env, note="test")
    data = json.loads((tmp_path / "agent.json").read_text())
    assert data["info"]["note"] == "test" and data["info"]["rules"]["surrender"] == "late"

    strat = trained(tmp_path / "agent.json")
    checked = 0
    obs, info = env.reset(seed=1)
    for _ in range(3_000):
        done = False
        while not done:
            action = agent.act(obs, info)
            if env.decision is not None:
                key = state_key(obs)
                assert decision_key(env.decision) == ",".join(map(str, map(int, key)))
                if key in agent.n and all(agent.n[key][info["action_mask"]]):
                    checked += 1
                    assert strat(env.decision) is env.actions[action]
            obs, _, done, _, info = env.step(action)
        obs, info = env.reset()
    assert checked > 1_000

    with pytest.raises(ValueError, match="json"):
        save_agent(agent, tmp_path / "agent.txt", env)
    with pytest.raises(ValueError, match="insurance"):
        save_agent(agent, tmp_path / "agent.json", BlackjackEnv(offer_insurance=True))


class FakeModel:
    """Stands in for a Stable-Baselines3 model."""

    def __init__(self, action):
        self.action, self.seen = action, []

    def predict(self, obs, deterministic=False):
        self.seen.append(obs)
        return self.action, None


def test_sb3_policy_sees_the_env_observation():
    np = pytest.importorskip("numpy")
    pytest.importorskip("gymnasium")
    from blackjack_sim.rl import BlackjackEnv
    from blackjack_sim.rl.policies import SB3Policy

    env = BlackjackEnv(offer_insurance=True, shoe_composition=True)
    data = {"actions": [a.value for a in env.actions], "count_system": "Hi-Lo",
            "shoe_composition": True, "max_hands": 4}
    model = FakeModel(np.int64(env.actions.index(Action.SURRENDER)))  # never legal here
    policy = SB3Policy(model, data)
    obs, info = env.reset(seed=3)
    insured = 0
    for _ in range(400):
        done = False
        while not done:
            if env.decision is not None:
                action = policy(env.decision)
                insurance = env.decision.kind == "insurance"
                insured += insurance
                assert action is (Action.NO_INSURANCE if insurance else Action.STAND)
                seen = model.seen[-1]
                assert seen.keys() == obs.keys()
                assert all(np.array_equal(seen[k], obs[k]) for k in obs)
            obs, _, done, _, info = env.step(0)
        obs, info = env.reset()
    assert insured

    no_insurance = SB3Policy(model, {**data, "actions": data["actions"][:5]})
    legal = (Action.INSURANCE, Action.NO_INSURANCE)
    assert no_insurance(decision([10, 9], 1, legal, "insurance")) is Action.NO_INSURANCE


@pytest.mark.parametrize(("package", "algo"), [("stable_baselines3", "PPO"), ("sb3_contrib", "MaskablePPO")])
def test_real_sb3_model_round_trip(tmp_path, package, algo):
    module = pytest.importorskip(package)
    from blackjack_sim.rl import BlackjackEnv, save_sb3

    env = BlackjackEnv(offer_insurance=True)
    model = getattr(module, algo)("MultiInputPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0)
    model.learn(128)
    save_sb3(model, tmp_path / "model.json", env)
    strat = trained(tmp_path / "model.json")
    config = ExperimentConfig(
        session=SessionSettings(rounds=100, sessions=1),
        candidates=[Candidate("sb3", play={"type": "trained", "params": strat.config()})],
    )
    assert run_experiment(config)["sb3"].summary["avg_hands"] > 0
