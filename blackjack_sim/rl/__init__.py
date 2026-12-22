"""Reinforcement-learning interface: Gymnasium environments over the engine.

Needs the optional ``gymnasium`` dependency (``pip install -e ".[rl]"``).
Importing this package registers two envs, ``BlackjackSim-v0`` (play the hand)
and ``BlackjackSimBetting-v0`` (size the bet)::

    import gymnasium as gym
    import blackjack_sim.rl  # noqa: F401

    env = gym.make("BlackjackSim-v0", rules={"surrender": "late"})
"""

from gymnasium.envs.registration import register, registry

from .agents import BasicStrategyAgent, QLearningAgent, RandomAgent, evaluate
from .betting import BettingEnv
from .betting_agents import BetStrategyAgent, KellyCountAgent, evaluate_betting
from .env import INSURANCE_ACTIONS, PLAY_ACTIONS, BlackjackEnv, encode_decision
from .policies import save_agent, save_sb3

ENV_ID = "BlackjackSim-v0"
BETTING_ENV_ID = "BlackjackSimBetting-v0"

if ENV_ID not in registry:
    register(id=ENV_ID, entry_point="blackjack_sim.rl.env:BlackjackEnv")
if BETTING_ENV_ID not in registry:
    register(id=BETTING_ENV_ID, entry_point="blackjack_sim.rl.betting:BettingEnv")

__all__ = [
    "BETTING_ENV_ID",
    "ENV_ID",
    "INSURANCE_ACTIONS",
    "PLAY_ACTIONS",
    "BasicStrategyAgent",
    "BetStrategyAgent",
    "BettingEnv",
    "BlackjackEnv",
    "KellyCountAgent",
    "QLearningAgent",
    "RandomAgent",
    "encode_decision",
    "evaluate",
    "evaluate_betting",
    "save_agent",
    "save_sb3",
]
