"""Save trained policies so the ``trained`` play strategy can use them.

See :mod:`blackjack_sim.strategies.play.trained` for the file format and for
loading.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..engine import Action, Decision
from ..engine.counting import get_system
from ..strategies.play.trained import CODES, FORMAT, VERSION
from .agents import QLearningAgent
from .env import BlackjackEnv, encode_decision

_LETTERS = {action: code for code, action in CODES.items()}


def save_agent(agent: QLearningAgent, path: str | Path, env: BlackjackEnv, **info: Any) -> None:
    """Save a tabular agent trained on ``env``. ``info`` is stored as a note.

    Each state keeps the actions tried in training, best first, so the policy
    still has an answer where its favourite is not legal.
    """
    env = env.unwrapped
    if env.offer_insurance:
        raise ValueError("QLearningAgent can't tell insurance decisions apart; train with offer_insurance=False")
    states = {}
    for key in sorted(agent.q):
        q, tried = agent.q[key], agent.n[key]
        order = sorted(np.flatnonzero(tried), key=lambda i: -q[i])
        if order:
            states[",".join(map(str, map(int, key)))] = "".join(_LETTERS[env.actions[i]] for i in order)
    _write(path, {"kind": "table", "info": {"rules": env.rules.to_dict(), **info}, "states": states})


def save_sb3(model, path: str | Path, env: BlackjackEnv, **info: Any) -> None:
    """Save a Stable-Baselines3 (or sb3-contrib) model trained on ``env``.

    Writes ``path`` (``.json``) with the settings needed to rebuild the
    observations, and the model itself next to it as ``.zip``.
    """
    env = env.unwrapped
    path = Path(path)
    model_path = path.with_suffix(".zip")
    model.save(model_path)
    _write(path, {
        "kind": "sb3",
        "info": {"rules": env.rules.to_dict(), **info},
        "algo": type(model).__name__,
        "model": model_path.name,
        "actions": [a.value for a in env.actions],
        "count_system": env.count_system.name,
        "shoe_composition": env.shoe_composition,
        "max_hands": env.rules.max_split_hands,
    })


def _write(path: str | Path, data: dict[str, Any]) -> None:
    if Path(path).suffix != ".json":
        raise ValueError("policy files must end in .json")
    Path(path).write_text(json.dumps({"format": FORMAT, "version": VERSION, **data}, indent=1) + "\n")


class SB3Policy:
    """A Stable-Baselines3 model answering engine decisions.

    It sees the observation the env would give, and an illegal choice becomes
    stand (or no insurance), as in the env it was trained on.
    """

    def __init__(self, model, data: dict[str, Any]) -> None:
        self.model = model
        self.actions = tuple(Action(a) for a in data["actions"])
        self.count_system = get_system(data["count_system"])
        self.shoe_composition = data["shoe_composition"]
        self.max_hands = data["max_hands"]
        self._maskable = "action_masks" in inspect.signature(model.predict).parameters

    @classmethod
    def load(cls, data: dict[str, Any], folder: Path) -> SB3Policy:
        """Loading a model runs pickled code: only open files you trust."""
        return cls(_algorithm(data["algo"]).load(folder / data["model"], device="cpu"), data)

    def __call__(self, d: Decision) -> Action:
        insurance = d.kind == "insurance"
        if insurance and Action.INSURANCE not in self.actions:
            return Action.NO_INSURANCE
        kwargs = {}
        if self._maskable:
            kwargs["action_masks"] = np.array([a in d.legal for a in self.actions])
        index, _ = self.model.predict(self.observation(d), deterministic=True, **kwargs)
        action = self.actions[int(index)]
        if action in d.legal:
            return action
        return Action.NO_INSURANCE if insurance else Action.STAND

    def observation(self, d: Decision) -> dict:
        obs = encode_decision(
            d.hand,
            d.dealer_value,
            num_hands=d.num_hands,
            insurance=d.kind == "insurance",
            true_count=self.count_system.true_count(d.shoe),
            max_hands=self.max_hands,
        )
        if self.shoe_composition:
            obs["seen"] = np.asarray(d.shoe.seen[1:], dtype=np.int64)
        return obs


def _algorithm(name: str):
    found = False
    for package in ("stable_baselines3", "sb3_contrib"):
        try:
            module = __import__(package)
        except ImportError:
            continue
        found = True
        if hasattr(module, name):
            return getattr(module, name)
    if found:
        raise ValueError(f"no installed Stable-Baselines3 package has the algorithm {name!r}")
    raise ValueError("this policy needs Stable-Baselines3: pip install stable-baselines3 (or sb3-contrib)")
