"""Play a saved, trained policy as an ordinary play strategy.

``blackjack_sim.rl`` trains policies and saves them (``save_agent``,
``save_sb3``) as a small JSON file. This module turns such a file back into a
:class:`PlayStrategy`, so it can be compared with basic strategy in any
experiment. Two kinds of file exist:

* ``"table"``: a lookup table. It needs neither gymnasium nor numpy to play.
* ``"sb3"``: a pointer to a Stable-Baselines3 model saved next to the file.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from ...engine import Action, Decision
from ..base import Param, PlayStrategy
from ..registry import register_play
from .basic import BasicStrategy

FORMAT = "blackjack-sim-policy"
VERSION = 1
BUNDLED = Path(__file__).parent / "policies"

# One letter per action in the table files.
CODES: dict[str, Action] = {
    "S": Action.STAND,
    "H": Action.HIT,
    "D": Action.DOUBLE,
    "P": Action.SPLIT,
    "R": Action.SURRENDER,
}

# Returns None when the policy has no answer for this decision.
Policy = Callable[[Decision], "Action | None"]


def decision_key(d: Decision) -> str:
    """The table's state: total, soft, pair, upcard, first two cards, split hand.

    The same fields, in the same order, as ``rl.agents.state_key``."""
    h = d.hand
    fields = (h.total, h.is_soft, h.is_pair, d.dealer_value, len(h.cards) == 2, d.num_hands > 1)
    return ",".join(str(int(f)) for f in fields)


class TablePolicy:
    """For each state, the actions from best to worst; plays the best legal one."""

    def __init__(self, states: dict[str, str]) -> None:
        try:
            self.states = {k: tuple(CODES[c] for c in codes) for k, codes in states.items()}
        except KeyError as e:
            raise ValueError(f"unknown action code {e}") from None

    def __call__(self, d: Decision) -> Action | None:
        if d.kind == "play":
            for action in self.states.get(decision_key(d), ()):
                if action in d.legal:
                    return action
        return None


def load_policy(path: str | Path) -> Policy:
    """Load a saved policy. A bare name such as ``monte_carlo`` is one that
    ships with the package; anything else is a path to a ``.json`` file."""
    path = Path(path)
    if path.suffix != ".json":
        if path.name != str(path) or not (BUNDLED / f"{path}.json").exists():
            names = sorted(p.stem for p in BUNDLED.glob("*.json"))
            raise ValueError(f"policy {str(path)!r} is neither a .json file nor one of {names}")
        path = BUNDLED / f"{path}.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        raise ValueError(f"policy file {str(path)!r} not found") from None
    return _load(path.resolve(), stamp)


@lru_cache(maxsize=16)  # a strategy is built for every session
def _load(path: Path, stamp: int) -> Policy:
    try:
        data = json.loads(path.read_text())
    except ValueError as e:
        raise ValueError(f"{path.name} is not valid JSON: {e}") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("version") != VERSION:
        raise ValueError(f"{path.name} is not a version {VERSION} {FORMAT} file")
    if data.get("kind") == "table":
        return TablePolicy(data["states"])
    if data.get("kind") == "sb3":
        try:
            from ...rl.policies import SB3Policy
        except ImportError as e:
            raise ValueError(f"{path.name} needs the optional 'gymnasium' package ({e})") from None
        return SB3Policy.load(data, path.parent)
    raise ValueError(f"{path.name}: unknown policy kind {data.get('kind')!r}")


@register_play
class TrainedStrategy(PlayStrategy):
    key = "trained"
    label = "Trained policy (RL)"
    description = (
        "Play a policy trained with blackjack_sim.rl and saved to a file. Where the policy has no "
        "answer (a hand it never met in training), basic strategy decides."
    )
    params = (
        Param("policy", str, "monte_carlo", "Path to a saved policy (.json), or the name of a bundled one."),
    )

    def validate(self) -> None:
        self._policy = load_policy(self.policy)
        self._fallback = BasicStrategy()

    def play(self, d: Decision) -> Action:
        action = self._policy(d)
        return self._fallback.play(d) if action is None else action

    def take_insurance(self, d: Decision) -> bool:
        return self._policy(d) is Action.INSURANCE
