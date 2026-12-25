"""A Gymnasium environment for bet sizing.

The agent picks the bet before each round; a fixed play strategy (basic
strategy by default) then plays the hand. Playing well only gets the house edge
close to zero. Betting more when the remaining cards favour the player is what
can turn it positive, so this is where there is something to learn.

One step is one round, and one episode is one *session*: it starts with
``bankroll`` and ends when the bankroll drops below the table minimum
(``terminated``) or after ``rounds`` rounds (``truncated``). ``rounds=1`` gives
one-round episodes. As in :class:`~.env.BlackjackEnv` the shoe carries over
between episodes unless ``reset`` gets a seed or ``options={"shuffle": True}``.

* **Observation**: a ``Dict`` of what a player knows before the deal (see
  :meth:`BettingEnv.encode`), after any shuffle that is due.
* **Action**: ``Discrete`` over :attr:`BettingEnv.bets`, fixed amounts within
  the table limits. A bet above the bankroll goes all in, as in the experiment
  suite, so every action is always allowed.
* **Reward**: ``"net"`` is the round's result divided by the starting bankroll,
  so an episode's return is the session's profit. Maximising it means betting
  the maximum on any edge, however small, with no regard for risk. ``"log"`` is
  the change in log bankroll, whose best policy is the Kelly bet.

Rounds are played exactly as in :func:`~blackjack_sim.simulation.run_session`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..engine import Rules, SeatResult, Table, basic_strategy_key, play_round
from ..engine.counting import get_system
from ..engine.table import Policy
from ..strategies import BetContext, create_play
from .env import TRUE_COUNT_LIMIT

REWARDS = ("net", "log")
DEFAULT_BET_UNITS = (1, 2, 3, 4, 6, 8, 12)
_EPS = 1e-9


class BettingEnv(gym.Env):
    """Size the bet for each round of a session.

    Parameters
    ----------
    rules:
        Table rules (a :class:`Rules` or a dict for :meth:`Rules.from_dict`).
        Blackjack Switch, with its two hands per seat, is not supported.
    play:
        Who plays the hands: a play strategy spec as in a config (``"basic"``,
        ``{"type": "basic", "params": {"deviations": True}}``) or any callable
        from a ``Decision`` to an ``Action``.
    bet_units:
        The bet levels, in multiples of ``rules.table_min``. 0 sits the round
        out; any other level must lie within the table limits.
    bankroll, rounds:
        Starting bankroll and maximum number of rounds of an episode.
    reward:
        ``"net"`` or ``"log"``, see the module docstring.
    count_system:
        Counting system for the ``true_count`` and ``running_count`` observations.
    shoe_composition:
        Add a ``seen`` entry: how many cards of each value 1..10 have been seen
        since the last shuffle.
    other_players:
        Extra seats playing flat-minimum basic strategy.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        rules: Rules | dict | None = None,
        play: str | dict | Policy = "basic",
        bet_units: Sequence[float] = DEFAULT_BET_UNITS,
        bankroll: float = 1000.0,
        rounds: int = 1000,
        reward: str = "net",
        count_system: str = "hi_lo",
        shoe_composition: bool = False,
        other_players: int = 0,
    ) -> None:
        self.rules = r = rules if isinstance(rules, Rules) else Rules.from_dict(rules)
        if r.switch:
            raise ValueError("BettingEnv has one hand per seat, so it can't play Blackjack Switch")
        self.bets = tuple(float(u) * r.table_min for u in bet_units)
        if not self.bets or list(self.bets) != sorted(set(self.bets)):
            raise ValueError("bet_units must be increasing, without duplicates")
        bad = [b for b in self.bets if b != 0 and not r.table_min - _EPS <= b <= r.table_max + _EPS]
        if bad:
            raise ValueError(f"bets {bad} are outside the table limits {r.table_min:g}-{r.table_max:g}")
        if bankroll < r.table_min:
            raise ValueError("bankroll must be at least the table minimum")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        if other_players < 0:
            raise ValueError("other_players must be >= 0")
        self.start = float(bankroll)
        self.rounds = rounds
        self.reward = reward
        self.count_system = get_system(count_system)
        self.shoe_composition = shoe_composition
        self.other_players = other_players
        self._play = play

        self.action_space = spaces.Discrete(len(self.bets))
        # Largest running count possible: every card of one sign seen, none of the other.
        per_deck = [4 * t for t in self.count_system.tags[:9]] + [16 * self.count_system.tags[9]]
        rc_limit = r.num_decks * max(sum(t for t in per_deck if t > 0), -sum(t for t in per_deck if t < 0))
        obs: dict[str, spaces.Space] = {
            "true_count": _box(-TRUE_COUNT_LIMIT, TRUE_COUNT_LIMIT),
            "running_count": _box(-rc_limit, rc_limit),
            "cards_remaining": _box(0, 1),
            "bankroll": _box(0, np.inf),
        }
        if shoe_composition:
            obs["seen"] = spaces.Box(0, 52 * r.num_decks, shape=(10,), dtype=np.int64)
        self.observation_space = spaces.Dict(obs)

        self.table: Table | None = None
        self.context: BetContext | None = None  # what a BetStrategy would see now
        self.last_seat: SeatResult | None = None  # result of the last round, None if sat out
        self.bankroll = self.start
        self._round = 0
        self._over = True

    # ------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        if self.table is None or seed is not None:
            self.use_table(
                Table(self.rules, 1 + self.other_players, self._new_rng()), self._new_rng()
            )
        if options and options.get("shuffle"):
            self.table.shoe.shuffle()
        self.bankroll = self.start
        self.last_seat = None
        self._round = 0
        self._over = False
        return self._observe(), {}

    def use_table(self, table: Table, player_rng: random.Random | None = None) -> None:
        """Play the next episodes at ``table`` (to replay a known shoe)."""
        self.table = table
        play = self._play
        policy = play if callable(play) else create_play(play, player_rng)
        self._policies = [policy] + [create_play(basic_strategy_key(self.rules))] * self.other_players

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        if self._over:
            raise RuntimeError("call reset() before step()")
        before = self.bankroll
        stake = min(self.bets[int(action)], before)
        others = self.other_players
        result = play_round(
            self.table,
            [stake] + [self.rules.table_min] * others,
            self._policies,
            [before] + [math.inf] * others,
        )
        self.last_seat = seat = result.seats[0]
        net = seat.net if seat is not None else 0.0
        self.bankroll = before + net
        self._round += 1

        terminated = self.bankroll < self.rules.table_min - _EPS
        truncated = not terminated and self._round >= self.rounds
        self._over = terminated or truncated
        if self.reward == "net":
            reward = net / self.start
        else:
            # A ruined player can't bet again, whatever is left. Counting that
            # as half a minimum bet keeps the log finite.
            reward = math.log(max(self.bankroll, self.rules.table_min / 2) / before)
        info = {"bet": stake, "net": net, "bankroll": self.bankroll}
        return self._observe(), reward, terminated, truncated, info

    # ------------------------------------------------------------ helpers
    def encode(self, ctx: BetContext) -> dict:
        """The observation for one :class:`BetContext`.

        ``cards_remaining`` is the unseen share of the shoe (1 after a shuffle)
        and ``bankroll`` is in units of the starting bankroll.
        """
        shoe = ctx.shoe
        tc = self.count_system.true_count(shoe)
        obs = {
            "true_count": _scalar(max(-TRUE_COUNT_LIMIT, min(TRUE_COUNT_LIMIT, tc))),
            "running_count": _scalar(self.count_system.running_count(shoe)),
            "cards_remaining": _scalar(shoe.unseen_cards / shoe.total_cards),
            "bankroll": _scalar(max(ctx.bankroll, 0.0) / ctx.starting_bankroll),
        }
        if self.shoe_composition:
            obs["seen"] = np.asarray(shoe.seen[1:], dtype=np.int64)
        return obs

    def _observe(self) -> dict:
        self.table.prepare_round()  # shuffle now if due: the player bets knowing it
        self.context = BetContext(
            self._round, self.bankroll, self.start, self.rules, self.table.shoe_view
        )
        return self.encode(self.context)

    def _new_rng(self) -> random.Random:
        return random.Random(int(self.np_random.integers(2**63 - 1)))


def _box(low: float, high: float) -> spaces.Box:
    return spaces.Box(low, high, shape=(1,), dtype=np.float32)


def _scalar(value: float) -> np.ndarray:
    return np.array([value], dtype=np.float32)
