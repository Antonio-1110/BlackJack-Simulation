"""Reference agents for :class:`~.betting.BettingEnv`, with ``act(obs, info)``
like the ones in :mod:`.agents`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..strategies import BetStrategy, create_bet
from .betting import BettingEnv


class BetStrategyAgent:
    """One of the repo's bet strategies, acting through the env.

    The wager is rounded to the nearest bet level of the env. With levels that
    match the strategy's own bets, it bets exactly as in the experiment suite.
    """

    def __init__(self, env: BettingEnv, strategy: BetStrategy | dict | str) -> None:
        self.env = env.unwrapped
        self.strategy = strategy if isinstance(strategy, BetStrategy) else create_bet(strategy)

    def reset(self) -> None:
        self.strategy.reset()

    def act(self, obs: dict, info: dict) -> int:
        wanted = self.strategy.bet(self.env.context)
        bets = self.env.bets
        return min(range(len(bets)), key=lambda i: abs(bets[i] - wanted))

    def observe(self, reward: float, info: dict) -> None:
        if self.env.last_seat is not None:
            self.strategy.update(self.env.last_seat)


class KellyCountAgent:
    """Learns how the edge depends on the true count, then bets by Kelly.

    The result of a round *per unit bet* does not depend on the bet, so there is
    no need to explore bet sizes. Training bets the lowest level and fits a line,
    ``edge = intercept + slope * true_count``, to the results. Acting picks the
    level with the highest expected log growth, using the usual second-order
    approximation ``f * edge - f**2 * variance / 2`` for a bet of a share ``f``
    of the bankroll.

    ``fraction`` scales the bet down: 0.5 is "half Kelly", which gives up a
    quarter of the growth for half the swings.
    """

    def __init__(self, env: BettingEnv, fraction: float = 1.0) -> None:
        if fraction <= 0:
            raise ValueError("fraction must be positive")
        self.env = env.unwrapped
        self.fraction = fraction
        self.intercept = self.slope = 0.0
        self.variance = 1.3  # of a round's result per unit bet, until trained

    def edge(self, true_count: float) -> float:
        return self.intercept + self.slope * true_count

    def train(self, rounds: int, seed: int | None = None) -> None:
        env = self.env
        level = next(i for i, b in enumerate(env.bets) if b > 0)
        x, y = np.empty(rounds), np.empty(rounds)
        obs, _ = env.reset(seed=seed)
        for i in range(rounds):
            x[i] = obs["true_count"][0]
            obs, _, term, trunc, info = env.step(level)
            y[i] = info["net"] / info["bet"]
            if term or trunc:
                obs, _ = env.reset()
        self.slope, self.intercept = (float(v) for v in np.polyfit(x, y, 1))
        self.variance = float(np.var(y - self.edge(x)))

    def act(self, obs: dict, info: dict) -> int:
        edge = self.edge(float(obs["true_count"][0]))
        bankroll = float(obs["bankroll"][0]) * self.env.start

        def growth(bet: float) -> float:
            f = min(bet, bankroll) / bankroll
            return f * edge - f * f * self.variance / (2 * self.fraction)

        bets = self.env.bets
        return max(range(len(bets)), key=lambda i: growth(bets[i]))


@dataclass
class BettingEvaluation:
    sessions: int
    mean_net: float  # profit per session
    net_stderr: float
    growth: float  # mean log(final / starting bankroll); ruin counts as half a minimum bet
    growth_stderr: float
    ruined: float  # share of sessions
    edge: float  # net result per unit of money bet initially

    def __str__(self) -> str:
        return (
            f"net {self.mean_net:+8.1f} ± {self.net_stderr:5.1f} per session, "
            f"log growth {self.growth:+.4f} ± {self.growth_stderr:.4f}, "
            f"ruin {100 * self.ruined:4.1f}%, edge {100 * self.edge:+.2f}%"
        )


def evaluate_betting(agent, env: BettingEnv, sessions: int, seed: int = 0) -> BettingEvaluation:
    """Play ``sessions`` episodes. Session ``i`` starts from the same shoe for
    every agent, so agents are compared on largely the same cards."""
    base = env.unwrapped
    nets, growths = np.empty(sessions), np.empty(sessions)
    ruined = 0
    staked = 0.0
    floor = base.rules.table_min / 2
    for i in range(sessions):
        obs, info = env.reset(seed=seed + i)
        if hasattr(agent, "reset"):
            agent.reset()
        done = False
        while not done:
            obs, reward, term, trunc, info = env.step(agent.act(obs, info))
            if hasattr(agent, "observe"):
                agent.observe(reward, info)
            staked += info["bet"]
            done = term or trunc
        ruined += term
        nets[i] = base.bankroll - base.start
        growths[i] = math.log(max(base.bankroll, floor) / base.start)
    root = math.sqrt(sessions)
    ddof = 1 if sessions > 1 else 0
    return BettingEvaluation(
        sessions=sessions,
        mean_net=float(nets.mean()),
        net_stderr=float(nets.std(ddof=ddof) / root),
        growth=float(growths.mean()),
        growth_stderr=float(growths.std(ddof=ddof) / root),
        ruined=ruined / sessions,
        edge=float(nets.sum() / staked) if staked else 0.0,
    )
