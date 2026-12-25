"""Analytic risk of ruin, card counting metrics and Kelly bet ramps.

The formulas treat the bankroll as a random walk with a fixed drift and
variance per round (Brownian motion), the usual approximation in the card
counting literature. That fits flat bets and bets that follow the count. It does
not fit bets that follow past results or the bankroll (Martingale,
proportional), where the simulated numbers are the ones to trust.

"Per round" counts every round dealt, including rounds the player sat out, so a
strategy that sits out pays for the time it spends watching.

Pure Python (no numpy), so it also works in the browser Strategy Lab.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..engine import Rules, Table, basic_strategy_key, get_system, play_round
from ..strategies import create_play
from ..strategies.betting.ramp import bet_at, whole_count
from .stats import Z95, ratio_se

if TYPE_CHECKING:
    from .session import SessionResult


# ------------------------------------------------------------ closed formulas
def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _log_norm_cdf(x: float) -> float:
    """log of the normal CDF, also where the CDF itself underflows to 0."""
    if x > -30:
        return math.log(_norm_cdf(x))
    return -x * x / 2 - math.log(-x * math.sqrt(2 * math.pi)) + math.log1p(-1 / (x * x))


def risk_of_ruin(ev: float, sd: float, bankroll: float, rounds: float | None = None) -> float:
    """Probability of losing ``bankroll`` within ``rounds`` rounds, or ever if
    ``rounds`` is ``None``, given the profit per round's mean and standard
    deviation (all in the same money).

    Playing forever, this is the well-known ``exp(-2 * ev * bankroll / sd**2)``
    with a positive edge and certain ruin without one.
    """
    if bankroll <= 0:
        return 1.0
    if rounds is not None and rounds <= 0:
        return 0.0
    if sd <= 0:
        needed = bankroll / -ev if ev < 0 else math.inf
        return float(needed < math.inf and (rounds is None or needed <= rounds))
    if rounds is None:
        return 1.0 if ev <= 0 else math.exp(-2 * ev * bankroll / sd**2)
    # First passage of Brownian motion with drift (inverse Gaussian CDF).
    s = sd * math.sqrt(rounds)
    direct = _norm_cdf((-bankroll - ev * rounds) / s)
    reflected = math.exp(min(0.0, -2 * ev * bankroll / sd**2 + _log_norm_cdf((ev * rounds - bankroll) / s)))
    return min(1.0, direct + reflected)


def counting_metrics(ev: float, sd: float) -> dict[str, float | None]:
    """The desirability index, SCORE and N0 from the profit per round's mean
    and standard deviation.

    * ``di``: 1000 * ev / sd. Win rate per unit of risk; negative for a loser.
    * ``score``: di squared. The expected profit per 100 rounds of a Kelly
      bettor (13.5% lifetime risk of ruin) with a $10,000 bankroll.
    * ``n0``: (sd / ev) squared. The rounds after which the expected profit
      equals one standard deviation.

    SCORE and N0 only mean something with a positive edge; they are ``None``
    otherwise.
    """
    if sd <= 0:
        return {"di": None, "score": None, "n0": None}
    di = 1000 * ev / sd
    if ev <= 0:
        return {"di": di, "score": None, "n0": None}
    return {"di": di, "score": di * di, "n0": (sd / ev) ** 2}


def session_risk(sessions: Sequence[SessionResult]) -> dict[str, float | None]:
    """Counting metrics and analytic risk of ruin measured from played sessions.

    ``ror_analytic`` covers the longest session's number of rounds, so it is
    the counterpart of the simulated ``prob_ruin``. It ignores a win target or
    stop loss. ``ror_forever`` never stops playing.
    """
    rounds = [float(s.rounds) for s in sessions]
    net = [s.net for s in sessions]
    total = sum(rounds)
    out: dict[str, float | None] = dict.fromkeys(RISK_KEYS)
    if not total:
        return out
    ev = sum(net) / total
    sd = math.sqrt(max(0.0, sum(s.net_sq_total for s in sessions) / total - ev * ev))
    out.update(counting_metrics(ev, sd))
    ev_se = ratio_se(net, rounds)
    if ev_se is not None and sd > 0:
        out["di_ci_low"] = 1000 * (ev - Z95 * ev_se) / sd
        out["di_ci_high"] = 1000 * (ev + Z95 * ev_se) / sd
    bankroll = sessions[0].start
    out["ror_analytic"] = risk_of_ruin(ev, sd, bankroll, max(rounds))
    out["ror_forever"] = risk_of_ruin(ev, sd, bankroll)
    return out


RISK_KEYS = ("di", "di_ci_low", "di_ci_high", "score", "n0", "ror_analytic", "ror_forever")


# --------------------------------------------------------- edge by count
LINE_ERROR = 0.003
"""How far the true edge at a count typically is from the fitted line: 0.3% of
the bet, as seen in a 9-million-round profile."""


@dataclass
class CountBin:
    """Rounds that started at one count, played with a bet of 1."""

    count: int
    rounds: int = 0
    net: float = 0.0
    net_sq: float = 0.0

    @property
    def ev(self) -> float:
        return self.net / self.rounds

    @property
    def variance(self) -> float:
        return max(0.0, self.net_sq / self.rounds - self.ev**2)

    @property
    def ev_se(self) -> float:
        return math.sqrt(self.variance / self.rounds)


@dataclass
class CountProfile:
    """How often each count comes up and what a bet of 1 earns there.

    High counts are rare, so their measured edge is noisy. The edge is close to
    linear in the count, so :meth:`edge` blends each measurement with a straight
    line fitted through all counts: common counts keep what was measured, rare
    ones follow the line.
    """

    system: str
    bins: list[CountBin]
    hands_per_seat: int = 1
    """Hands that each get the bet: 2 in Blackjack Switch."""

    def __post_init__(self) -> None:
        self.bins = sorted((b for b in self.bins if b.rounds), key=lambda b: b.count)
        if not self.bins:
            raise ValueError("a count profile needs at least one round")
        # Every round has roughly the same variance, so rounds are the weights.
        n = self.rounds
        self._mean_count = sum(b.rounds * b.count for b in self.bins) / n
        self._mean_ev = sum(b.net for b in self.bins) / n
        sxx = sum(b.rounds * (b.count - self._mean_count) ** 2 for b in self.bins)
        sxy = sum(b.net * (b.count - self._mean_count) for b in self.bins)
        self.slope = sxy / sxx if sxx else 0.0
        self.variance = sum(b.rounds * b.variance for b in self.bins) / n

    @property
    def rounds(self) -> int:
        return sum(b.rounds for b in self.bins)

    def edge(self, b: CountBin) -> float:
        """Smoothed expected profit per unit bet at a count."""
        line = self._mean_ev + self.slope * (b.count - self._mean_count)
        noise = self.variance / b.rounds
        return (b.ev * LINE_ERROR**2 + line * noise) / (LINE_ERROR**2 + noise)

    def bin_variance(self, b: CountBin) -> float:
        """Variance per squared unit bet; the overall one where data is thin."""
        return b.variance if b.rounds >= 1000 else self.variance


def _profile_chunk(
    rules: dict[str, Any], play: Any, system_name: str, other_players: int, seed: str, rounds: int
) -> dict[int, tuple[int, float, float]]:
    table_rules, system = Rules.from_dict(rules), get_system(system_name)
    table = Table(table_rules, 1 + other_players, random.Random(f"{seed}:shoe"))
    policies = [create_play(play, random.Random(f"{seed}:player"))] + [create_play(basic_strategy_key(table_rules))] * other_players
    bets = [1.0] + [table_rules.table_min] * other_players
    bins: dict[int, tuple[int, float, float]] = {}
    for _ in range(rounds):
        table.prepare_round()
        count = whole_count(system, table.shoe_view)
        net = play_round(table, bets, policies).seats[0].net
        n, total, sq = bins.get(count, (0, 0.0, 0.0))
        bins[count] = (n + 1, total + net, sq + net * net)
    return bins


def profile_counts(
    rules: Rules,
    play: Any = "basic",
    system: str = "hi_lo",
    rounds: int = 1_000_000,
    other_players: int = 0,
    seed: int = 12345,
    workers: int | None = 1,
    chunk_rounds: int = 25_000,
) -> CountProfile:
    """Simulate ``rounds`` flat-bet rounds and sort them by the count before the
    deal. ``workers`` as in :func:`.experiment.run_experiment`; the result does
    not depend on it. The cards differ from an experiment's with the same seed,
    so an experiment is an independent check of a ramp built from the profile.
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    jobs = [
        (rules.to_dict(), play, system, other_players, f"{seed}:profile:{i}", min(chunk_rounds, rounds - start))
        for i, start in enumerate(range(0, rounds, chunk_rounds))
    ]
    workers = (os.cpu_count() or 1) if workers is None else max(1, workers)
    if workers == 1:
        parts = [_profile_chunk(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = [f.result() for f in [pool.submit(_profile_chunk, *job) for job in jobs]]
    bins: dict[int, CountBin] = {}
    for part in parts:
        for count, (n, net, sq) in part.items():
            b = bins.setdefault(count, CountBin(count))
            b.rounds += n
            b.net += net
            b.net_sq += sq
    return CountProfile(system, list(bins.values()), rules.hands_per_seat)


# ------------------------------------------------------------- Kelly ramps
def kelly_ramp(
    profile: CountProfile,
    bankroll: float,
    fraction: float = 1.0,
    min_bet: float = 10.0,
    max_bet: float = 1000.0,
    chip: float = 5.0,
    sit_out: bool = False,
) -> dict[int, float]:
    """The bet for each count that makes ``bankroll`` grow fastest.

    The Kelly bet is ``bankroll * edge / variance``. ``fraction`` scales it (0.5
    = half Kelly: three quarters of the growth for half the swings). Bets are
    rounded down to a multiple of ``chip`` and kept within the limits. Where the
    edge isn't positive the bet is ``min_bet``, or 0 with ``sit_out``.

    Run the result as a bet strategy with
    ``{"type": "count_table", "params": {"bets": format_ramp(ramp)}}``.
    """
    if bankroll <= 0 or fraction <= 0 or chip <= 0:
        raise ValueError("bankroll, fraction and chip must be positive")
    if not 0 < min_bet <= max_bet:
        raise ValueError("need 0 < min_bet <= max_bet")
    ramp = {}
    for b in profile.bins:
        edge, variance = profile.edge(b), profile.bin_variance(b)
        if edge <= 0 or variance <= 0:
            ramp[b.count] = 0.0 if sit_out else min_bet
            continue
        ideal = fraction * bankroll * edge / variance
        ramp[b.count] = min(max_bet, max(min_bet, chip * math.floor(ideal / chip)))
    return ramp


def ramp_outlook(
    profile: CountProfile, ramp: dict[int, float], bankroll: float, rounds: int | None = None
) -> dict[str, float | None]:
    """What to expect from a ramp, worked out from the profile without
    simulating it: profit, spread, counting metrics and risk of ruin.

    ``ror`` is the risk of ruin within ``rounds`` (absent if ``None``) and
    ``ror_forever`` without a limit. ``ev_se`` is the standard error of
    ``ev_per_round`` from the profile's sample size. Edges are the measured
    ones, not the smoothed ones, so errors in the smoothing don't carry over.

    How often each count comes up is taken from the profile, where the player
    bets every round. Sitting rounds out deals fewer cards, so bad counts last
    longer, above all with no other players: per hand played the outlook still
    holds, per round it is too rosy. Simulate such a ramp before trusting it.
    """
    ramp = dict(sorted(ramp.items()))
    ev = second_moment = avg_bet = played = ev_var = 0.0
    for b in profile.bins:
        share, bet = b.rounds / profile.rounds, bet_at(ramp, b.count)
        variance = profile.bin_variance(b)
        ev += share * bet * b.ev
        second_moment += share * bet**2 * (variance + b.ev**2)
        ev_var += (share * bet) ** 2 * variance / b.rounds
        avg_bet += share * bet * profile.hands_per_seat
        played += share * (bet > 0)
    sd = math.sqrt(max(0.0, second_moment - ev**2))
    out: dict[str, float | None] = {
        "avg_bet": avg_bet / played if played else 0.0,
        "rounds_played_pct": 100 * played,
        "edge_pct": 100 * ev / avg_bet if avg_bet else 0.0,
        "ev_per_round": ev,
        "ev_se": math.sqrt(ev_var),
        "sd_per_round": sd,
        **counting_metrics(ev, sd),
        "ror_forever": risk_of_ruin(ev, sd, bankroll),
    }
    if rounds is not None:
        out["ror"] = risk_of_ruin(ev, sd, bankroll, rounds)
    return out
