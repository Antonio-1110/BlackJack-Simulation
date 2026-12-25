"""Monte Carlo experiments: many sessions per candidate, then summary stats."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .analysis import side_bet_edge
from .config import Candidate, ExperimentConfig
from .replay import Tape, share_groups
from .risk import session_risk
from .session import SessionResult, run_session, session_rngs
from .shared_table import run_shared_session
from .stats import interval_stats, paired_edge_difference, side_bet_stats

if TYPE_CHECKING:
    import numpy as np

# numpy is imported inside the functions that need it, so the engine and
# single sessions also run where numpy isn't available (the browser playground).

ProgressFn = Callable[[int, int], None]


@dataclass
class CandidateResult:
    candidate: Candidate
    sessions: list[SessionResult]
    summary: dict[str, float] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.candidate.name

    def paths(self, rounds: int | None = None) -> np.ndarray:
        """Bankroll paths as a (sessions, rounds + 1) array. Sessions that
        stopped early are padded with their final bankroll."""
        import numpy as np

        n = rounds if rounds is not None else max(s.rounds for s in self.sessions)
        out = np.empty((len(self.sessions), n + 1))
        for i, s in enumerate(self.sessions):
            p = s.path[: n + 1]
            out[i, : len(p)] = p
            out[i, len(p):] = p[-1]
        return out

    def column(self, attr: str) -> np.ndarray:
        import numpy as np

        return np.array([getattr(s, attr) for s in self.sessions], dtype=float)


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    candidates: list[CandidateResult]
    elapsed: float

    def summary_rows(self) -> list[dict[str, Any]]:
        return [{"candidate": c.name, **c.summary} for c in self.candidates]

    def side_bet_rows(self) -> list[dict[str, Any]]:
        """One row per candidate and side bet: what it returned in the
        simulation next to its exact expected return."""
        rules = self.config.rules
        rows = []
        for c in self.candidates:
            for name in dict.fromkeys(n for s in c.sessions for n in s.side_bets):
                rounds, wagered, net = (sum(s.side_bets.get(name, (0, 0, 0))[k] for s in c.sessions) for k in range(3))
                rows.append({
                    "candidate": c.name,
                    "side_bet": name,
                    "rounds": rounds,
                    "wagered": wagered,
                    "net": net,
                    "edge_pct": 100 * net / wagered,
                    "exact_edge_pct": 100 * side_bet_edge(name, rules),
                })
        return rows

    def summary_frame(self):
        import pandas as pd

        return pd.DataFrame(self.summary_rows()).set_index("candidate")

    def compare(self, a: str, b: str) -> dict[str, float | None]:
        """Edge of candidate ``a`` minus candidate ``b`` (percentage points)
        with a paired 95% interval; see :func:`.stats.paired_edge_difference`."""
        return paired_edge_difference(self[a].sessions, self[b].sessions)

    def __getitem__(self, name: str) -> CandidateResult:
        for c in self.candidates:
            if c.name == name:
                return c
        raise KeyError(name)


# ---------------------------------------------------------------- summarising
SUMMARY_COLUMNS: dict[str, str] = {
    "mean_net": "Mean profit per session",
    "median_net": "Median profit per session",
    "std_net": "Std dev of session profit",
    "p05_net": "5th percentile profit",
    "p95_net": "95th percentile profit",
    "prob_profit": "P(session ends in profit)",
    "prob_ruin": "P(ruin: bankroll < table min)",
    "prob_target": "P(win target hit)",
    "prob_stop_loss": "P(stop loss hit)",
    "avg_hands": "Avg hands played",
    "avg_bet": "Avg initial bet",
    "max_bet": "Largest bet seen",
    "edge_pct": "Return per unit bet, % (player edge)",
    "edge_se_pct": "Std error of edge, %",
    "edge_ci_low_pct": "Edge 95% CI low, %",
    "edge_ci_high_pct": "Edge 95% CI high, %",
    "ev_per_hand": "Expected profit per hand",
    "ev_per_hand_se": "Std error of profit per hand",
    "ev_per_hand_ci_low": "Profit per hand 95% CI low",
    "ev_per_hand_ci_high": "Profit per hand 95% CI high",
    "sd_per_hand": "Std dev per hand",
    "avg_max_drawdown": "Avg max drawdown",
    "worst_max_drawdown": "Worst max drawdown",
    "mean_net_se": "Std error of mean session profit",
    "mean_net_ci_low": "Mean session profit 95% CI low",
    "mean_net_ci_high": "Mean session profit 95% CI high",
    "prob_profit_ci_low": "P(profit) 95% CI low",
    "prob_profit_ci_high": "P(profit) 95% CI high",
    "prob_ruin_ci_low": "P(ruin) 95% CI low",
    "prob_ruin_ci_high": "P(ruin) 95% CI high",
    "side_edge_pct": "Side bets: return per unit bet, %",
    "side_edge_se_pct": "Side bets: std error of return, %",
    "side_mean_net": "Side bets: mean profit per session",
    "sessions_for_0_1pct": "Sessions for edge std error 0.1%",
    "di": "Desirability index",
    "di_ci_low": "Desirability index 95% CI low",
    "di_ci_high": "Desirability index 95% CI high",
    "score": "SCORE",
    "n0": "N0 (rounds)",
    "ror_analytic": "Analytic risk of ruin, this many rounds",
    "ror_forever": "Analytic risk of ruin, playing forever",
}


def summarize(sessions: list[SessionResult]) -> dict[str, float]:
    import numpy as np

    net = np.array([s.net for s in sessions])
    main_net = np.array([s.main_net for s in sessions])  # the edge leaves side bets out
    bets = np.array([s.initial_bet_total for s in sessions])
    hands = np.array([s.hands for s in sessions], dtype=float)
    dd = np.array([s.max_drawdown for s in sessions])
    n = len(sessions)
    total_bet = bets.sum()
    total_hands = hands.sum()
    edge = main_net.sum() / total_bet if total_bet else 0.0
    # Ratio-estimator standard error of (sum net / sum bet), using sessions as samples.
    if n > 1 and total_bet:
        resid = main_net - edge * bets
        edge_se = resid.std(ddof=1) / (bets.mean() * math.sqrt(n))
    else:
        edge_se = float("nan")
    ev_hand = net.sum() / total_hands if total_hands else 0.0
    sq = sum(s.net_sq_total for s in sessions)
    var_hand = sq / total_hands - ev_hand**2 if total_hands else 0.0
    return {
        "mean_net": float(net.mean()),
        "median_net": float(np.median(net)),
        "std_net": float(net.std(ddof=1)) if n > 1 else 0.0,
        "p05_net": float(np.percentile(net, 5)),
        "p95_net": float(np.percentile(net, 95)),
        "prob_profit": float((net > 1e-9).mean()),
        "prob_ruin": float(np.mean([s.ruined for s in sessions])),
        "prob_target": float(np.mean([s.hit_target for s in sessions])),
        "prob_stop_loss": float(np.mean([s.hit_stop_loss for s in sessions])),
        "avg_hands": float(hands.mean()),
        "avg_bet": float(total_bet / total_hands) if total_hands else 0.0,
        "max_bet": float(max(s.max_bet for s in sessions)),
        "edge_pct": 100 * float(edge),
        "edge_se_pct": 100 * float(edge_se),
        "ev_per_hand": float(ev_hand),
        "sd_per_hand": float(math.sqrt(max(var_hand, 0.0))),
        "avg_max_drawdown": float(dd.mean()),
        "worst_max_drawdown": float(dd.max()),
        **{
            k: (float("nan") if v is None else float(v))
            for k, v in {
                **interval_stats(sessions), **side_bet_stats(sessions), **session_risk(sessions)
            }.items()
        },
    }


# ------------------------------------------------------------------- running
def _run_chunk(
    config_data: dict[str, Any], group: list[int], start: int, stop: int, log_first: bool
) -> tuple[int, dict[int, list[SessionResult]]]:
    """Sessions ``start`` to ``stop`` of every candidate in ``group``: everybody
    at a shared table, otherwise candidates that all play the same cards
    (:func:`.replay.share_groups`)."""
    cfg = ExperimentConfig.from_dict(config_data)
    cands = [cfg.candidates[ci] for ci in group]
    out: dict[int, list[SessionResult]] = {ci: [] for ci in group}
    for i in range(start, stop):
        log = log_first and i == 0
        if cfg.session.shared_table:
            for ci, seat in zip(group, run_shared_session(cfg.rules, cfg.session, cands, i, record_log=log)):
                out[ci].append(seat)
            continue
        tape = None
        if len(group) > 1 and not log:
            tape = Tape(cfg.rules, cfg.session, cands[0], session_rngs(cfg.session.seed, i)[0])
        for ci, cand in zip(group, cands):
            out[ci].append(run_session(cfg.rules, cfg.session, cand, i, record_log=log, tape=tape))
    return start, out


def run_experiment(
    config: ExperimentConfig,
    workers: int | None = 1,
    progress: ProgressFn | None = None,
    log_first_session: bool = True,
    chunk_size: int | None = None,
    share_cards: bool = True,
) -> ExperimentResult:
    """Run every candidate for ``config.session.sessions`` sessions.

    ``workers``: number of processes (``None`` = all CPUs, 1 = in-process).
    ``progress(done, total)`` is called as sessions complete.
    Session ``i`` of every candidate uses the same shoe seed, or is the same
    table with ``config.session.shared_table``.
    ``share_cards``: simulate candidates with the same play strategy once and
    replay the cards under each bet strategy (:mod:`.replay`). Much faster, with
    identical results; turn it off only to check that. A shared table never
    replays, since there the players' decisions change each other's cards.
    """
    config.validate()
    t0 = time.perf_counter()
    n_sessions = config.session.sessions
    n_cand = len(config.candidates)
    total = n_sessions * n_cand
    workers = (os.cpu_count() or 1) if workers is None else max(1, workers)
    if config.session.shared_table:
        groups = [list(range(n_cand))]
    elif share_cards:
        groups = share_groups(config.candidates)
    else:
        groups = [[ci] for ci in range(n_cand)]
    if chunk_size is None:
        chunk_size = max(1, min(50, math.ceil(n_sessions * len(groups) / (workers * 8))))

    jobs = [
        (group, s, min(s + chunk_size, n_sessions))
        for group in groups
        for s in range(0, n_sessions, chunk_size)
    ]
    collected: dict[int, dict[int, list[SessionResult]]] = {ci: {} for ci in range(n_cand)}
    done = 0
    data = config.to_dict()

    def collect(start: int, chunk: dict[int, list[SessionResult]]) -> None:
        nonlocal done
        for ci, res in chunk.items():
            collected[ci][start] = res
            done += len(res)
        if progress:
            progress(done, total)

    if workers == 1:
        for group, a, b in jobs:
            collect(*_run_chunk(data, group, a, b, log_first_session))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_chunk, data, group, a, b, log_first_session) for group, a, b in jobs]
            for fut in futures:
                collect(*fut.result())

    results = []
    for ci, cand in enumerate(config.candidates):
        sessions = [s for a in sorted(collected[ci]) for s in collected[ci][a]]
        results.append(CandidateResult(cand, sessions, summarize(sessions)))
    return ExperimentResult(config, results, time.perf_counter() - t0)
