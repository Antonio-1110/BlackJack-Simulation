"""Run strategy code typed into the browser playground (``web/``).

The playground page runs this module inside Pyodide (Python compiled to
WebAssembly), so the user's code runs in their own browser and never on a
server. It only uses the engine, the strategies and single sessions, all pure
Python, so the page doesn't have to download numpy.

The user's code is an ordinary Python module: it defines a ``PlayStrategy``
subclass, a ``BetStrategy`` subclass, or both. Whatever it leaves out falls
back to basic strategy and a flat bet of the table minimum.
"""

from __future__ import annotations

import ast
import inspect
import linecache
import math
import sys
import traceback
import types
from collections.abc import Callable
from typing import Any

from .engine import Rules, basic_strategy_key
from .simulation.config import Candidate, SessionSettings
from .simulation.session import SessionResult, run_session
from .simulation.shared_table import run_shared_session
from .simulation.stats import interval_stats, paired_edge_difference, side_bet_stats
from .strategies import BET_STRATEGIES, PLAY_STRATEGIES, BetStrategy, PlayStrategy

USER_MODULE = "user_strategy"
USER_FILE = "<your code>"
USER_PLAY_KEY = "__user_play__"
USER_BET_KEY = "__user_bet__"
YOURS = "Your strategy"
BASELINE = "Basic strategy, flat bet"
MAX_POINTS = 400  # bankroll chart resolution
SAMPLE_PATHS = 10
LOG_ROWS = 300

ProgressFn = Callable[[int, int], None]

# The registries as they are with only the built-in strategies, so each run
# starts clean even if earlier code used @register_play / @register_bet.
_BUILTIN_PLAY = dict(PLAY_STRATEGIES)
_BUILTIN_BET = dict(BET_STRATEGIES)


class StrategyError(Exception):
    """A problem in the user's code, with a traceback trimmed to their lines."""


def run(code: str, settings: dict[str, Any], progress: ProgressFn | None = None) -> dict[str, Any]:
    """Load ``code``, play the sessions and return JSON-ready results.

    ``settings`` has ``rules`` (``Rules`` fields, or a ``game_mode`` plus
    overrides), ``session`` (``SessionSettings`` fields), ``compare`` (also run
    the baseline) and ``side_bets`` (``{name: amount}``, yours only). With
    ``session.shared_table`` the baseline sits at your table, and its cards are
    added to the hand log.
    """
    rules = Rules.from_dict(settings.get("rules"))
    session = SessionSettings(**(settings.get("session") or {}))
    session.validate()

    play_cls, bet_cls = load_strategies(code)
    basic = {"type": basic_strategy_key(rules)}  # the right one for the game being played
    yours = Candidate(
        YOURS,
        play={"type": USER_PLAY_KEY} if play_cls else basic,
        bet={"type": USER_BET_KEY} if bet_cls else _flat(rules),
        side_bets=dict(settings.get("side_bets") or {}),
    )
    candidates = [yours]
    if settings.get("compare", True):
        candidates.append(Candidate(BASELINE, play=basic, bet=_flat(rules)))
    if session.shared_table:
        session.check_seats(len(candidates))
    for c in candidates:
        _user_errors(c.validate)

    total = session.sessions * len(candidates)
    done = 0
    all_sessions: list[list[SessionResult]] = [[] for _ in candidates]

    def played(count: int) -> None:
        nonlocal done
        before, done = done, done + count
        if progress and (done // 5 > before // 5 or done == total):
            progress(done, total)

    if session.shared_table:
        for i in range(session.sessions):
            seats = _user_errors(run_shared_session, rules, session, candidates, i, record_log=i == 0)
            for sessions, result in zip(all_sessions, seats):
                sessions.append(result)
            played(len(candidates))
    else:
        for ci, cand in enumerate(candidates):
            for i in range(session.sessions):
                all_sessions[ci].append(
                    _user_errors(run_session, rules, session, cand, i, record_log=ci == 0 and i == 0)
                )
                played(1)

    out = [_candidate_result(c, s, session.rounds) for c, s in zip(candidates, all_sessions)]
    logs = [c.pop("log") for c in out]
    if session.shared_table and len(logs) == 2:
        # Same rounds, so line the baseline up next to you (until it leaves).
        for mine, base in zip(*logs):
            mine.update(base_player=base["player"], base_outcome=base["outcome"], base_net=base["net"])

    return {
        "candidates": out,
        # Your edge minus the baseline's, with a paired 95% interval (both
        # play session i on the same shoe seed, or at the same table). None
        # without a baseline.
        "comparison": paired_edge_difference(*all_sessions) if len(all_sessions) == 2 else None,
        "play": play_cls.__name__ if play_cls else None,
        "bet": bet_cls.__name__ if bet_cls else None,
        "log": logs[0],
    }


# ---------------------------------------------------------------- user code
def load_strategies(code: str) -> tuple[type[PlayStrategy] | None, type[BetStrategy] | None]:
    """Execute the user's code and register the strategies it defines."""
    PLAY_STRATEGIES.clear()
    PLAY_STRATEGIES.update(_BUILTIN_PLAY)
    BET_STRATEGIES.clear()
    BET_STRATEGIES.update(_BUILTIN_BET)

    module = types.ModuleType(USER_MODULE)
    module.__file__ = USER_FILE
    sys.modules[USER_MODULE] = module
    # Lets tracebacks quote the user's lines.
    linecache.cache[USER_FILE] = (len(code), None, code.splitlines(True), USER_FILE)
    try:
        tree = ast.parse(code, USER_FILE)
    except SyntaxError as e:
        raise StrategyError(_format_syntax_error(e)) from None
    problems = check_fair(tree)
    if problems:
        raise StrategyError(
            "Your code reaches past what a player at the table can see:\n"
            + "\n".join(problems)
            + "\nStrategies get read-only views of the hand and the shoe; see README "
            "section 4 for everything they can read."
        )
    compiled = compile(tree, USER_FILE, "exec")
    _user_errors(exec, compiled, module.__dict__)

    play_cls = _pick(module, PlayStrategy, "PLAY", "play")
    bet_cls = _pick(module, BetStrategy, "BET", "bet")
    if play_cls is None and bet_cls is None:
        raise StrategyError(
            "Your code doesn't define a strategy. Write a class that extends "
            "PlayStrategy (or BasicStrategy) and/or BetStrategy."
        )
    for cls in (play_cls, bet_cls):
        if cls is not None and "key" not in cls.__dict__:
            cls.key = cls.__name__  # names it in error messages
    if play_cls:
        PLAY_STRATEGIES[USER_PLAY_KEY] = play_cls
    if bet_cls:
        BET_STRATEGIES[USER_BET_KEY] = bet_cls
    return play_cls, bet_cls


# Fair-play check. Python can't hide an object from code in the same process,
# so the read-only views (engine/views.py) still hold the real hand and shoe in
# an underscore attribute. Rejecting the ways to reach them keeps a strategy
# from peeking at the order of the cards by accident or on a hunch. It's a
# guard rail for the person testing their own idea, not a security sandbox:
# the code only ever runs in their own browser.
_ALLOWED_DUNDERS = frozenset({"__init__", "__name__", "__qualname__", "__doc__", "__class__", "__module__"})
_INTROSPECTION_ATTRS = frozenset({
    "f_back", "f_locals", "f_globals", "f_builtins", "f_code",
    "gi_frame", "gi_code", "cr_frame", "ag_frame", "tb_frame", "tb_next",
})
_BLOCKED_MODULES = frozenset({"gc", "inspect", "sys", "ctypes", "builtins", "importlib", "traceback"})
_BLOCKED_CALLS = frozenset({
    "vars", "globals", "locals", "eval", "exec", "compile", "__import__", "breakpoint", "delattr",
})
_ATTR_CALLS = frozenset({"getattr", "setattr", "hasattr"})
_OWN = frozenset({"self", "cls"})
# Engine internals, blocked even as self._x (a method patched onto a view
# class would otherwise read them through self).
_ENGINE_PRIVATE = frozenset({
    "_shoe", "_hand", "_cards", "_in_play", "_in_play_seen", "_cut_index", "_reshuffle_due",
    "_burn", "_reshuffle_discards", "_prepared", "_shuffled",
})


def check_fair(code: str | ast.AST) -> list[str]:
    """Problems that would let a strategy see engine internals, one per line
    (empty when the code is fine). Your own ``self._x`` attributes are fine."""
    tree = ast.parse(code, USER_FILE) if isinstance(code, str) else code
    problems = []

    def bad(node: ast.AST, msg: str) -> None:
        problems.append(f"  line {getattr(node, 'lineno', '?')}: {msg}")

    def own_ok(base: ast.AST, name: str) -> bool:
        """``self._x`` / ``cls._x``: the strategy's own state."""
        return (
            isinstance(base, ast.Name) and base.id in _OWN
            and not name.startswith("__") and name not in _ENGINE_PRIVATE
        )

    def private(name: str) -> bool:
        if name.startswith("__") and name.endswith("__"):
            return name not in _ALLOWED_DUNDERS
        return name.startswith("_") or name in _INTROSPECTION_ATTRS

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if private(node.attr) and not own_ok(node.value, node.attr):
                bad(node, f"'.{node.attr}' is an engine internal")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name.split(".")[0] in _BLOCKED_MODULES:
                    bad(node, f"importing '{name}' isn't allowed in a strategy")
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_CALLS:
            bad(node, f"'{node.id}' isn't allowed in a strategy")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ATTR_CALLS:
            name = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                bad(node, f"{node.func.id}() needs a plain attribute name in quotes")
            elif private(name.value) and not own_ok(node.args[0], name.value):
                bad(node, f"{node.func.id}(..., {name.value!r}) reaches an engine internal")
    return problems


def _pick(module: types.ModuleType, base: type, override: str, kind: str):
    chosen = module.__dict__.get(override)
    if chosen is not None:
        if not (inspect.isclass(chosen) and issubclass(chosen, base)):
            raise StrategyError(f"{override} must be a {base.__name__} subclass")
        return chosen
    found = [
        obj
        for obj in module.__dict__.values()
        if inspect.isclass(obj)
        and issubclass(obj, base)
        and obj.__module__ == USER_MODULE
        and not inspect.isabstract(obj)
    ]
    if len(found) > 1:
        names = ", ".join(c.__name__ for c in found)
        raise StrategyError(
            f"Your code defines several {kind} strategies ({names}). "
            f"Pick one by adding a line like: {override} = {found[-1].__name__}"
        )
    return found[0] if found else None


def _user_errors(fn, *args, **kwargs):
    """Call ``fn`` and turn any exception into a StrategyError showing only the
    frames from the user's code (the engine's internals are noise to them)."""
    try:
        return fn(*args, **kwargs)
    except StrategyError:
        raise
    except Exception as e:
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == USER_FILE]
        lines = []
        if frames:
            lines.append("Traceback (your code only):\n")
            lines += traceback.format_list(frames)
        lines += traceback.format_exception_only(type(e), e)
        raise StrategyError("".join(lines).rstrip()) from None


def _format_syntax_error(e: SyntaxError) -> str:
    return "".join(traceback.format_exception_only(type(e), e)).rstrip()


def _flat(rules: Rules) -> dict[str, Any]:
    return {"type": "flat", "params": {"unit": rules.table_min, "units": 1}}


# ------------------------------------------------------------------ results
def _candidate_result(cand: Candidate, sessions: list[SessionResult], rounds: int) -> dict[str, Any]:
    return {
        "name": cand.name,
        "summary": summary(sessions),
        "bands": bankroll_bands(sessions, rounds),
        "samples": [_downsample(s.path, rounds) for s in sessions[:SAMPLE_PATHS]],
        "nets": [s.net for s in sessions],
        "log": (sessions[0].log or [])[:LOG_ROWS],
    }


def summary(sessions: list[SessionResult]) -> dict[str, float | None]:
    """The headline numbers. Same definitions as ``simulation.summarize``
    (which needs numpy); a test keeps the two in step."""
    n = len(sessions)
    net = [s.net for s in sessions]
    main_net = [s.main_net for s in sessions]  # the edge leaves side bets out
    bets = [s.initial_bet_total for s in sessions]
    hands = sum(s.hands for s in sessions)
    total_bet = sum(bets)
    edge = sum(main_net) / total_bet if total_bet else 0.0
    if n > 1 and total_bet:
        resid = [x - edge * b for x, b in zip(main_net, bets)]
        edge_se = _std(resid) / ((total_bet / n) * math.sqrt(n))
    else:
        edge_se = None  # undefined with a single session
    ordered = sorted(net)
    return {
        "sessions": n,
        "mean_net": sum(net) / n,
        "median_net": _percentile(ordered, 50),
        "p05_net": _percentile(ordered, 5),
        "p95_net": _percentile(ordered, 95),
        "prob_profit": sum(x > 1e-9 for x in net) / n,
        "prob_ruin": sum(s.ruined for s in sessions) / n,
        "prob_target": sum(s.hit_target for s in sessions) / n,
        "prob_stop_loss": sum(s.hit_stop_loss for s in sessions) / n,
        "avg_hands": hands / n,
        "avg_bet": total_bet / hands if hands else 0.0,
        "edge_pct": 100 * edge,
        "edge_se_pct": None if edge_se is None else 100 * edge_se,
        "ev_per_hand": sum(net) / hands if hands else 0.0,
        "avg_max_drawdown": sum(s.max_drawdown for s in sessions) / n,
        "start": sessions[0].start,
        "mean_final": sum(s.final for s in sessions) / n,
        **interval_stats(sessions),
        **side_bet_stats(sessions),
    }


def bankroll_bands(sessions: list[SessionResult], rounds: int) -> dict[str, list[float]]:
    """Per-round bankroll percentiles across sessions, at up to MAX_POINTS
    rounds. A session that stopped early keeps its final bankroll."""
    idx = _indices(rounds)
    bands: dict[str, list[float]] = {"round": idx, "p05": [], "p25": [], "p50": [], "p75": [], "p95": [], "mean": []}
    for r in idx:
        col = sorted(s.path[min(r, len(s.path) - 1)] for s in sessions)
        for p in (5, 25, 50, 75, 95):
            bands[f"p{p:02d}"].append(_percentile(col, p))
        bands["mean"].append(sum(col) / len(col))
    return bands


def _indices(rounds: int) -> list[int]:
    if rounds <= MAX_POINTS:
        return list(range(rounds + 1))
    step = rounds / MAX_POINTS
    return sorted({round(i * step) for i in range(MAX_POINTS)} | {rounds})


def _downsample(path: list[float], rounds: int) -> list[float]:
    return [path[min(r, len(path) - 1)] for r in _indices(rounds)]


def _percentile(ordered: list[float], p: float) -> float:
    """Linear interpolation, like numpy's default."""
    k = (len(ordered) - 1) * p / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _std(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
