"""Learn when to bet big on BettingEnv, and compare with the usual bet strategies.

    python scripts/rl_betting.py                      # defaults
    python scripts/rl_betting.py --train 3000000 --sessions 2000 --rules '{"num_decks": 2}'

The learned agent works out how the edge depends on the true count from flat
bets, then sizes bets by the Kelly criterion. Every agent plays the same shoes
with basic strategy, so only the bets differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from blackjack_sim.rl import BetStrategyAgent, BettingEnv, KellyCountAgent, evaluate_betting  # noqa: E402

SPREAD = {"type": "count_spread", "params": {"unit": 10, "max_units": 12}}
FIT = ("intercept", "slope", "variance")


def _evaluate(job: tuple) -> str:
    env_args, agent_args, sessions, seed = job
    env = BettingEnv(**env_args)
    if isinstance(agent_args, dict) and "fraction" in agent_args:
        agent = KellyCountAgent(env, agent_args["fraction"])
        for name in FIT:
            setattr(agent, name, agent_args[name])
    else:
        agent = BetStrategyAgent(env, agent_args)
    return str(evaluate_betting(agent, env, sessions, seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=1_000_000, help="training rounds")
    ap.add_argument("--sessions", type=int, default=400, help="evaluation sessions per agent")
    ap.add_argument("--rounds", type=int, default=1000, help="rounds per session")
    ap.add_argument("--bankroll", type=float, default=5000.0)
    ap.add_argument("--rules", type=json.loads, default=None, help="Rules overrides as JSON")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env_args = {"rules": args.rules, "bankroll": args.bankroll, "rounds": args.rounds}
    agent = KellyCountAgent(BettingEnv(**env_args))
    t = time.perf_counter()
    agent.train(args.train, seed=args.seed)
    print(f"trained on {args.train:,} rounds in {time.perf_counter() - t:.0f}s")
    print(f"learned: edge = {100 * agent.intercept:+.2f}% {100 * agent.slope:+.2f}% per true count, "
          f"variance {agent.variance:.2f}")

    fit = {name: getattr(agent, name) for name in FIT}
    unit = env_args["rules"].get("table_min", 10.0) if env_args["rules"] else 10.0
    spread = {**SPREAD, "params": {**SPREAD["params"], "unit": unit}}
    agents = {
        "flat minimum": {"type": "flat", "params": {"unit": unit}},
        "Hi-Lo spread 1-12": spread,
        "learned, half Kelly": {**fit, "fraction": 0.5},
        "learned, full Kelly": {**fit, "fraction": 1.0},
    }
    print(f"\n{args.sessions:,} sessions of {args.rounds:,} rounds, bankroll {args.bankroll:g}, same shoes:")
    jobs = [(env_args, a, args.sessions, args.seed + 1) for a in agents.values()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for name, line in zip(agents, pool.map(_evaluate, jobs)):
            print(f"  {name:<20} {line}")


if __name__ == "__main__":
    main()
