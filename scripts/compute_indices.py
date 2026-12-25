"""Work out the index plays in ``blackjack_sim/strategies/play/indices.py``.

    python scripts/compute_indices.py             # every system (about a minute)
    python scripts/compute_indices.py hi_lo ko    # only these

Prints the exact true count at which each play changes, for 6 decks with half
the shoe unseen, double after split and late surrender. The tables hold these
rounded to the nearest whole number.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

from blackjack_sim.engine import SYSTEMS, Action, Rules
from blackjack_sim.optimal import critical_count, insurance_count
from blackjack_sim.strategies.play.indices import PAIR_PLAYS, PLAYS, SURRENDERS

ACTIONS = {"S": Action.STAND, "H": Action.HIT, "D": Action.DOUBLE}


def two_card_hands(total: int) -> list[tuple[int, int]]:
    return [(a, total - a) for a in range(2, 11) if a < total - a <= 10]


def compute(job: tuple[str, bool, str, tuple[int, int]]) -> float | None:
    name, h17, table, (total, up) = job
    rules = Rules(num_decks=6, dealer_hits_soft_17=h17, surrender="late")
    if table == "plays":
        above, below = (ACTIONS[c] for c in PLAYS[total, up])
        args = two_card_hands(total), up, above, [below]
    elif table == "surrenders":
        args = two_card_hands(total), up, Action.SURRENDER, [Action.HIT, Action.STAND]
    else:
        args = [(total, total)], up, Action.SPLIT, [Action.STAND]
    return critical_count(SYSTEMS[name], rules, *args)


def main() -> None:
    names = sys.argv[1:] or list(SYSTEMS)
    tables = {"plays": PLAYS, "surrenders": SURRENDERS, "pairs": PAIR_PLAYS}
    jobs = [
        (name, h17, table, cell)
        for name in names for h17 in (False, True) for table, cells in tables.items() for cell in cells
    ]
    with ProcessPoolExecutor() as pool:
        found = dict(zip(jobs, pool.map(compute, jobs)))
    for name in names:
        print(f"\n{SYSTEMS[name].name}: insurance {insurance_count(SYSTEMS[name], 6):.2f}")
        for table, cells in tables.items():
            for cell in cells:
                values = [found[name, h17, table, cell] for h17 in (False, True)]
                print(f"  {table:<10} {cell!s:<9}", *(
                    f"{label} {'never' if v is None else format(v, '.2f'):>6}" for label, v in zip(("S17", "H17"), values)
                ))


if __name__ == "__main__":
    main()
