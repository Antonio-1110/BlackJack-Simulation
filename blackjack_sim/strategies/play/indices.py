"""Index plays: when a card count says to leave basic strategy.

Each play has two actions and an index. At or above that true count take the
first action, below it the second. The plays are the ones worth the most: Don
Schlesinger's "Illustrious 18" and "Fab 4" surrenders.

The Hi-Lo S17 row holds the published numbers. The rest were computed with
``scripts/compute_indices.py`` for 6 decks and rounded to whole numbers; for
Hi-Lo S17 it gives the published number in all but two plays (10 v A and
15 v A), which come out one lower and one higher. True counts are per remaining deck. For KO, which is unbalanced, they are
``CountSystem.balanced_true_count`` rather than the raw running count.
"""

from __future__ import annotations

from dataclasses import dataclass

Cell = tuple[int, int]  # (player total or pair card, dealer upcard); Ace = 1

# (total, upcard) -> chart codes (at or above the index, below it)
PLAYS: dict[Cell, tuple[str, str]] = {
    (16, 10): ("S", "H"), (15, 10): ("S", "H"), (10, 10): ("D", "H"), (12, 3): ("S", "H"),
    (12, 2): ("S", "H"), (11, 1): ("D", "H"), (9, 2): ("D", "H"), (10, 1): ("D", "H"),
    (9, 7): ("D", "H"), (16, 9): ("S", "H"), (13, 2): ("S", "H"), (12, 4): ("S", "H"),
    (12, 5): ("S", "H"), (12, 6): ("S", "H"), (13, 3): ("S", "H"),
}
# Hard totals to surrender (where allowed) at or above the index, else play on.
SURRENDERS: tuple[Cell, ...] = ((14, 10), (15, 10), (15, 9), (15, 1))
# Pairs to split at or above the index, else play as basic strategy says.
PAIR_PLAYS: tuple[Cell, ...] = ((10, 5), (10, 6))


@dataclass(frozen=True)
class Indices:
    plays: dict[Cell, int]
    surrenders: dict[Cell, int]
    pairs: dict[Cell, int]
    insurance: int


# One row per system and soft-17 rule;
# system, dealer hits soft 17, insurance, then PLAYS, SURRENDERS and PAIR_PLAYS in order
_TABLE = """
#           rule ins  16vT  15vT  10vT  12v3  12v2  11vA   9v2  10vA   9v7  16v9  13v2  12v4  12v5  12v6  13v3  14vT  15vT  15v9  15vA  10v5  10v6
hi_lo        S17  3     0     4     4     2     3     1     1     4     3     5    -1     0    -2    -1    -2     3     0     2     1     5     4
hi_lo        H17  3     0     4     4     1     3    -1     1     2     3     5    -1     0    -2    -4    -3     3     0     2    -1     5     4
hi_opt_i     S17  3     0     3     4     1     2     1     1     3     3     4    -1     0    -1    -1    -2     3     0     2     1     4     4
hi_opt_i     H17  3     0     3     4     1     2     0     1     2     3     4    -1     0    -1    -3    -2     3     0     2    -1     4     4
hi_opt_ii    S17  4     0     6     7     2     4     1     1     6     6     7    -1     0    -2    -1    -3     4    -1     4     3     8     7
hi_opt_ii    H17  4     0     6     7     2     4    -1     1     4     6     7    -2     0    -2    -5    -4     4    -1     4    -1     8     6
omega_ii     S17  5     0     6     8     2     5     2     2     6     6     9    -1     0    -3    -1    -3     4    -1     4     3     8     8
omega_ii     H17  5     0     6     8     2     4    -1     2     5     6     9    -2    -1    -3    -6    -4     4    -1     4    -1     8     7
zen          S17  5     0     6     6     2     5     1     1     6     6    10    -1     0    -2    -1    -3     4    -1     4     3     8     8
zen          H17  5     0     6     6     2     4    -1     1     4     6    10    -2     0    -3    -6    -4     4    -1     4    -1     8     7
wong_halves  S17  3     0     4     4     2     3     1     1     4     4     5    -1     0    -2    -1    -2     3     0     2     2     5     5
wong_halves  H17  3     0     4     4     1     3    -1     1     3     4     5    -1     0    -2    -4    -2     3     0     2    -1     5     4
ko           S17  3     0     4     3     2     3     1     1     3     4     8    -1     0    -2    -1    -2     3     0     3     2     5     5
ko           H17  3     0     4     3     1     3    -1     1     2     4     8    -1     0    -2    -4    -3     3     0     3    -1     5     4
"""


def _parse(table: str) -> dict[tuple[str, bool], Indices]:
    result = {}
    cells = (*PLAYS, *SURRENDERS, *PAIR_PLAYS)
    a, b = len(PLAYS), len(PLAYS) + len(SURRENDERS)
    for line in table.strip().splitlines():
        if line.startswith("#"):
            continue
        system, rule, insurance, *numbers = line.split()
        row = list(zip(cells, numbers, strict=True))
        plays, surrenders, pairs = (
            {cell: int(n) for cell, n in part} for part in (row[:a], row[a:b], row[b:])
        )
        result[system, rule == "H17"] = Indices(plays, surrenders, pairs, int(insurance))
    return result


INDICES = _parse(_TABLE)
"""``INDICES[system key, dealer hits soft 17]`` for every system in ``engine.SYSTEMS``."""
