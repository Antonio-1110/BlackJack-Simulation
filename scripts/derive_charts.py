"""Derive the game-mode strategy charts from the rules.

    python scripts/derive_charts.py                 # every chart
    python scripts/derive_charts.py --mode switch

Prints the tables pasted into ``strategies/play/game_modes.py`` (Free Bet,
Spanish 21, Switch) and ``strategies/play/surrender.py`` (early surrender,
double down rescue).

Method: expected values for every two-card hand against every upcard, given
that the dealer has no blackjack, with cards drawn from the shoe minus the
upcard and the player's first two cards. The composition is then held fixed,
which is accurate enough for the 6-deck charts. Chart rows average over the
two-card hands with the same total. Resplits are modelled as one more split per
hand (four hands in all).
"""

from __future__ import annotations

import argparse
import sys
from functools import cache, lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blackjack_sim.engine import Rules, game_rules  # noqa: E402

UPS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 1)
VALUES = range(1, 11)
# Average payout of a mixed / suited / all-spades 6-7-8 or 7-7-7.
THREE_CARD_BONUS = 1.5 * 60 / 64 + 2 * 3 / 64 + 3 * 1 / 64


def total_of(hard: int, ace: bool) -> int:
    return hard + 10 if ace and hard <= 11 else hard


def deck(rules: Rules, removed: tuple[int, ...]) -> list[float]:
    n = rules.num_decks
    counts = [0] + [4 * n] * 9 + [(12 if rules.spanish_deck else 16) * n]
    for c in removed:
        counts[c] -= 1
    total = sum(counts)
    return [c / total for c in counts]


def dealer_distribution(rules: Rules, p: list[float], up: int) -> tuple[dict[int, float], float]:
    """Final dealer totals given no blackjack, and the blackjack probability."""

    @cache
    def play(hard: int, ace: bool) -> dict[int, float]:
        t = total_of(hard, ace)
        soft_17 = t == 17 and hard == 7
        if t > 17 or (t == 17 and not (soft_17 and rules.dealer_hits_soft_17)):
            return {t: 1.0}
        out: dict[int, float] = {}
        for v in VALUES:
            for k, q in play(hard + v, ace or v == 1).items():
                out[k] = out.get(k, 0.0) + p[v] * q
        return out

    hole_bj = {1: 10, 10: 1}.get(up)
    p_bj = p[hole_bj] if hole_bj else 0.0
    out: dict[int, float] = {}
    for v in VALUES:
        if v != hole_bj:
            for k, q in play(up + v, 1 in (up, v)).items():
                out[k] = out.get(k, 0.0) + p[v] / (1 - p_bj) * q
    return out, p_bj


class Evaluator:
    """Action values for one upcard and one fixed card composition.

    ``own`` is the player's own money on a hand with a bet of 1: 1 normally, 0
    for a hand that came from a free split.
    """

    def __init__(self, rules: Rules, up: int, removed: tuple[int, ...] = ()) -> None:
        self.r = rules
        self.p = deck(rules, (up, *removed))
        self.dealer, self.p_bj = dealer_distribution(rules, self.p, up)
        self.hit = lru_cache(maxsize=None)(self._hit)
        self.from_split = lru_cache(maxsize=None)(self._from_split)

    def stand(self, total: int, own: float = 1, bet: float = 1, payout: float = 1) -> float:
        if total == 21 and self.r.player_21_wins:
            return bet * payout
        ev = 0.0
        for t, q in self.dealer.items():
            if t == 22 and self.r.dealer_22_pushes:
                continue
            if t > 21 or t < total:
                ev += q * bet
            elif t > total:
                ev -= q * own
        return ev

    def after_draw(self, hard: int, ace: bool, n: int, own: float, special: int = 0) -> float:
        """Best value of a hand that just drew its ``n``-th card."""
        if hard > 21:
            return -own
        t = total_of(hard, ace)
        if t == 21:
            payout = 1.0
            if self.r.bonus_21:
                payout = THREE_CARD_BONUS if special else {5: 1.5, 6: 2.0}.get(n, 3.0 if n > 6 else 1.0)
            return self.stand(21, own, payout=payout)
        best = max(self.stand(t, own), self.hit(hard, ace, n, own))
        if self.r.double_any_cards:
            best = max(best, self.double(hard, ace, n, own))
        return best

    def _hit(self, hard: int, ace: bool, n: int, own: float = 1, special: int = 0) -> float:
        """``special`` is the card that completes a 6-7-8 or 7-7-7."""
        n = min(n, 7)
        return sum(
            self.p[v] * self.after_draw(hard + v, ace or v == 1, n + 1, own, v == special) for v in VALUES
        )

    def double(self, hard: int, ace: bool, n: int, own: float = 1) -> float:
        t = total_of(hard, ace)
        own2 = own + (0 if self.r.is_free_double(n, t, t != hard) else 1)
        ev = 0.0
        for v in VALUES:
            h = hard + v
            if h > 21:
                ev -= self.p[v] * own2
                continue
            value = self.stand(total_of(h, ace or v == 1), own2, 2)
            if self.r.double_rescue:
                value = max(value, -min(1, own2))
            ev += self.p[v] * value
        return ev

    def split(self, v: int, own: float = 1, depth: int = 1) -> float:
        return self.from_split(v, own, depth) + self.from_split(v, 0 if self.r.is_free_split(v) else 1, depth)

    def _from_split(self, v: int, own: float, depth: int) -> float:
        ev = 0.0
        for c in VALUES:
            hard, ace = v + c, 1 in (v, c)
            t = total_of(hard, ace)
            if v == 1 and not self.r.hit_split_aces:
                best = self.stand(t, own)
            elif t == 21:
                best = self.stand(21, own)
            else:
                best = max(self.play_values(v, c, own, das=self.r.double_after_split).values())
            if c == v and depth and (v != 1 or self.r.resplit_aces):
                best = max(best, self.split(v, own, depth - 1))
            ev += self.p[c] * best
        return ev

    def play_values(self, a: int, b: int, own: float = 1, das: bool = True) -> dict[str, float]:
        """Values of S, H and D for a two-card hand."""
        hard, ace = a + b, 1 in (a, b)
        special = 0
        if self.r.bonus_21 and {a, b} <= {6, 7, 8} and (a != b or a == 7):
            special = 21 - hard
        out = {
            "S": self.stand(total_of(hard, ace), own),
            "H": self.hit(hard, ace, 2, own, special),
        }
        if das:
            out["D"] = self.double(hard, ace, 2, own)
        return out

    def values(self, a: int, b: int) -> dict[str, float]:
        """Every first decision for the dealt hand a, b (not a natural)."""
        out = self.play_values(a, b)
        if a == b:
            out["P"] = self.split(a)
        return out


# ----------------------------------------------------------------- charts
def two_card_hands(kind: str, total: int) -> list[tuple[int, int]]:
    if kind == "pair":
        return [(total, total)]
    if kind == "soft":
        return [(1, total - 11)]
    return [(a, total - a) for a in range(2, 11) if a < total - a <= 10] or [(total // 2,) * 2]


def averaged(rules: Rules, kind: str, total: int, up: int, own: float = 1) -> dict[str, float]:
    """Action values of a chart row, averaged over its two-card hands."""
    out: dict[str, float] = {}
    weight = 0.0
    for a, b in two_card_hands(kind, total):
        ev = evaluator(rules, up, (a, b))
        base = deck(rules, (up,))
        w = base[a] * base[b]
        weight += w
        values = ev.values(a, b) if own == 1 and kind == "pair" else ev.play_values(a, b, own)
        for k, v in values.items():
            out[k] = out.get(k, 0.0) + w * v
    return {k: v / weight for k, v in out.items()}


@cache
def evaluator(rules: Rules, up: int, removed: tuple[int, ...]) -> Evaluator:
    return Evaluator(rules, up, removed)


def code(values: dict[str, float], surrender: bool) -> str:
    stand_or_hit = "S" if values["S"] >= values["H"] else "H"
    best = max(values, key=values.get)
    if surrender and values[best] < -0.5:
        return "Rp" if best == "P" else "R" + stand_or_hit.lower()
    if best == "D":
        return "D" if stand_or_hit == "H" else "Ds"
    return best


def with_card_limit(rules: Rules, kind: str, total: int, up: int, base: str) -> str:
    """Spanish 21: append the number of cards from which hitting (for a bonus)
    beats the two-card play, e.g. ``S5`` or ``D4``."""
    ev = evaluator(rules, up, ())
    hard, ace = (total - 10, True) if kind == "soft" else (total, False)
    if base not in ("S", "D", "Ds"):
        return base
    for n in range(3, 7):
        values = {"S": ev.stand(total), "H": ev.hit(hard, ace, n), "D": ev.double(hard, ace, n)}
        if max(values, key=values.get) == "H":
            return f"{base}{n}"
    return base


def print_chart(name: str, rules: Rules, own: float = 1, limits: bool = False) -> None:
    surrender = rules.surrender != "none" and own == 1
    rows = {
        "hard": range(5, 18) if limits else range(8, 18),
        "soft": range(12, 21),
        "pair": (1, 10, 9, 8, 7, 6, 5, 4, 3, 2),
    }
    if own != 1:
        rows["pair"] = ()  # free hands resplit for free: always
    for kind, totals in rows.items():
        if not totals:
            continue
        print(f'{name}_{kind.upper()} = _parse(\n    """')
        for total in totals:
            if kind == "soft" and total == 12:
                cells = [code({k: v for k, v in averaged(rules, "pair", 1, up).items() if k != "P"}, False)
                         for up in UPS]
            else:
                cells = []
                for up in UPS:
                    values = averaged(rules, kind, total, up, own)
                    c = code(values, surrender)
                    if kind == "pair" and c not in ("P", "Rp"):
                        c = "-"
                    cells.append(with_card_limit(rules, kind, total, up, c) if limits and kind != "pair" else c)
            label = {1: "A", 10: "T"}.get(total, str(total)) if kind == "pair" else str(total)
            print(f"    {label:>2}: " + " ".join(f"{c:<2}" for c in cells).rstrip())
        print('    """\n)\n')


def print_bonus_hits(rules: Rules) -> None:
    print("# Two-card hands that hit for a 6-7-8 or 7-7-7 where the chart says otherwise")
    for a, b in ((6, 7), (6, 8), (7, 8), (7, 7)):
        ups = []
        for up in UPS:
            row = code(averaged(rules, "hard", a + b, up), True)
            exact = code(evaluator(rules, up, (a, b)).values(a, b), True)
            if row != exact:
                ups.append(f"{up}: {row}->{exact}")
        print(f"#   {a},{b}: {ups}")


def switch_values(rules: Rules) -> None:
    """Value of every two-card hand by upcard, used to decide on the switch."""
    print('SWITCH_VALUES = _parse_values(\n    """')
    for kind, totals in (("hard", range(5, 20)), ("soft", range(13, 22)), ("pair", range(1, 11))):
        for total in totals:
            cells = []
            for up in UPS:
                if kind == "soft" and total == 21:
                    v = evaluator(rules, up, (1, 10)).stand(21)
                else:
                    v = max(averaged(rules, kind, total, up).values())
                cells.append(f"{100 * v:4.0f}")
            print(f"    {kind[0]}{total}: " + " ".join(cells))
    print('    """\n)\n')


def early_surrender() -> None:
    print("# Early surrender: (kind, total) by upcard, unconditional on the dealer's hole card")
    for decks in (1, 2, 6):
        for h17 in (False, True):
            rules = Rules(num_decks=decks, dealer_hits_soft_17=h17)
            for up in (10, 1):
                found: dict[str, list[int]] = {"hard": [], "soft": [], "pair": []}
                for kind, totals in (("hard", range(5, 20)), ("soft", range(13, 21)), ("pair", range(1, 11))):
                    for total in totals:
                        hands = two_card_hands(kind, total)
                        p_bj = sum(evaluator(rules, up, h).p_bj for h in hands) / len(hands)
                        best = max(averaged(rules, kind, total, up).values())
                        if -p_bj + (1 - p_bj) * best < -0.5:
                            found[kind].append(total)
                print(f"#   {decks} deck(s) {'H17' if h17 else 'S17'} v {up}: {found}")


def rescue() -> None:
    print("# Double down rescue: highest total to give up, by upcard")
    for name, make in (
        ("standard", lambda h17: Rules(dealer_hits_soft_17=h17)),
        ("spanish_21", lambda h17: game_rules("spanish_21", dealer_hits_soft_17=h17)),
    ):
        for h17 in (False, True):
            rows = {}
            for up in UPS:
                ev = evaluator(make(h17), up, ())
                rows[up] = max((t for t in range(12, 21) if ev.stand(t) < -0.5), default=0)
            print(f"#   {name} {'H17' if h17 else 'S17'}: {rows}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = ("free_bet", "spanish_21", "switch", "surrender")
    ap.add_argument("--mode", choices=modes, action="append")
    args = ap.parse_args(argv)
    for mode in args.mode or modes:
        if mode == "surrender":
            early_surrender()
            rescue()
            continue
        for h17 in (True, False):
            tag = "H17" if h17 else "S17"
            rules = game_rules(mode, dealer_hits_soft_17=h17, surrender="late")
            if mode == "free_bet":
                print_chart(f"FREE_BET_{tag}", rules)
                print_chart(f"FREE_HAND_{tag}", rules, own=0)
            elif mode == "spanish_21":
                print_chart(f"SPANISH_{tag}", rules, limits=True)
                print_bonus_hits(rules)
            else:
                print_chart(f"SWITCH_{tag}", rules)
                if h17:
                    switch_values(rules)


if __name__ == "__main__":
    main()
