"""Named game modes: the rule fields that turn the engine into another game.

A mode is only a starting point; every field can still be overridden::

    game_rules("spanish_21", dealer_hits_soft_17=False)
    Rules.from_dict({"game_mode": "spanish_21", "dealer_hits_soft_17": False})

``strategy`` is the play strategy made for the mode ("basic" is only right for
the standard game).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .rules import Rules


@dataclass(frozen=True)
class GameMode:
    label: str
    description: str
    strategy: str
    rules: dict[str, Any] = field(default_factory=dict)


GAME_MODES: dict[str, GameMode] = {
    "standard": GameMode("Blackjack", "The standard game.", "basic"),
    "free_bet": GameMode(
        "Free Bet Blackjack",
        "The casino pays for doubling a hard 9-11 and for splitting any pair except tens. "
        "In return a dealer 22 pushes.",
        "free_bet_basic",
        {
            "dealer_hits_soft_17": True,
            "dealer_22_pushes": True,
            "free_doubles": True,
            "free_splits": True,
            "resplit_aces": True,
        },
    ),
    "spanish_21": GameMode(
        "Spanish 21",
        "No tens in the shoe. In return a player 21 always wins, some 21s pay a bonus, and you may "
        "double on any number of cards, surrender after doubling, and hit split aces.",
        "spanish_21_basic",
        {
            "spanish_deck": True,
            "dealer_hits_soft_17": True,
            "player_21_wins": True,
            "bonus_21": True,
            "double_any_cards": True,
            "double_rescue": True,
            "surrender": "late",
            "resplit_aces": True,
            "hit_split_aces": True,
        },
    ),
    "switch": GameMode(
        "Blackjack Switch",
        "Play two hands with equal bets and swap their second cards if you like. "
        "In return blackjack pays 1:1 and a dealer 22 pushes.",
        "switch_basic",
        {
            "switch": True,
            "dealer_hits_soft_17": True,
            "dealer_22_pushes": True,
            "blackjack_payout": 1.0,
        },
    ),
}


def mode_fields(name: str) -> dict[str, Any]:
    if name not in GAME_MODES:
        raise ValueError(f"Unknown game mode {name!r}; available: {list(GAME_MODES)}")
    return dict(GAME_MODES[name].rules)


def game_rules(mode: str, **overrides: Any) -> Rules:
    """The :class:`Rules` for a game mode, with any field overridden."""
    return Rules(**{**mode_fields(mode), **overrides})


def basic_strategy_key(rules: Rules) -> str:
    """The basic strategy (its registry key) made for the game ``rules`` describe."""
    if rules.switch:
        return "switch_basic"
    if rules.spanish_deck:
        return "spanish_21_basic"
    if rules.free_doubles or rules.free_splits:
        return "free_bet_basic"
    return "basic"
