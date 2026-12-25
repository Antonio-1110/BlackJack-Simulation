"""Table rules.

Every house-rule variation lives here as data, so the engine never needs to be
edited to try a different game. Add a new field here, read it in
:mod:`blackjack_sim.engine.table`, and it becomes configurable from JSON and
the frontend automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from .side_bets import resolve_paytable

DOUBLE_OPTIONS = ("any", "9-11", "10-11")
SURRENDER_OPTIONS = ("none", "late", "early")


@dataclass(frozen=True)
class Rules:
    # Shoe
    num_decks: int = 6
    penetration: float = 0.75
    burn_cards: int = 1
    continuous_shuffle: bool = False
    spanish_deck: bool = False
    """48-card Spanish decks: the four tens are removed (J, Q, K stay)."""

    # Dealer
    dealer_hits_soft_17: bool = False
    dealer_peeks: bool = True
    """US hole-card game. If False (European no-hole-card), the dealer's second
    card is drawn after the players act, and a dealer blackjack takes doubles
    and splits too unless ``no_peek_original_bets_only`` is set."""
    no_peek_original_bets_only: bool = False
    dealer_22_pushes: bool = False
    """A dealer total of exactly 22 pushes every hand still standing, except a
    natural blackjack (Free Bet Blackjack, Blackjack Switch)."""

    # Payouts
    blackjack_payout: float = 1.5
    insurance: bool = True
    player_21_wins: bool = False
    """A player 21 always wins, also against a dealer 21, and a player
    blackjack beats a dealer blackjack (Spanish 21)."""
    bonus_21: bool = False
    """Spanish 21 bonuses for an undoubled 21: five cards 3:2, six 2:1, seven
    or more 3:1; 6-7-8 and 7-7-7 pay 3:2, suited 2:1, all spades 3:1."""

    # Player options
    double_on: str = "any"
    double_any_cards: bool = False
    """Double on any number of cards instead of only the first two."""
    double_after_split: bool = True
    double_rescue: bool = False
    """After doubling, the player may surrender the original bet and take the
    doubled part back."""
    free_doubles: bool = False
    """The casino pays for doubling a two-card hard 9, 10 or 11."""
    free_splits: bool = False
    """The casino pays for splitting any pair except ten-value cards."""
    max_split_hands: int = 4
    resplit_aces: bool = False
    hit_split_aces: bool = False
    surrender: str = "none"
    """``"late"``: after the dealer checked for blackjack. ``"early"``: against
    an Ace or ten the player is asked once, before the dealer checks."""
    charlie_cards: int = 0
    """If > 0, a hand reaching this many cards without busting wins
    automatically (e.g. 5 = "five card Charlie"). 0 disables it."""
    switch: bool = False
    """Blackjack Switch: every seat plays two hands with equal bets and may
    swap their second cards. A 21 made by switching is not a blackjack."""

    # Side bets
    side_bet_paytables: dict[str, Any] = field(default_factory=dict, hash=False)
    """Paytable per side bet where it differs from the default: a name from
    ``side_bets.PAYTABLES`` or an ``{"outcome": payout}`` dict, e.g.
    ``{"21+3": "100-40-30-10-5"}``."""

    # Limits
    table_min: float = 10.0
    table_max: float = 1000.0

    def __post_init__(self) -> None:
        errors = []
        if self.num_decks < 1:
            errors.append("num_decks must be >= 1")
        if not 0.1 <= self.penetration <= 1.0:
            errors.append("penetration must be between 0.1 and 1.0")
        if not 0 <= self.burn_cards < 52 * max(self.num_decks, 1) // 2:
            errors.append("burn_cards must be >= 0 and less than half the shoe")
        if self.double_on not in DOUBLE_OPTIONS:
            errors.append(f"double_on must be one of {DOUBLE_OPTIONS}")
        if self.surrender not in SURRENDER_OPTIONS:
            errors.append(f"surrender must be one of {SURRENDER_OPTIONS}")
        if self.max_split_hands < 1:
            errors.append("max_split_hands must be >= 1 (1 disables splitting)")
        if self.charlie_cards and self.charlie_cards < 3:
            errors.append("charlie_cards must be 0 (off) or >= 3")
        if self.blackjack_payout <= 0:
            errors.append("blackjack_payout must be positive")
        if self.switch and not self.dealer_peeks:
            errors.append("switch needs dealer_peeks")
        if self.switch and self.surrender == "early":
            errors.append("early surrender is not available with switch")
        for name, paytable in self.side_bet_paytables.items():
            try:
                resolve_paytable(name, paytable)
            except ValueError as e:
                errors.append(str(e))
        if self.table_min <= 0 or self.table_max < self.table_min:
            errors.append("need 0 < table_min <= table_max")
        if errors:
            raise ValueError("Invalid rules: " + "; ".join(errors))

    def can_double_total(self, total: int, soft: bool) -> bool:
        if self.double_on == "any":
            return True
        if soft:
            return False
        if self.double_on == "9-11":
            return 9 <= total <= 11
        return 10 <= total <= 11

    @property
    def hands_per_seat(self) -> int:
        """Hands dealt to a seat, each with the full bet (2 in Blackjack Switch)."""
        return 2 if self.switch else 1

    def is_free_double(self, num_cards: int, total: int, soft: bool) -> bool:
        """Whether the casino pays for doubling this hand (if it may double)."""
        return self.free_doubles and num_cards == 2 and not soft and 9 <= total <= 11

    def is_free_split(self, pair_value: int) -> bool:
        """Whether the casino pays for splitting this pair (1 = Aces)."""
        return self.free_splits and pair_value != 10

    # ----------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Rules:
        """Build rules from a dict of fields. ``"game_mode"`` starts from one
        of the :data:`~.modes.GAME_MODES`; the other fields override it."""
        data = dict(data or {})
        if "game_mode" in data:
            from .modes import mode_fields

            data = {**mode_fields(data.pop("game_mode")), **data}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown rule(s): {sorted(unknown)}")
        return cls(**data)
