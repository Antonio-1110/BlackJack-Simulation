"""Read-only views of the game state, handed to strategies.

A strategy should only know what a player at a real table could know (README
section 4). The engine's own :class:`~.cards.Shoe` and :class:`~.hand.Hand`
hold more than that (the order of the remaining cards, the shoe's random
generator) and can be changed. Strategies therefore get these thin wrappers
instead: they expose the public fields only, as read-only properties, and
return tuples rather than the engine's lists.

Python can't truly hide an object from code running in the same process, so
the wrapped object is still reachable through the underscore attribute. The
browser Strategy Lab rejects code that reaches for underscore attributes (see
``blackjack_sim.playground.check_fair``); here the views stop honest mistakes,
such as mutating ``shoe.seen`` or a hand's card list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cards import format_cards

if TYPE_CHECKING:
    from .cards import Shoe
    from .hand import Hand, Outcome


class ShoeView:
    """What a card counter can know about the shoe. See README section 4."""

    __slots__ = ("_shoe",)

    def __init__(self, shoe: Shoe) -> None:
        object.__setattr__(self, "_shoe", shoe)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"ShoeView is read-only (can't set {name!r})")

    @property
    def seen(self) -> tuple[int, ...]:
        """Cards seen face up since the shuffle, by value (index 1 = Ace … 10)."""
        return tuple(self._shoe.seen)

    @property
    def seen_total(self) -> int:
        return self._shoe.seen_total

    @property
    def unseen_cards(self) -> int:
        return self._shoe.total_cards - self._shoe.seen_total

    @property
    def decks_remaining(self) -> float:
        return self._shoe.decks_remaining

    @property
    def num_decks(self) -> int:
        return self._shoe.num_decks

    @property
    def total_cards(self) -> int:
        return self._shoe.total_cards

    @property
    def cards_per_deck(self) -> int:
        return self._shoe.cards_per_deck

    @property
    def penetration(self) -> float:
        return self._shoe.penetration

    @property
    def burn_cards(self) -> int:
        return self._shoe.burn_cards

    @property
    def dealt(self) -> int:
        return self._shoe.dealt

    @property
    def needs_shuffle(self) -> bool:
        return self._shoe.needs_shuffle

    @property
    def shuffles(self) -> int:
        return self._shoe.shuffles

    def __repr__(self) -> str:
        s = self._shoe
        return (
            f"ShoeView({s.num_decks} decks, dealt {s.dealt}/{s.total_cards}, "
            f"seen {s.seen_total})"
        )


class HandView:
    """A player's hand, read-only. Same fields as :class:`~.hand.Hand`, except
    that ``cards`` is a tuple."""

    __slots__ = ("_hand",)

    def __init__(self, hand: Hand) -> None:
        object.__setattr__(self, "_hand", hand)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"HandView is read-only (can't set {name!r})")

    @property
    def cards(self) -> tuple[int, ...]:
        return tuple(self._hand.cards)

    @property
    def suits(self) -> tuple[int, ...]:
        """Suits of ``cards`` (0-3 = clubs, diamonds, hearts, spades). Empty
        when the shoe doesn't deal suits."""
        return tuple(self._hand.suits)

    @property
    def total(self) -> int:
        h = self._hand
        return h.hard + 10 if h.has_ace and h.hard <= 11 else h.hard

    @property
    def is_soft(self) -> bool:
        h = self._hand
        return h.has_ace and h.hard <= 11

    @property
    def hard(self) -> int:
        return self._hand.hard

    @property
    def has_ace(self) -> bool:
        return self._hand.has_ace

    @property
    def is_bust(self) -> bool:
        return self._hand.hard > 21

    @property
    def is_pair(self) -> bool:
        return self._hand.is_pair

    @property
    def pair_value(self) -> int:
        return self._hand.pair_value

    @property
    def is_blackjack(self) -> bool:
        return self._hand.is_blackjack

    @property
    def is_split(self) -> bool:
        return self._hand.split_depth > 0

    @property
    def split_depth(self) -> int:
        return self._hand.split_depth

    @property
    def from_split_aces(self) -> bool:
        return self._hand.from_split_aces

    @property
    def bet(self) -> float:
        return self._hand.bet

    @property
    def free_bet(self) -> float:
        """The part of ``bet`` that is the casino's money (free bets)."""
        return self._hand.free_bet

    @property
    def switched(self) -> bool:
        return self._hand.switched

    @property
    def doubled(self) -> bool:
        return self._hand.doubled

    @property
    def surrendered(self) -> bool:
        return self._hand.surrendered

    @property
    def done(self) -> bool:
        return self._hand.done

    @property
    def outcome(self) -> Outcome | None:
        return self._hand.outcome

    @property
    def net(self) -> float:
        return self._hand.net

    def __repr__(self) -> str:
        soft = "soft " if self.is_soft else ""
        return f"Hand([{format_cards(self._hand.cards, self._hand.suits)}] {soft}{self.total}, bet={self.bet})"
