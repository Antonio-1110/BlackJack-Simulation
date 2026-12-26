"""Cards and the shoe.

Cards are plain ``int`` ranks (1 = Ace, 11/12/13 = J/Q/K), which keeps the hot
simulation loop fast. Suits only matter for side bets and the Spanish 21
bonuses, so a shoe built with ``suited=True`` keeps them in a second list next
to the ranks (see :attr:`Shoe.last_suit`). Turning suits on never changes which
ranks a seed deals.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

ACE = 1
RANK_NAMES = {1: "A", 11: "J", 12: "Q", 13: "K"}

# Suits: the two red ones are 1 and 2, so ``suit in RED_SUITS`` gives the colour.
CLUBS, DIAMONDS, HEARTS, SPADES = 0, 1, 2, 3
RED_SUITS = (DIAMONDS, HEARTS)
SUIT_NAMES = "♣♦♥♠"

_RANKS = tuple(range(1, 14))
_SPANISH_RANKS = tuple(r for r in _RANKS if r != 10)  # no tens; J, Q, K stay


def card_value(rank: int) -> int:
    """Blackjack value of a rank, with the Ace counted as 1 and faces as 10."""
    return 10 if rank >= 10 else rank


def card_name(rank: int, suit: int | None = None) -> str:
    name = RANK_NAMES.get(rank, str(rank))
    return name if suit is None else name + SUIT_NAMES[suit]


def format_cards(cards: Iterable[int], suits: Iterable[int] | None = None) -> str:
    if suits:
        return " ".join(card_name(c, s) for c, s in zip(cards, suits, strict=True))
    return " ".join(card_name(c) for c in cards)


def shuffle_cards(cards: list[int], rng: random.Random) -> None:
    """Shuffle ``cards`` in place: a Fisher-Yates shuffle, every order equally
    likely.

    Same algorithm as ``rng.shuffle`` but about twice as fast, because it picks
    each index with one ``rng.random()`` call instead of ``randbelow``. The
    rounding bias of that is under 1 in 10**13 for any real shoe. It is plain
    Python so the browser Strategy Lab (no numpy) deals the same cards for a seed.
    """
    rand = rng.random
    for i in range(len(cards) - 1, 0, -1):
        j = int(rand() * (i + 1))
        cards[i], cards[j] = cards[j], cards[i]


class Shoe:
    """A shuffled multi-deck shoe with a cut card.

    The shoe also tracks which cards have been *seen* (exposed face up) since
    the last shuffle, which is exactly the information a card counter has.
    ``seen[v]`` is the number of seen cards with value ``v`` (1..10).

    ``spanish=True`` uses 48-card Spanish decks (the four tens are removed).
    ``suited=True`` also deals suits: read :attr:`last_suit` after a draw.
    """

    def __init__(
        self,
        num_decks: int,
        penetration: float,
        rng: random.Random,
        burn_cards: int = 1,
        spanish: bool = False,
        suited: bool = False,
    ) -> None:
        if num_decks < 1:
            raise ValueError("num_decks must be >= 1")
        if not 0.0 < penetration <= 1.0:
            raise ValueError("penetration must be in (0, 1]")
        self.num_decks = num_decks
        self.penetration = penetration
        self.burn_cards = burn_cards
        self.rng = rng
        self.suited = suited
        self._ranks = _SPANISH_RANKS if spanish else _RANKS
        self.cards_per_deck = 4 * len(self._ranks)
        self.total_cards = self.cards_per_deck * num_decks
        self._cut_index = int(round(self.total_cards * penetration))
        self._cards: list[int] = []
        self._in_play: list[int] = []  # cards drawn this round (still on the table)
        self._in_play_seen = [0] * 11
        self._suits: list[int] = []  # _suits[i] belongs to _cards[i]; see last_suit
        self._in_play_suits: list[int] = []  # only filled by a mid-round reshuffle
        self._reshuffle_due = False
        self.dealt = 0
        self.seen = [0] * 11  # index by card value 1..10; index 0 unused
        self.seen_total = 0
        self.shuffles = 0
        self.shuffle()

    # ------------------------------------------------------------------ state
    def shuffle(self) -> None:
        self._set_stack(self._full_shoe())
        self.dealt = 0
        self.seen = [0] * 11
        self.seen_total = 0
        self.shuffles += 1
        self._reshuffle_due = False
        self.start_round()
        self._burn()

    def _full_shoe(self) -> list[int]:
        """Every card, unshuffled. In a suited shoe a card is ``rank + 16 *
        suit`` in the same rank order, so both kinds shuffle identically."""
        if not self.suited:
            return list(self._ranks) * (4 * self.num_decks)
        return [r + 16 * s for s in range(4) for r in self._ranks] * self.num_decks

    def _set_stack(self, cards: list[int]) -> None:
        """Shuffle ``cards`` (from :meth:`_full_shoe`) and deal from them."""
        shuffle_cards(cards, self.rng)
        if self.suited:
            self._suits = [c >> 4 for c in cards]
            cards = [c & 15 for c in cards]
        self._cards = cards

    def _burn(self) -> None:
        for _ in range(min(self.burn_cards, len(self._cards) - 1)):
            self._cards.pop()
            self.dealt += 1

    def start_round(self) -> None:
        """Forget which cards are on the table: the previous round's cards are
        now in the discard tray. The table calls this at the start of a round."""
        self._in_play = []
        self._in_play_seen = [0] * 11
        self._in_play_suits = []

    def _reshuffle_discards(self) -> None:
        """The shoe ran out mid-round: shuffle the discards back in.

        Cards still on the table stay out of the new stack, so a round can
        never contain more copies of a rank than the shoe holds. The count
        restarts from the cards on the table that everyone has already seen,
        and a full shuffle is forced before the next round.
        """
        in_play = self._in_play
        if self.suited:
            # The stack is empty, so the suits of the cards drawn from it this
            # round are the first ones in _suits, last drawn first.
            new = len(in_play) - len(self._in_play_suits)
            self._in_play_suits += reversed(self._suits[:new])
            in_play = [r + 16 * s for r, s in zip(in_play, self._in_play_suits, strict=True)]
        left = Counter(self._full_shoe())
        left.subtract(in_play)
        cards = [c for c in sorted(left, key=lambda c: c & 15) for _ in range(left[c])]
        # No cards at all: every one is on the table, nothing left to reshuffle.
        self._set_stack(cards or self._full_shoe())
        self.seen = list(self._in_play_seen)
        self.seen_total = sum(self.seen)
        self.shuffles += 1
        self._reshuffle_due = True
        self._burn()

    @property
    def needs_shuffle(self) -> bool:
        """True once the cut card has been reached (or the discards had to be
        reshuffled mid-round)."""
        return self._reshuffle_due or self.dealt >= self._cut_index

    @property
    def cards_remaining(self) -> int:
        return len(self._cards)

    @property
    def unseen_cards(self) -> int:
        """Cards whose identity a counter does not know (includes the burn card)."""
        return self.total_cards - self.seen_total

    @property
    def decks_remaining(self) -> float:
        return max(self.unseen_cards, 1) / self.cards_per_deck

    @property
    def last_suit(self) -> int:
        """Suit (0-3) of the card drawn last. Only in a suited shoe."""
        return self._suits[len(self._cards)]

    # --------------------------------------------------------------- dealing
    def draw(self) -> int:
        if not self._cards:
            # Reachable with deep penetration and several seats.
            self._reshuffle_discards()
        self.dealt += 1
        card = self._cards.pop()
        self._in_play.append(card)
        return card

    def observe(self, rank: int) -> None:
        """Mark a card as seen by everyone at the table."""
        v = 10 if rank >= 10 else rank
        self.seen[v] += 1
        self.seen_total += 1
        self._in_play_seen[v] += 1

    def draw_seen(self) -> int:
        """``draw()`` followed by ``observe()``, inlined: this is the hottest
        call in the engine (every face-up card goes through it). Keep the two
        in step with this method."""
        if not self._cards:
            self._reshuffle_discards()
        self.dealt += 1
        card = self._cards.pop()
        self._in_play.append(card)
        v = 10 if card >= 10 else card
        self.seen[v] += 1
        self.seen_total += 1
        self._in_play_seen[v] += 1
        return card

    def stack(self, cards: Iterable[int], suits: Iterable[int] | None = None) -> None:
        """Force the next cards to be ``cards`` (first element dealt first).
        In a suited shoe they are all clubs unless ``suits`` is given.

        Only meant for tests and hand-by-hand debugging.
        """
        cards = list(cards)
        if self.suited:
            suits = [CLUBS] * len(cards) if suits is None else list(suits)
            if len(suits) != len(cards):
                raise ValueError("need one suit per card")
            del self._suits[len(self._cards):]
            self._suits.extend(reversed(suits))
        self._cards.extend(reversed(cards))
