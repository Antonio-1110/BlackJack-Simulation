# Blackjack Simulation

[![Strategy Lab](https://img.shields.io/badge/Strategy_Lab-try_it_online-2ea44f)](https://antonio-1110.github.io/BlackJack-Simulation/)
[![Deploy](https://github.com/Antonio-1110/BlackJack-Simulation/actions/workflows/pages.yml/badge.svg)](https://github.com/Antonio-1110/BlackJack-Simulation/actions/workflows/pages.yml)

A blackjack engine plus a Monte Carlo suite for testing **play strategies** (how you
play a hand) and **bet-sizing strategies** (how much you bet each round), with a
Streamlit frontend for configuring and comparing them, and a browser **Strategy Lab**
where you type a strategy in Python and hit Run (see [§13](#13-the-browser-strategy-lab)).

**Try the Strategy Lab online:** <https://antonio-1110.github.io/BlackJack-Simulation/>.
Nothing to install; your code runs in your own browser tab.

To run it locally (Python 3.10+):

```bash
pip install -r requirements.txt        # or: pip install -e ".[app,dev]"
streamlit run app/streamlit_app.py     # the frontend
python -m blackjack_sim run configs/progressions.json   # the same from the CLI
python -m pytest                       # tests
python scripts/build_web.py && python -m http.server -d build/web   # the Strategy Lab
```

Want to add a feature or fix something? [CONTRIBUTING.md](CONTRIBUTING.md) covers the
dev setup, the tests and how work is split into issues.

**Contents**

1. [How a simulation works](#1-how-a-simulation-works)
2. [Designing a play strategy](#2-designing-a-play-strategy)
3. [Designing a bet strategy](#3-designing-a-bet-strategy)
4. [Reference: all the information available](#4-reference-all-the-information-available)
5. [Parameters: making a strategy configurable](#5-parameters-making-a-strategy-configurable)
6. [Registering, running and testing your strategy](#6-registering-running-and-testing-your-strategy)
7. [Design advice and pitfalls](#7-design-advice-and-pitfalls)
8. [Configuring experiments and table rules](#8-configuring-experiments-and-table-rules)
9. [Reading the results](#9-reading-the-results)
10. [Project layout](#10-project-layout)
11. [Validation and history](#11-validation-and-history)
12. [Reinforcement learning: the Gymnasium environments](#12-reinforcement-learning-the-gymnasium-environments)
13. [The browser Strategy Lab](#13-the-browser-strategy-lab)

---

## 1. How a simulation works

A **player profile** (called a *candidate* in configs) is one **play strategy** plus
one **bet strategy**. They are two separate objects with separate jobs:

| | Play strategy | Bet strategy |
|---|---|---|
| Decides | hit / stand / double / split / surrender, and insurance | how much to wager before the cards come out |
| Called | once per decision, possibly several times per round | once per round, before the deal |
| Sees | a `Decision`: your hand, the dealer upcard, legal actions, the shoe | a `BetContext`: bankroll, profit, round number, the shoe |
| Learns results | no | yes, through `update(result)` after every round it played |

An **experiment** plays many independent **sessions** per profile. A session is one
player sitting down with a starting bankroll for up to N rounds. Every round runs
in this order:

```text
 1. Shuffle if the cut card was reached       (shoe counts reset to zero)
 2. bet_strategy.bet(ctx)          -> wager    (clamped to limits, see §3)
 3. Deal: your card, dealer upcard, your card, dealer hole card (face down)
 4. If the upcard is an Ace:  play_strategy.take_insurance(decision)
 5. Dealer peeks; with a blackjack the round ends here
 6. For each of your hands:   play_strategy.play(decision)  until the hand is done
 7. Dealer reveals the hole card and draws
 8. Settle bets
 9. bet_strategy.update(result)
10. Stop the session if you are broke, hit the win target, or hit the stop loss
```

Some decisions are never asked because only one choice is possible. A hand that
reaches 21 stands automatically, a bust ends the hand, and split aces get one card
each unless the rules say otherwise. **You only get asked when you really have a
choice.**

---

## 2. Designing a play strategy

Subclass `PlayStrategy`, give it a unique `key`, and implement `play(decision)`.
It must return **one of `decision.legal`**. Returning anything else raises an
error, so you can't accidentally cheat the rules.

```python
from blackjack_sim.engine import Action
from blackjack_sim.strategies import Param, PlayStrategy, register_play


@register_play
class DealerBustHunter(PlayStrategy):
    """Stand early against weak dealer upcards, otherwise draw to 17."""

    key = "bust_hunter"
    label = "Dealer bust hunter"
    description = "Stand on 12+ against a 2-6, hit to 17 against 7-A, double 10/11 against weak cards."
    params = (Param("stand_vs_weak", int, 12, "Stand on this total or more against 2-6.", 12, 21),)

    def play(self, d):
        total = d.hand.total
        weak_dealer = 2 <= d.dealer_value <= 6

        if Action.DOUBLE in d.legal and total in (10, 11) and weak_dealer:
            return Action.DOUBLE
        if weak_dealer and total >= self.stand_vs_weak and not d.hand.is_soft:
            return Action.STAND
        return Action.HIT if total < 17 else Action.STAND
```

That is a complete, working strategy. It shows up in the frontend's *Play strategy*
dropdown and in configs as `{"type": "bust_hunter"}`.

**Handling each action.** Check `Action.X in d.legal` before choosing `DOUBLE`,
`SPLIT` or `SURRENDER`. Whether they're allowed depends on the table rules, the
number of cards, earlier splits and your remaining bankroll. `HIT` and `STAND` are
always legal when you're asked, except on split aces, where only `STAND` (and
possibly a re-split) is allowed.

| Action | Legal when |
|---|---|
| `STAND` | always |
| `HIT` | always, except split aces when `hit_split_aces` is off |
| `DOUBLE` | first two cards of a hand; total allowed by `double_on`; after a split only with `double_after_split`; you can afford another bet |
| `SPLIT` | two cards of equal value (any two ten-value cards count); fewer than `max_split_hands` hands; aces again only with `resplit_aces`; you can afford it |
| `SURRENDER` | `surrender` is `"late"` or `"early"`; first two cards; not after a split |

**Insurance** is a separate question. When the dealer shows an Ace, the engine calls
`take_insurance(decision)`, which returns `True` or `False`. The default is
`False`: insurance is a losing bet unless you are counting cards.

**Other yes/no questions.** Some rules (§8) add a question of their own. Each is a
method that returns `True` or `False`, and the default is always `False`, so a
strategy that doesn't know about them still works:

| Method | Asked when | `True` means |
|---|---|---|
| `take_early_surrender(d)` | `surrender = "early"` and the dealer shows an Ace or ten, before the dealer checks for blackjack | give up half the bet |
| `rescue_double(d)` | `double_rescue` is on and you doubled without busting or reaching 21 | give up the original bet, take the doubled part back |
| `switch_cards(d)` | `switch` is on; `d.hand` and `d.other_hand` are your two hands | swap their second cards |

**Building on basic strategy.** Most good strategies are "basic strategy, except…".
Subclass `BasicStrategy` and override only the cases you care about:

```python
from blackjack_sim.engine import HI_LO, Action
from blackjack_sim.strategies import register_play
from blackjack_sim.strategies.play.basic import BasicStrategy


@register_play
class BasicPlus16v10(BasicStrategy):
    key = "basic_plus_16v10"
    label = "Basic + count-based 16 v 10"
    description = "Basic strategy, but stand on hard 16 vs 10 when the Hi-Lo true count is positive."

    def play(self, d):
        hand = d.hand
        if (hand.total == 16 and not hand.is_soft and d.dealer_value == 10
                and HI_LO.true_count(d.shoe) > 0 and Action.SURRENDER not in d.legal):
            return Action.STAND
        return super().play(d)  # everything else: the normal chart

    def take_insurance(self, d):
        return HI_LO.true_count(d.shoe) >= 3
```

---

## 3. Designing a bet strategy

Subclass `BetStrategy` and implement `bet(ctx)`. Optionally implement
`update(result)` to learn from each round, and `reset()` to set up per-session
state.

```python
from blackjack_sim.strategies import BetStrategy, Param, register_bet


@register_bet
class PressWhenAhead(BetStrategy):
    """Bet more while the session is in profit, go back to one unit after two losses in a row."""

    key = "press_when_ahead"
    label = "Press when ahead"
    params = (
        Param("unit", float, 10.0, "Base bet.", 1.0),
        Param("press_units", float, 3.0, "Units to bet while in profit.", 1.0),
    )

    def reset(self):                     # called at the start of every session
        self.losses_in_a_row = 0

    def bet(self, ctx):
        if self.losses_in_a_row >= 2 or ctx.profit <= 0:
            return self.unit
        return self.unit * self.press_units

    def update(self, result):            # called after every round you played
        self.losses_in_a_row = self.losses_in_a_row + 1 if result.lost else 0
```

**What happens to the number you return:**

| You return | What is actually bet |
|---|---|
| `> 0` | clamped to `[table_min, table_max]`, and never more than your bankroll |
| `0` or less | you **sit out** this round. Cards are still dealt to the dealer and other seats, so the shoe advances and the count keeps moving, and `update()` is not called |

The session ends as **ruined** when your bankroll drops below the table minimum.
You always know the bet that was really placed, because `result.initial_bet` in
`update()` holds it.

**Counting-based betting.** `ctx.shoe` is the live shoe, already shuffled if a
shuffle was due, so a fresh shoe reads a count of zero. The count helpers take it
directly:

```python
import math

from blackjack_sim.engine import get_system
from blackjack_sim.strategies import BetStrategy, Param, register_bet


@register_bet
class SimpleSpread(BetStrategy):
    key = "simple_spread"
    label = "Simple count spread"
    params = (
        Param("unit", float, 10.0, "Base bet.", 1.0),
        Param("system", str, "hi_lo", "Counting system.", choices=("hi_lo", "omega_ii", "zen")),
    )

    def bet(self, ctx):
        tc = math.floor(get_system(self.system).true_count(ctx.shoe))
        if tc < -1:
            return 0                                # sit out bad shoes
        return self.unit * min(8, max(1, tc))       # 1 to 8 units
```

---

## 4. Reference: all the information available

### What a play strategy sees: `Decision`

| Field | Type | Meaning |
|---|---|---|
| `d.kind` | `str` | `"play"`, or a yes/no question: `"insurance"`, `"early_surrender"`, `"rescue"`, `"switch"` (each routed to its own method for you, see §2) |
| `d.hand` | `HandView` | the hand being played (see below) |
| `d.dealer_value` | `int` | dealer upcard value, **1 = Ace**, 2-10 (faces are 10) |
| `d.dealer_up` | `int` | dealer upcard rank 1-13, if you care about J/Q/K |
| `d.legal` | `tuple[Action]` | what you're allowed to do right now |
| `d.hand_index` / `d.num_hands` | `int` | which of your hands this is, and how many you have (after splits) |
| `d.rules` | `Rules` | the table rules (see §8), e.g. `d.rules.dealer_hits_soft_17` |
| `d.shoe` | `ShoeView` | card-counting information (see below) |
| `d.seat` | `int` | your seat number (0 unless several profiles share a table, see §8) |
| `d.other_hand` | `HandView` or `None` | your second hand, only for the switch question |

### A hand: `HandView`

A read-only view of the hand: you can read every field below but not change it.

| Field | Meaning |
|---|---|
| `hand.total` | best total, with an Ace counted as 11 when that doesn't bust |
| `hand.is_soft` | `True` if an Ace is currently counted as 11 |
| `hand.hard` | total with every Ace counted as 1 |
| `hand.cards` | tuple of ranks, 1 = Ace, 11/12/13 = J/Q/K |
| `hand.is_pair`, `hand.pair_value` | two cards of equal value, and that value (1 = Aces) |
| `hand.is_blackjack` | natural 21 (never true after a split) |
| `hand.is_split`, `hand.split_depth` | whether the hand came from a split, and how many splits deep |
| `hand.from_split_aces` | hand started from splitting aces |
| `hand.bet`, `hand.doubled` | money on this hand, and whether it was doubled |
| `hand.free_bet` | the part of `hand.bet` the casino put up (Free Bet Blackjack) |
| `hand.suits` | tuple of suits, 0-3 = clubs, diamonds, hearts, spades; empty unless side bets or the Spanish 21 bonuses need suits |

### Counting information: `ShoeView`

Everything a real player could legitimately know from watching the table, as a
read-only view of the shoe (`seen` is a tuple):

| Field | Meaning |
|---|---|
| `shoe.seen[v]` | how many cards of value `v` (1 = Ace … 10) have been **seen face up** since the shuffle. This includes other players' cards and the dealer's upcard; the hole card is added once it's turned over |
| `shoe.seen_total` | total cards seen since the shuffle |
| `shoe.unseen_cards` | cards not yet seen (still in the shoe, plus the burn card and the hole card) |
| `shoe.decks_remaining` | `unseen_cards / cards_per_deck`, the divisor for a true count |
| `shoe.cards_per_deck` | 52, or 48 with Spanish decks |
| `shoe.num_decks`, `shoe.total_cards`, `shoe.penetration` | shoe setup |
| `shoe.dealt` | cards drawn since the shuffle |
| `shoe.needs_shuffle` | the cut card has come out (a shuffle happens before the next round) |
| `shoe.shuffles` | number of shuffles so far this session |

Ready-made count systems (`from blackjack_sim.engine import HI_LO, get_system`):

```text
HI_LO.running_count(shoe)      HI_LO.true_count(shoe)
get_system("hi_lo" | "hi_opt_i" | "hi_opt_ii" | "omega_ii" | "zen" | "wong_halves" | "ko")
```

To build your own, pass one tag per card value (Ace first):
`CountSystem("My count", tags=(-1, 1, 1, 1, 1, 1, 0, 0, 0, -1))`.

### What a bet strategy sees: `BetContext`

| Field | Meaning |
|---|---|
| `ctx.bankroll` | current bankroll |
| `ctx.starting_bankroll` | bankroll at the start of the session |
| `ctx.profit` | `bankroll - starting_bankroll` |
| `ctx.round_index` | 0-based round number within the session |
| `ctx.rules` | table rules: `ctx.rules.table_min`, `ctx.rules.table_max`, … |
| `ctx.shoe` | the same `ShoeView`, same fields as above |

### What a bet strategy learns afterwards: `SeatResult` in `update(result)`

| Field | Meaning |
|---|---|
| `result.net` | money won (+) or lost (−) this round, including doubles, splits and insurance |
| `result.won` / `result.lost` | `net > 0` / `net < 0` (a push is neither) |
| `result.initial_bet` | the bet actually placed (after clamping); both hands together in Blackjack Switch |
| `result.wagered` | all your own money risked this round (doubles, splits, insurance included; free bets not) |
| `result.side_bets`, `result.side_net` | side bet results, not part of `net` |
| `result.hands` | the final hands: each has `.cards`, `.total`, `.outcome`, `.net`, `.doubled` |
| `result.insurance_bet`, `result.insurance_net` | insurance taken and its result |

A hand's `.outcome` is one of `blackjack`, `win`, `push`, `lose`, `bust`,
`surrender` (`from blackjack_sim.engine import Outcome`).

### What is deliberately hidden

- **The dealer's hole card**, until it's turned over at the end of the round.
- **The order of the remaining cards.** Strategies get read-only views
  (`HandView`, `ShoeView`), not the engine's `Hand`, `Shoe` or `Table`, so the card
  order and the shoe's random generator aren't on them. Python can't fully hide an
  object, so the view still holds the real one in an underscore attribute: don't
  reach for it. The browser Strategy Lab enforces this and refuses code that reads
  `_` attributes (other than your own `self._x`), uses `getattr` with a computed
  name, `vars`/`eval`/`exec`, or imports `gc`, `inspect`, `sys` and the like.
- **The bankroll, inside a play strategy.** `Decision` doesn't carry it; `legal`
  already leaves out doubles and splits you can't afford.
- **A shared channel between your two strategies.** They only share what's on the
  table, meaning the shoe. If a play decision should depend on your bet, read
  `d.hand.bet`.

---

## 5. Parameters: making a strategy configurable

Everything you list in `params` becomes an attribute (`self.unit`), a JSON config
field and a frontend widget, with validation for free.

```text
Param(name, kind, default, help="", min=None, max=None, step=None, choices=None)
```

| `kind` | Frontend widget | Notes |
|---|---|---|
| `int` / `float` | number box | `min` / `max` are enforced; `step` sets the +/- increment |
| `bool` | checkbox | |
| `str` | text box | with `choices=(...)` it becomes a dropdown |

- Use `reset()` for **state that changes during a session**, like streak counters or
  progression levels. It runs once when the object is created and again at the
  start of every session.
- Override `validate()` for checks across parameters, and raise `ValueError`
  with a clear message. The frontend shows it as an error and won't run.
- Need randomness? Use **`self.rng`** (a seeded `random.Random`), never the global
  `random` module. That keeps runs reproducible and keeps the dealt cards identical
  across profiles.

```python
from blackjack_sim.strategies import BetStrategy, Param, register_bet


@register_bet
class RandomLadder(BetStrategy):
    key = "random_ladder"
    label = "Random ladder"
    description = "Bet a random whole number of units between min and max; optionally skip rounds."
    params = (
        Param("unit", float, 10.0, "Money per unit.", 1.0),
        Param("min_units", int, 1, "Smallest bet, in units.", 1),
        Param("max_units", int, 4, "Largest bet, in units.", 1),
        Param("skip_chance", float, 0.0, "Chance to sit a round out.", 0.0, 0.95, 0.05),
    )

    def validate(self):
        if self.max_units < self.min_units:
            raise ValueError("max_units must be at least min_units")

    def bet(self, ctx):
        if self.rng.random() < self.skip_chance:
            return 0
        return self.unit * self.rng.randint(self.min_units, self.max_units)
```

---

## 6. Registering, running and testing your strategy

**Where to put it.** Add a file under `blackjack_sim/strategies/play/` or
`blackjack_sim/strategies/betting/`, then import it in
`blackjack_sim/strategies/__init__.py` next to the built-in ones:

```text
from .play import basic, simple, my_play_strategy
from .betting import counting, progressions, my_bet_strategy
```

The `@register_play` / `@register_bet` decorator does the rest: the strategy
appears in the frontend, in `python -m blackjack_sim strategies`, and in JSON
configs. Keys must be unique.

**Try it quickly** from Python, without the frontend:

```python
from blackjack_sim import Candidate, ExperimentConfig, Rules, SessionSettings, run_experiment

config = ExperimentConfig(
    rules=Rules(num_decks=6),
    session=SessionSettings(rounds=500, sessions=50, bankroll=1000, seed=1),
    candidates=[
        Candidate("Baseline", play={"type": "basic"}, bet={"type": "flat", "params": {"unit": 10}}),
        Candidate("Mine", play={"type": "bust_hunter"}, bet={"type": "press_when_ahead"}),
    ],
)
result = run_experiment(config, workers=1)
print(result.summary_frame()[["edge_pct", "edge_se_pct", "mean_net", "prob_ruin"]])

# Every hand of the first session, to check your logic hand by hand:
for row in result["Mine"].sessions[0].log[:5]:
    print(row["player"], "vs", row["dealer"], "->", row["outcome"], row["net"])
```

**Unit-test a decision** by building the exact situation. `tests/test_strategies.py`
has more examples, and `tests/test_engine.py` shows how to stack the shoe for whole
rounds.

```python
import math
import random

from blackjack_sim.engine import Action, Decision, Hand, Rules, Table
from blackjack_sim.strategies import create_play

table = Table(Rules(), num_seats=1, rng=random.Random(0))
hand = Hand(bet=10)
for card in (10, 2):           # hard 12
    hand.add(card)
legal = table.legal_actions(hand, num_hands=1, available=math.inf)
decision = Decision("play", 0, 0, hand, 1, 4, legal, table.rules, table.shoe)   # dealer shows a 4

assert create_play("bust_hunter")(decision) is Action.STAND
assert create_play("basic")(decision) is Action.STAND
```

The test suite also plays every registered strategy for a few hundred rounds
(`test_every_play_strategy_plays_legal_moves`), so an illegal move shows up as a
failing test.

---

## 7. Design advice and pitfalls

- **Always include a baseline.** Compare against basic strategy with flat betting,
  under the same rules and seed. Because every profile gets the same shuffled
  shoes, the difference is the effect of your strategy, not luck.
- **Know what can and can't work.** Without counting, rounds are (almost)
  independent, so **no bet-sizing scheme changes the edge** (profit per unit bet).
  Progressions only reshape the results: more small wins and rare huge losses
  (Martingale), or the reverse (Paroli). They can still be the right choice if you
  care about something other than expected value, such as the chance of reaching
  a target. The summary reports `prob_target`, `prob_ruin` and percentiles for
  exactly that. Only bets that follow **real information** (the count) change the
  edge.
- **Mind the noise.** One hand has a standard deviation of about 1.15 bets, while
  edges are fractions of a percent. Look at `edge_se_pct` and treat differences
  under about two standard errors as noise. About 1 million hands gives roughly
  ±0.1%.
- **Play decisions are where the edge comes from.** Deviating from basic strategy
  without count information almost always costs money; the *Play strategies*
  preset shows how much.
- **Bet sizing drives risk.** Bigger or more variable bets magnify both the loss
  rate and the swings. Compare `avg_bet`, `sd_per_hand` and `worst_max_drawdown`,
  not just the mean.
- **Table limits and bankroll bite.** A Martingale capped at `table_max`, or one that
  runs out of money, can't recover its losses. That's the real-world failure mode
  the simulator models.
- **Keep state in `reset()`, not `__init__`.** Otherwise one session's streak
  leaks into the next.
- **Say so if your play strategy ignores the bet.** Set `ignores_bet = True` on the
  class when every choice depends only on the cards, the count and the rules: not on
  `d.hand.bet`, `self.rng` or anything remembered between decisions. Profiles that share
  such a play strategy are then simulated once and replayed under each bet strategy,
  with identical results (eight progressions run about 2.5 times faster). Built-in
  basic, threshold and mimic-dealer already do; subclasses have to repeat it.
- **Use `self.rng` for anything random.** A play strategy that uses randomness, or
  draws a different number of cards, will drift onto different cards than the
  baseline. That's still fair, just noisier to compare.

---

## 8. Configuring experiments and table rules

An experiment is a JSON file (or the same settings in the frontend):

```json
{
  "rules":   { "num_decks": 6, "dealer_hits_soft_17": false, "blackjack_payout": 1.5 },
  "session": { "rounds": 1000, "sessions": 1000, "bankroll": 1000, "win_target": 0,
               "stop_loss": 0, "other_players": 0, "seed": 12345 },
  "candidates": [
    { "name": "Flat",       "play": {"type": "basic"}, "bet": {"type": "flat",       "params": {"unit": 10}} },
    { "name": "Martingale", "play": {"type": "basic"}, "bet": {"type": "martingale", "params": {"unit": 10}} }
  ]
}
```

Rules you leave out keep their defaults. `python -m blackjack_sim strategies`
lists every strategy and its parameters; `python -m blackjack_sim init my.json`
writes a full default config to start from.

**Session settings:** `rounds` (maximum per session), `sessions` (Monte Carlo
repetitions), `bankroll`, `win_target` / `stop_loss` (end a session once up/down
that much; 0 = off), `other_players` (extra basic-strategy seats that only use up
cards), `shared_table` and `seed`.

**Several profiles at one table.** By default every profile plays alone, on the same
shuffles as the others. With `"shared_table": true` they all sit at one table instead, in
the order they are listed: they share the shoe, face the same dealer hands and see each
other's cards (up to 7 seats, including `other_players`). Someone who goes broke or hits
a limit leaves, and the rest play on. Use it to watch strategies side by side as in a
casino (`configs/same_table.json` is an example). To measure a small difference, leave it
off: playing the same cards cancels more of the luck than facing the same dealer does.

**Candidates** can also place side bets every round they play:
`"side_bets": {"21+3": 5, "perfect_pairs": 5}` (see below).

**Table rules** (`blackjack_sim/engine/rules.py`):

| Rule | Default | Meaning |
|---|---|---|
| `num_decks` | 6 | decks in the shoe |
| `penetration` | 0.75 | share of the shoe dealt before the cut card |
| `burn_cards` | 1 | cards burned after each shuffle |
| `continuous_shuffle` | false | reshuffle every round (a CSM) |
| `dealer_hits_soft_17` | false | H17 when true, S17 when false |
| `spanish_deck` | false | 48-card decks without the tens |
| `dealer_22_pushes` | false | a dealer 22 pushes every hand except a natural |
| `dealer_peeks` | true | US hole-card game; false = European no-hole-card |
| `no_peek_original_bets_only` | false | no-hole-card: a dealer blackjack only takes the original bet |
| `blackjack_payout` | 1.5 | 1.5 = 3:2, 1.2 = 6:5 |
| `insurance` | true | insurance offered against an Ace |
| `player_21_wins` | false | a player 21 always wins, and a player blackjack beats a dealer blackjack |
| `bonus_21` | false | Spanish 21 bonuses: 5, 6, 7+ card 21 pay 3:2, 2:1, 3:1; 6-7-8 and 7-7-7 pay 3:2, suited 2:1, spades 3:1; not after doubling |
| `double_on` | `"any"` | `"any"`, `"9-11"` or `"10-11"` |
| `double_any_cards` | false | double on any number of cards, not just the first two |
| `double_after_split` | true | DAS |
| `double_rescue` | false | surrender the original bet after doubling |
| `free_doubles` / `free_splits` | false | the casino pays for doubling a two-card hard 9-11 / splitting any pair except tens |
| `max_split_hands` | 4 | hands you can split up to (1 disables splitting) |
| `resplit_aces` / `hit_split_aces` | false | split-aces rules |
| `surrender` | `"none"` | `"none"`, `"late"` or `"early"` (against an Ace or ten: asked before the dealer checks for blackjack) |
| `charlie_cards` | 0 | auto-win with this many cards without busting (0 = off) |
| `switch` | false | Blackjack Switch: two hands with equal bets, second cards may be swapped |
| `side_bet_paytables` | `{}` | paytable per side bet if not the default, e.g. `{"21+3": "100-40-30-10-5"}` |
| `table_min` / `table_max` | 10 / 1000 | betting limits (per hand in Blackjack Switch) |

### Game modes

A game mode is a ready-made set of rules. Name it in a config with
`"rules": {"game_mode": "spanish_21"}`, or in Python with `game_rules("spanish_21")`.
Any other rule you list overrides the mode.

| `game_mode` | Game | Play strategy | What changes |
|---|---|---|---|
| `standard` | Blackjack | `basic` | nothing |
| `free_bet` | Free Bet Blackjack | `free_bet_basic` | free doubles on hard 9-11 and free splits except tens; a dealer 22 pushes; H17 |
| `spanish_21` | Spanish 21 | `spanish_21_basic` | no tens; a player 21 always wins, with bonuses; double on any cards, rescue, late surrender, hit split aces; H17 |
| `switch` | Blackjack Switch | `switch_basic` | two hands whose second cards you may swap; blackjack pays 1:1; a dealer 22 pushes; H17 |

Use the play strategy made for the game: `basic` still runs in the other games but gives
up part of the edge. The charts are for six decks and come from
`scripts/derive_charts.py`. The Spanish 21 "super bonus" (a fixed prize for a suited
7-7-7 against a 7) and redoubling are not modelled.

```python
from blackjack_sim import Candidate, ExperimentConfig, SessionSettings, run_experiment
from blackjack_sim.engine import game_rules

config = ExperimentConfig(
    rules=game_rules("free_bet"),
    session=SessionSettings(rounds=200, sessions=20, bankroll=10_000),
    candidates=[
        Candidate("Free Bet chart", play={"type": "free_bet_basic"}),
        Candidate("Ordinary basic strategy", play={"type": "basic"}, side_bets={"21+3": 5}),
    ],
)
result = run_experiment(config)
print(result.summary_frame()[["edge_pct", "edge_se_pct"]])
print(result.side_bet_rows())   # simulated return next to the exact one
```

### Side bets

Side bets are settled from your first two cards and the dealer's upcard, whatever
happens to the main hand. They are never part of `edge_pct`.

| Side bet | Wins with | Paytables (the first is the default) |
|---|---|---|
| `21+3` | a flush, straight, three of a kind or better from those three cards | `9-1` (everything pays 9:1), `100-40-30-10-5` (suited trips, straight flush, trips, straight, flush) |
| `perfect_pairs` | a pair: same suit, same colour, or mixed | `25-12-6`, `30-10-5` |

A custom paytable is a dict of outcomes, and outcomes you leave out lose:
`"side_bet_paytables": {"21+3": {"flush": 7, "straight": 7}}`. The outcome names and
the place to add a side bet are in `blackjack_sim/engine/side_bets.py`.

To add a new variant, add a field to `Rules` and read it in
`blackjack_sim/engine/table.py`. Add a widget for it in `rules_sidebar()` in the
app.

### The optimal strategy for any rules

Printed charts cover the common games. For anything else, let the calculator work the
best play out from the rules:

```bash
python -m blackjack_sim optimal --decks 6 --no-peek --charlie 5   # chart and house edge
```

It is also a play strategy, so it can be simulated next to the others:
`{"type": "optimal"}`, or with `"params": {"exact_cards": true}` to play by the exact
cards instead of the total. The first run with a new rule set takes a few extra seconds.
From Python:

```python
from blackjack_sim import Rules
from blackjack_sim.optimal import Calculator

calc = Calculator(Rules(num_decks=1, dealer_hits_soft_17=True))
print(calc.action_evs((10, 2), 4))   # expected value of each action for 10,2 v 4
```

It assumes a fresh shoe, and raises an error for a rule it doesn't model, such as the game
modes, early surrender and rescuing a double.

### Index plays for card counters

`{"type": "basic", "params": {"deviations": true, "system": "zen"}}` changes plays with
the count: the Illustrious 18 (insurance among them) and, where late surrender is allowed,
the Fab 4. `system` is any counting system from §4. Give the `count_spread` bet strategy
the same one. KO's indices use a true count corrected for its built-in drift, not the raw
running count.

---

## 9. Reading the results

Per profile, the summary reports:

| Column | Meaning |
|---|---|
| `edge_pct` ± `edge_se_pct` | total profit ÷ total initial bets, in %. This is the number bet sizing can't change without information |
| `mean_net`, `median_net`, `p05_net`, `p95_net`, `std_net` | the distribution of session profit |
| `side_edge_pct` ± `side_edge_se_pct`, `side_mean_net` | side bets only: return per unit bet, and mean profit per session. Shown when a profile places side bets; `mean_net`, `ev_per_hand` and the bankroll figures include them |
| `prob_profit` | share of sessions that ended up |
| `prob_ruin` | share of sessions that fell below the table minimum |
| `prob_target`, `prob_stop_loss` | share of sessions that hit the win target or the stop loss |
| `avg_bet`, `max_bet`, `avg_hands` | how much and how long you played |
| `ev_per_hand`, `sd_per_hand` | expected result and volatility per hand, in money |
| `avg_max_drawdown`, `worst_max_drawdown` | largest peak-to-trough drop in a session |
| `*_ci_low`, `*_ci_high` | 95% confidence intervals for the edge, profit per hand, mean session profit, P(profit) and P(ruin) |

Sessions are the independent samples, so the intervals stay honest for counting and
progression strategies whose rounds depend on each other. To check whether one profile
really beats another, `result.compare("A", "B")` gives the edge difference in
percentage points with a paired 95% interval. Profiles play the same shuffles, so the
paired interval is much tighter than comparing two separate intervals
(`blackjack_sim/simulation/stats.py`).

### Card counting metrics and risk of ruin

These columns come from the profit and variance per round, not from counting ruined
sessions, so you can hold them against the simulated numbers. "Per round" includes the
rounds you sat out.

| Column | Meaning |
|---|---|
| `di` (`di_ci_low`, `di_ci_high`) | desirability index: 1000 × profit per round ÷ its standard deviation. Compares bet spreads and games regardless of bet size |
| `score` | SCORE = DI²: expected profit per 100 rounds for a Kelly bettor with a $10,000 bankroll. Empty without a positive edge |
| `n0` | rounds until the expected profit equals one standard deviation. Lower is better; empty without a positive edge |
| `ror_analytic` | risk of ruin within the session's rounds, from the random-walk formula. Compare with `prob_ruin` |
| `ror_forever` | risk of ruin if you never stop: `exp(-2 × profit × bankroll ÷ variance)`, or 1 without an edge |

SCORE and N0 magnify noise, so check the interval on `di` first: if it includes 0, the
run is too short to say the profile wins at all. The formulas assume bets that are flat
or follow the count. For bets that chase past results, such as a Martingale, trust
`prob_ruin`. They also ignore a win target or stop loss.

**Kelly bet ramps.** `kelly` measures the edge at each count for a profile's play
strategy, works out the bet per count that makes the bankroll grow fastest, and prints
the analytic outlook next to a simulation of that ramp:

```bash
python -m blackjack_sim kelly configs/counting.json --candidate "Hi-Lo 1-12 + I18" --fraction 0.5
```

It ends with a `count_table` bet strategy to paste into a config. The same from Python:

```python
from blackjack_sim import Rules
from blackjack_sim.simulation import kelly_ramp, profile_counts, ramp_outlook
from blackjack_sim.strategies.betting.ramp import format_ramp

profile = profile_counts(Rules(), "basic", system="hi_lo", rounds=20_000)  # use 1,000,000 or more
ramp = kelly_ramp(profile, bankroll=10_000, fraction=0.5, min_bet=10, max_bet=200)
print(format_ramp(ramp))
print(ramp_outlook(profile, ramp, bankroll=10_000, rounds=1_000))
```

In the frontend, *Game → Load this game* sets a game mode's rules and moves profiles from
one basic strategy to the right one; each profile has its own side bets.

The frontend adds bankroll-over-time charts (median or mean, with a 5–95% band),
profit histograms, the edge with its 95% range, a risk-vs-return chart, a hand-by-hand log and CSV downloads.
The CLI writes the same data to `results/<timestamp>/`.

---

## 10. Project layout

```text
blackjack_sim/
├── engine/                 # game mechanics only: no betting systems, no files
│   ├── cards.py            # Shoe (cut card, burn card, tracks seen cards for counting)
│   ├── rules.py            # Rules dataclass: every house rule is a field
│   ├── modes.py            # game modes: named sets of rules (Free Bet, Spanish 21, Switch)
│   ├── side_bets.py        # 21+3 and Perfect Pairs with their paytables
│   ├── hand.py             # Hand, Action, Outcome
│   ├── table.py            # the round engine (a generator that yields Decisions)
│   ├── views.py            # read-only views: what a strategy may see of the shoe and hands
│   └── counting.py         # Hi-Lo, KO, Omega II, Zen, Wong Halves...
├── strategies/
│   ├── base.py             # PlayStrategy / BetStrategy interfaces + Param schema
│   ├── registry.py         # "type" name -> class, used by JSON configs and the UI
│   ├── play/basic.py       # basic strategy (H17/S17, DAS, surrender) + index plays
│   ├── play/indices.py     # Illustrious 18 and Fab 4 numbers for every counting system
│   ├── play/optimal.py     # plays what optimal.py works out for the table's rules
│   ├── play/game_modes.py  # charts for Free Bet, Spanish 21 and Blackjack Switch
│   ├── play/surrender.py   # when basic strategy surrenders early or rescues a double
│   ├── play/simple.py      # threshold, mimic dealer, legacy linear/sigmoid, random
│   ├── play/trained.py     # plays a policy trained with rl/ (bundled ones in play/policies/)
│   ├── betting/progressions.py  # flat, Martingale, Paroli, D'Alembert, Fibonacci,
│   │                            # Oscar's Grind, 1-3-2-6, random volatility, proportional
│   ├── betting/counting.py      # true-count bet spread (with optional Wonging)
│   └── betting/ramp.py          # a bet for each count, e.g. a Kelly ramp
├── optimal.py              # exact EVs, best chart and house edge from the rules
├── playground.py           # runs code typed into the browser Strategy Lab
├── rl/                     # Gymnasium envs (optional dependency)
│   ├── env.py              # BlackjackEnv: one round per episode, action masks
│   ├── agents.py           # random, basic-strategy and tabular Monte Carlo agents
│   ├── betting.py          # BettingEnv: one session per episode, the agent sizes the bets
│   ├── betting_agents.py   # any bet strategy, and a learned Kelly bettor
│   └── policies.py         # save trained policies for the "trained" play strategy
├── simulation/
│   ├── config.py           # ExperimentConfig <-> JSON
│   ├── session.py          # one player + bankroll over N rounds
│   ├── shared_table.py     # the same with several profiles at one table
│   ├── experiment.py       # many sessions per profile, in parallel, + summary stats
│   ├── stats.py            # confidence intervals and paired comparisons (pure Python)
│   ├── replay.py           # simulate the cards once, replay them under many bet strategies
│   ├── risk.py             # risk of ruin, SCORE / N0 / DI, Kelly ramps (pure Python)
│   ├── analysis.py         # dealer outcome table, exact side bet edges
│   └── export.py           # CSV output
└── __main__.py             # CLI
app/streamlit_app.py        # frontend (label_layout.py places its chart labels)
web/                        # the browser Strategy Lab (static page, Python via Pyodide)
scripts/build_web.py        # builds web/ + the zipped package into build/web
scripts/smoke_web.py        # runs the built page's examples the way the browser does
configs/*.json              # example experiments: progressions, counting, play strategies
scripts/rl_vs_basic.py      # train a tabular agent and compare it with basic strategy
scripts/rl_betting.py       # learn bet sizing from the count and compare bet strategies
scripts/derive_charts.py    # derives the game-mode and surrender charts from the rules
scripts/compute_indices.py  # recompute the index plays
scripts/benchmark.py        # rounds per second for a few typical setups
.github/workflows/          # tests + ruff on PRs and main; Pages build and deploy
tests/                      # engine, strategy, simulation, RL env and README-example tests
```

Each layer only depends on the one above it. The engine never imports a strategy,
and strategies never touch files or the UI.

---

## 11. Validation and history

**Validation.** The engine reproduces published results:

- 6-deck S17 DAS 3:2 basic strategy comes out at a −0.42% ± 0.05% edge
  (published ≈ −0.40%).
- H17 costs about 0.2%, late surrender saves about 0.08%, and 6:5 costs about 1.4%.
- Early surrender is worth about 0.6% (6 decks, S17).
- The game modes, 2 to 4 million rounds each with six decks (± is one standard error):

  | Game | Simulated edge | Published |
  |---|---|---|
  | Free Bet, H17 | −1.02% ± 0.05% | −1.04% |
  | Free Bet, S17, late surrender | −0.57% ± 0.05% | −0.52% |
  | Spanish 21, H17 | −0.79% ± 0.07% | −0.78% |
  | Spanish 21, S17 | −0.42% ± 0.06% | −0.37% |
  | Blackjack Switch, H17 | −0.56% ± 0.06% | no source found with exactly these rules; a separate calculation gives −0.56% |

- Exact side bet edges with six decks: 21+3 at 9:1 −3.24%, Perfect Pairs at 25-12-6 −6.11%.
- Dealer bust rates match an exact infinite-deck calculation (`python -m blackjack_sim dealer`).
- The calculator in `optimal.py` reproduces the 6-deck chart cell for cell and puts that
  game at −0.41%. The engine's simulated results agree with its exact edges, no-hole-card
  and Charlie games included.

**Changes from the original prototype.** Fixed in the old `blackjack.py`:

- no natural blackjack payout (it paid 1:1) and no dealer peek
- no double, split, surrender or insurance
- the H17 rule only applied if the dealer's first two cards were soft 17
- soft 21 could be hit, and the sigmoid strategy treated the Ace upcard as 1
- P&L was computed after the fact from a CSV, so bets couldn't react to the count

The Linear, Sigmoid and Discrete strategies live on as `linear`, `sigmoid` and
`threshold`.

## 12. Reinforcement learning: the Gymnasium environments

`blackjack_sim.rl.BlackjackEnv` wraps the round engine as a
[Gymnasium](https://gymnasium.farama.org/) environment. It needs the optional
dependency: `pip install -e ".[rl]"`. Importing `blackjack_sim.rl` also registers
it as `BlackjackSim-v0` for `gymnasium.make`.

| | |
|---|---|
| Episode | one round at a single-seat table; the shoe carries over between episodes and is only reshuffled at the cut card |
| Observation | `Dict`: `player_total`, `soft`, `pair`, `dealer_upcard` (1 = Ace), `num_cards`, `num_hands`, `insurance` (is this an insurance decision), `true_count`; plus `seen` (cards of each value seen since the shuffle) with `shoe_composition=True` |
| Action | `Discrete(5)`: stand, hit, double, split, surrender (`env.actions` has the order). With `offer_insurance=True` it is `Discrete(7)` with insurance / no insurance; otherwise insurance is always declined |
| Legal actions | `env.action_masks()` and `info["action_mask"]`, built from the engine's `decision.legal` (the hook `sb3-contrib`'s `MaskablePPO` looks for) |
| Reward | 0 until the round ends, then the round's net result in units of the initial bet: +1 win, +1.5 blackjack, −2 lost double, −0.5 surrender. Mean episode return is the edge |

Rounds that end without a choice (a natural, a dealer blackjack) are still an
episode, a single step where only stand is legal and `info["auto"]` is set on
reset, so average returns stay equal to the true edge. An illegal action never
raises: it is played as stand (no insurance for an insurance decision),
`info["illegal_action"]` is set and `illegal_action_penalty` (default 0) is
subtracted. The env passes `gymnasium.utils.env_checker.check_env`, and a seed
passed to `reset(seed=...)` reproduces the whole shoe.

```python
from blackjack_sim.rl import BasicStrategyAgent, BlackjackEnv, RandomAgent, evaluate

env = BlackjackEnv(rules={"surrender": "late"})
obs, info = env.reset(seed=0)
print(obs["player_total"], obs["dealer_upcard"], info["action_mask"])

print("basic strategy", evaluate(BasicStrategyAgent(env), env, 2_000, seed=1))
print("random legal  ", evaluate(RandomAgent(0), env, 2_000, seed=1))
```

`scripts/rl_vs_basic.py` trains a tabular Monte Carlo agent on the env and
compares it with basic strategy and a random agent. With the defaults (500k
training rounds) the learned agent agrees with the chart on about 85% of
decisions and loses about 2% per round against basic strategy's 0.4 to 0.8%;
more training rounds close most of the gap (see `monte_carlo` below).

```bash
python scripts/rl_vs_basic.py --train 2000000 --eval 500000
```

### Using a trained policy as a play strategy

Add `--save my_policy.json` to that script (or call `save_agent(agent, path, env)`)
and the `trained` play strategy can use the result anywhere a play strategy goes: a
config, the CLI or the Streamlit app.

```json
{"name": "My policy", "play": {"type": "trained", "params": {"policy": "my_policy.json"}}, "bet": "flat"}
```

`policy` is a path to a `.json` file, relative to where you run the command, or the
name of a policy that ships with the package. There is one, `monte_carlo` (the
default): the tabular agent after 10 million rounds with 6 decks and late surrender.
In a million rounds it lost 0.65% per bet against basic strategy's 0.49% (a gap of
0.16 ± 0.17 points) and it agrees with the chart on about 95% of decisions. Most of the
rest are close calls such as hard 16 against a ten. To repeat the comparison:

```bash
python -m blackjack_sim run configs/trained_policy.json
```

The file lists, per state, the actions from best to worst; the strategy plays the first
legal one, and asks basic strategy about hands the policy never met. The best a play
policy can do is match the optimal chart, so this is mainly a check that the env, the
training and the simulator agree.

A Stable-Baselines3 or sb3-contrib model trained on `BlackjackEnv` works too:
`save_sb3(model, "ppo.json", env)` writes the settings to `ppo.json` and the model to
`ppo.zip` beside it. Playing it needs the same library installed. Loading a model runs
pickled code, so only open model files you trust.

### Bet sizing: `BettingEnv`

`BettingEnv` (`BlackjackSimBetting-v0`) turns it around: the agent picks the bet before
each round and a fixed play strategy plays the hand.

| | |
|---|---|
| Episode | one session: `bankroll` to start with, until it falls below the table minimum (terminated) or `rounds` rounds were played (truncated). The shoe carries over between episodes |
| Observation | `Dict`: `true_count`, `running_count`, `cards_remaining` (unseen share of the shoe), `bankroll` (1 = the starting bankroll); plus `seen` with `shoe_composition=True`. It is taken after any shuffle that is due |
| Action | `Discrete`: the bet levels `bet_units` × the table minimum, default 1, 2, 3, 4, 6, 8, 12. Include 0 to allow sitting out. A bet above the bankroll goes all in |
| Reward | `reward="net"`: the round's result divided by the starting bankroll. `reward="log"`: the change in log bankroll |

The two rewards ask for different things. The best policy for `net` bets the maximum on
any edge, however small. The best policy for `log` is the Kelly bet, which weighs the edge
against the risk to the bankroll.

```python
from blackjack_sim.rl import BetStrategyAgent, BettingEnv, KellyCountAgent, evaluate_betting

env = BettingEnv(bankroll=5_000, rounds=200, reward="log")
agent = KellyCountAgent(env, fraction=0.5)  # half Kelly
agent.train(20_000, seed=0)  # use a million or more for a stable estimate
print(f"edge = {agent.intercept:+.2%} {agent.slope:+.2%} per true count")

print("learned", evaluate_betting(agent, env, 10, seed=1))
print("flat   ", evaluate_betting(BetStrategyAgent(env, "flat"), env, 10, seed=1))
```

`KellyCountAgent` learns how the edge depends on the true count from flat bets, then
picks the level with the best expected log growth. `BetStrategyAgent` runs any strategy
from section 3 through the env, and gives the same bankrolls as the experiment suite
when the levels include the strategy's bets.

Trained on 2 million rounds of the default game, the agent finds an edge of −0.44% plus
0.52% per true count, close to the textbook rule of half a percent per count. Over 2,000
sessions of 1,000 rounds from a bankroll of 5,000 at a 10 to 120 table spread:

| Bets | Profit per session | Edge per unit bet |
|---|---|---|
| Flat minimum | −29 ± 8 | −0.29% |
| Hi-Lo spread 1-12 | +141 ± 25 | +0.69% |
| Learned, half Kelly | +34 ± 13 | +0.27% |
| Learned, full Kelly | +112 ± 21 | +0.67% |

(± is one standard error.) The bets alone turn a losing game into a winning one. The
differences in log growth between the bettors are still within the noise at this size.

```bash
python scripts/rl_betting.py --train 2000000 --sessions 2000
```

---

## 13. The browser Strategy Lab

**Live at <https://antonio-1110.github.io/BlackJack-Simulation/>.**

`web/` is a static page where you write a strategy in a code editor, set the table
(players, decks, penetration, soft 17, insurance and the other house rules) and the
simulation (rounds, sessions, bankroll, stop loss, win target), then hit **Run** to see
your profit, your return per dollar bet, and how the bankroll moves over a session,
next to basic strategy with a flat bet on the same cards. A verdict card charts your
return per $1 with a 95% range against the baseline, and the gap between the two. Its
range comes from comparing the two session by session (§9), and it decides whether the
difference is real or too close to call (and then how many sessions would measure it well).
Every run deals new cards and shows the seed it used. Tick **Repeat the same cards every
run** to keep that seed, for example to compare two versions of your code; typing a seed
ticks it too, and a shared link always repeats the sender's cards.
**Seat the comparison player at your table** puts basic strategy in the next seat, and
the hand log then shows its cards beside yours.

**Game** switches the table to Free Bet, Spanish 21 or Blackjack Switch (§8). Basic
strategy then means that game's own chart, for the baseline and for any part you leave
out, and the page shows the import to build your own version on it. **Side bets** adds
21+3 and Perfect Pairs to your bets, with their return reported separately.

Your work stays in your browser: **Save as…** keeps the code and settings under a name,
**Copy share link** packs them into the URL (nothing is uploaded), **Download .py** /
**Open .py** move strategies in and out, and results download as CSV or JSON. If your
code raises, the line it points at is highlighted in the editor.

There is no server. The page loads [Pyodide](https://pyodide.org) (CPython compiled to
WebAssembly) in a Web Worker and runs this package inside the browser tab, so
anyone's code only ever runs on their own machine. The code in the editor is an
ordinary module like the examples in §2 and §3: define a `PlayStrategy` (or
`BasicStrategy`) subclass, a `BetStrategy` subclass, or both, without registering
them. If you define several of one kind, pick one with `PLAY = MyClass` or
`BET = MyClass`. `blackjack_sim/playground.py` is the glue; it only uses the
pure-Python parts of the package, so the page doesn't download numpy.

To run your own copy locally, for example while changing the page or the engine:

```bash
python scripts/build_web.py              # writes build/web/ (the page + blackjack_sim.zip)
python -m http.server -d build/web       # open http://localhost:8000
```

**Publishing.** `.github/workflows/pages.yml` builds the same folder, runs
`scripts/smoke_web.py` on it (every example strategy, from the zipped package, with
numpy blocked like in the browser), and deploys it to the live site whenever a push to
`main` touches `web/`, `blackjack_sim/` or the build scripts. A merged change shows up a
minute or two later. Pull requests run the same build and smoke test without
deploying, so a change that would break the page fails on the PR. The repository's
Pages source must stay on *GitHub Actions* (Settings → Pages → Build and deployment);
a fork needs that setting once to publish its own copy.

Pyodide runs the simulator roughly three to four times slower than regular Python,
so 50 sessions of 1,000 rounds (plus the baseline) takes several seconds. The
Stop button restarts the Python worker, which also rescues an infinite loop.
