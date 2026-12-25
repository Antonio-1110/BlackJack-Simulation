"""Play the best strategy for the table's exact rules, worked out from scratch.

The numbers come from :mod:`blackjack_sim.optimal`. Decisions are calculated
when they first come up and then remembered, so the first sessions with a new
rule set take a few extra seconds and later ones run at full speed.
"""

from __future__ import annotations

from ...engine import Action, Decision, Rules
from ...optimal import Chart, optimal_chart
from ..base import Param, PlayStrategy
from ..registry import register_play


@register_play
class OptimalStrategy(PlayStrategy):
    key = "optimal"
    label = "Optimal strategy (computed)"
    description = (
        "The best play for the exact rules and deck count, calculated instead of looked up. "
        "Use it where no standard chart fits: no hole card, Charlie, unusual double or split rules. "
        "It assumes a fresh shoe and does not count cards. The first run with new rules is slower."
    )
    params = (
        Param("exact_cards", bool, False,
              "Use the exact cards in the hand (composition-dependent), not only its total."),
    )

    def reset(self) -> None:
        self._rules: Rules | None = None
        self._chart: Chart | None = None

    def _chart_for(self, rules: Rules) -> Chart:
        if rules is not self._rules:
            self._rules, self._chart = rules, optimal_chart(rules)
        return self._chart

    def play(self, d: Decision) -> Action:
        return self._chart_for(d.rules).action(
            d.hand.cards, d.dealer_value, d.legal, split=d.hand.is_split, exact=self.exact_cards
        )
