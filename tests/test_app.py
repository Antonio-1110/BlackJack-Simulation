"""The Streamlit frontend: label placement, and a run through every view."""

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from label_layout import CHAR_WIDTH, GAP, LEADER_FROM, LINE_HEIGHT, POINT_RADIUS, place_labels  # noqa: E402

W, H = 520, 320


def boxes(xs, ys, texts, spots):
    out = []
    for x, y, t, s in zip(xs, ys, texts, spots):
        w = len(t) * CHAR_WIDTH
        left = x + GAP if s.side == "right" else x - GAP - w
        out.append((left, y + s.offset - LINE_HEIGHT / 2, left + w, y + s.offset + LINE_HEIGHT / 2))
    return out


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def layouts():
    names = ["Flat", "Martingale", "Paroli", "D'Alembert", "Fibonacci", "Oscar's Grind", "Card counter", "1-3-2-6"]
    yield [260.0] * 8, [160.0] * 8, names  # all on one spot
    yield [510.0] * 8, [5.0] * 8, names  # in a corner
    rng = random.Random(0)
    for _ in range(100):
        yield [rng.uniform(200, 300) for _ in names], [rng.uniform(100, 200) for _ in names], names


@pytest.mark.parametrize("stretch", [1, 1.3, 2, 3])
def test_labels_never_overlap_each_other_or_a_point(stretch):
    # Placed for the narrowest plot, then drawn on one ``stretch`` times as wide.
    for xs, ys, names in layouts():
        spots = place_labels(xs, ys, names, W, H)
        xs = [x * stretch for x in xs]
        placed = boxes(xs, ys, names, spots)
        points = [(x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS) for x, y in zip(xs, ys)]
        for i, box in enumerate(placed):
            assert box[0] >= 0 and box[1] >= 0 and box[2] <= W * stretch and box[3] <= H
            assert not any(overlap(box, other) for other in placed[i + 1:] + points)


@pytest.mark.parametrize("stretch", [1, 1.5, 2, 3])
def test_a_leader_line_avoids_other_labels(stretch):
    # The cluster in the progressions preset: some labels have to move.
    xs, ys, names = [56, 95, 106, 128], [84, 104, 108, 121], ["Random vol 0.5", "Random vol 1.0", "Paroli", "1-3-2-6"]
    spots = place_labels(xs, ys, names, W, H)
    xs = [x * stretch for x in xs]
    placed = boxes(xs, ys, names, spots)
    moved = [(x - 1, min(y, y + s.offset), x + 1, max(y, y + s.offset), i)
             for i, (x, y, s) in enumerate(zip(xs, ys, spots)) if abs(s.offset) > LEADER_FROM]
    assert moved
    for *line, i in moved:
        assert not any(overlap(line, box) for j, box in enumerate(placed) if j != i)


def test_a_lone_label_sits_right_beside_its_point():
    (spot,) = place_labels([100], [100], ["Flat"], W, H)
    assert (spot.side, spot.offset) == ("right", 0.0)


def button(app, text):
    return next(b for b in app.button if text in b.label)


def test_loading_a_game_and_placing_a_side_bet():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    app.session_state["config"]["session"].update(sessions=4, rounds=40)
    before = app.session_state["config"]
    app.selectbox(key="game_choice").select("spanish_21").run()
    button(app, "Load this game").click().run()
    assert not app.exception
    config = app.session_state["config"]
    assert config["rules"]["spanish_deck"] and config["rules"]["surrender"] == "late"
    assert config["rules"]["num_decks"] == before["rules"]["num_decks"]
    assert {c["play"]["type"] for c in config["candidates"]} == {"spanish_21_basic"}

    next(n for n in app.number_input if n.label == "21+3").set_value(5.0).run()
    next(n for n in app.number_input if n.label == "Sessions").set_value(4).run()
    button(app, "Run simulation").click().run()
    assert not app.exception
    first, *others = app.session_state["result"].candidates
    assert first.candidate.side_bets == {"21+3": 5.0} and "side_edge_pct" in first.summary
    assert not any(c.candidate.side_bets for c in others)

    # A strategy that can't play this game gives a message, not a traceback.
    next(s for s in app.selectbox if s.label == "Play strategy").select("optimal").run()
    button(app, "Run simulation").click().run()
    assert not app.exception
    assert any("can't be simulated" in e.value for e in app.error)

    # Back to blackjack: nothing of the other game is left.
    app.selectbox(key="game_choice").select("standard").run()
    button(app, "Load this game").click().run()
    assert app.session_state["config"]["rules"] == before["rules"]


@pytest.mark.parametrize("shared", [False, True])
def test_every_view_renders(shared):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    config = json.loads((ROOT / "configs" / "same_table.json").read_text())
    config["session"].update(sessions=4, rounds=40, shared_table=shared)
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    app.session_state["config"] = config
    app.session_state["version"] = 1
    app.session_state["cands"] = [{"uid": i, **c} for i, c in enumerate(config["candidates"])]
    app.session_state["next_uid"] = len(config["candidates"])
    app.run()
    assert not app.exception
    button(app, "Run simulation").click().run()
    assert not app.exception
    assert app.session_state["result"].config.session.shared_table is shared
    for view in ("Bankroll over time", "Profit distribution", "Edge", "Risk vs return", "Hand log", "Export"):
        app.session_state["view"] = view
        app.run()
        assert not app.exception, view
