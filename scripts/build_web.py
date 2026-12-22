"""Build the browser playground into a folder of static files.

    python scripts/build_web.py            # writes build/web/
    python -m http.server -d build/web     # then open http://localhost:8000

The output is plain files (the page plus ``blackjack_sim.zip``), so any static
host works; the GitHub Pages workflow publishes exactly this folder.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The RL package needs gymnasium, which the browser doesn't have.
SKIP_DIRS = {"__pycache__", "rl"}
sys.path.insert(0, str(ROOT))

from blackjack_sim.engine import GAME_MODES, PAYTABLES, Rules  # noqa: E402
from blackjack_sim.strategies import PLAY_STRATEGIES  # noqa: E402


def games_js() -> str:
    """The games and side bets the page offers, taken from the package so the
    two can't disagree: each game's rules in full, and the class with its chart."""
    modes = {}
    for key, mode in GAME_MODES.items():
        chart = PLAY_STRATEGIES[mode.strategy]
        modes[key] = {
            "label": mode.label,
            "description": mode.description,
            "chart": {"name": chart.__name__, "module": chart.__module__},
            "rules": Rules(**mode.rules).to_dict(),
        }
    return (
        "// Written by scripts/build_web.py.\n"
        f"window.GAME_MODES = {json.dumps(modes, indent=2)};\n"
        f"window.PAYTABLES = {json.dumps(PAYTABLES, indent=2)};\n"
    )


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)
    (out / "games.js").write_text(games_js())
    package = ROOT / "blackjack_sim"
    with zipfile.ZipFile(out / "blackjack_sim.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package.rglob("*.py")):
            rel = path.relative_to(package)
            if SKIP_DIRS.intersection(rel.parts[:-1]):
                continue
            zf.write(path, Path("blackjack_sim") / rel)
    (out / ".nojekyll").touch()
    return out


if __name__ == "__main__":
    target = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "web")
    print(f"Built {target}")
