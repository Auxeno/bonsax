"""Run the README's code and draw its pictures: `python assets/generate.py`."""

import os
import re
import sys
from html import escape
from pathlib import Path

ASSETS = Path(__file__).parent
sys.path.append(str(ASSETS.parent / "examples"))

import mining  # noqa: E402

from bonsax import Tree, plot  # noqa: E402
from bonsax.plot import _STYLE, Figure  # noqa: E402

TILE, SECONDS, HOLD = 34, 0.55, 3  # tile size, then seconds per tick and ticks held at the end
LEFT, TOP = 24, 20
GEM = "M0-9L8-2L0 9L-8-2Z"

WORLD_STYLE = """
.bx .board{fill:var(--panel)}
.bx .tile{fill:var(--hover)}
.bx .gem{fill:#79c5f1;stroke:#19191e;stroke-width:1.2;stroke-linejoin:round}
.bx .chest{fill:#e0b271;stroke:#19191e;stroke-width:1.2;stroke-linejoin:round}
.bx .robot{fill:#c4acf1;stroke:#19191e;stroke-width:1.2;stroke-linejoin:round}
.bx .detail{fill:none;stroke:#19191e;stroke-width:1.2;stroke-linecap:round}
.bx .slot{fill:var(--panel);stroke:var(--line)}
.bx .note{fill:var(--muted);font:600 12px system-ui,-apple-system,"Segoe UI",sans-serif}
.bx .note{dominant-baseline:central}
"""
CHEST = (
    '<path class="chest" d="M-10-3Q-10-9-4-9H4Q10-9 10-3V8H-10Z"/>'
    '<path class="detail" d="M-10-1H10M0-3V2"/>'
)
ROBOT = (
    '<path class="detail" d="M0-9V-13" style="stroke:var(--ink)"/>'
    '<rect class="robot" x="-10" y="-9" width="20" height="18" rx="6"/>'
    '<path class="detail" d="M-4-2V1M4-2V1" style="stroke-width:2.6"/>'
)


def run_readme() -> tuple[Tree, dict]:
    """Run the README's Python in order, and return its first tree and observation."""
    Figure.show = lambda self: None
    names, trees = {}, []
    text = (ASSETS.parent / "README.md").read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(block, names)
        trees.append(names["tree"])
    return trees[0], names["obs"]


def run_episode(tree: Tree) -> tuple[list, list]:
    """List every state of an episode, and the observation acted on in each but the last."""
    states, observations = [mining.reset()], []
    while states[-1].delivered < len(mining.GEMS):
        observations.append(mining.observe(states[-1]))
        action, _ = tree.select(observations[-1])
        states.append(mining.step(states[-1], action))
    return states, observations


class Film:
    """Drawings that change over a list of values, one per tick, as CSS animations."""

    def __init__(self) -> None:
        self.rules: list[str] = []

    def _animate(self, first: str, stops: list[tuple[float, str]], timing: str, ticks: int) -> str:
        """Add keyframes and return the attributes that play them, or `first` if nothing moves."""
        if len(stops) == 1:
            return f'style="{first}"'
        name = f"k{len(self.rules)}"
        frames = "".join(f"{100 * at / ticks:.3f}%{{{value}}}" for at, value in stops)
        self.rules.append(
            f"@keyframes {name}{{{frames}}}"
            f".{name}{{animation:{name} {ticks * SECONDS:.2f}s {timing} infinite}}"
        )
        return f'class="{name}" style="{first}"'

    def show(self, drawing: str, visible: list[bool]) -> str:
        """Show a drawing only on some ticks."""
        words = ["visibility:visible" if v else "visibility:hidden" for v in visible]
        if not any(visible):
            return ""
        stops = [(i, w) for i, w in enumerate(words) if i == 0 or w != words[i - 1]]
        return f"<g {self._animate(words[0], stops, 'step-end', len(words))}>{drawing}</g>"

    def move(self, drawing: str, places: list[tuple[float, float]]) -> str:
        """Glide a drawing to its next place in the second half of each tick."""
        words = [f"transform:translate({x}px,{y}px)" for x, y in places]
        stops = [(0.0, words[0])]
        for i in range(1, len(words)):
            if words[i] != words[i - 1]:
                stops += [(i - 0.5, words[i - 1]), (float(i), words[i])]
        return f"<g {self._animate(words[0], stops, 'ease-in-out', len(words))}>{drawing}</g>"


def centre(tile) -> tuple[float, float]:
    """Middle of a tile in the drawing."""
    return LEFT + (int(tile[0]) + 0.5) * TILE, TOP + (int(tile[1]) + 0.5) * TILE


def draw_world(film: Film, states: list) -> str:
    """Draw the gridworld, the bag and the chest's count over a list of states."""
    width, height = mining.WIDTH * TILE, mining.HEIGHT * TILE
    parts = [f'<rect class="board" x="{LEFT}" y="{TOP}" width="{width}" height="{height}" rx="8"/>']
    for x in range(mining.WIDTH):
        for y in range(x % 2, mining.HEIGHT, 2):
            parts.append(
                f'<rect class="tile" x="{LEFT + x * TILE + 1}" y="{TOP + y * TILE + 1}" '
                f'width="{TILE - 2}" height="{TILE - 2}" rx="6"/>'
            )

    x, y = centre(mining.CHEST)
    parts.append(f'<g transform="translate({x} {y})">{CHEST}</g>')
    gem = f'<path class="gem" d="{GEM}"/>'
    for i, tile in enumerate(mining.GEMS):
        x, y = centre(tile)
        placed = f'<g transform="translate({x} {y})">{gem}</g>'
        parts.append(film.show(placed, [bool(s.gems_left[i]) for s in states]))
    parts.append(film.move(ROBOT, [centre(s.robot) for s in states]))

    # Three slots for the bag, then a small chest with the number delivered
    row = TOP + height + 26
    parts.append(f'<text class="note" x="{LEFT}" y="{row}">Bag</text>')
    for slot in range(mining.BAG_SIZE):
        x = LEFT + 46 + slot * 30
        parts.append(
            f'<rect class="slot" x="{x - 13}" y="{row - 13}" width="26" height="26" rx="6"/>'
        )
        placed = f'<g transform="translate({x} {row}) scale(.85)">{gem}</g>'
        parts.append(film.show(placed, [int(s.bag) > slot for s in states]))
    x = LEFT + width
    parts.append(f'<g transform="translate({x - 44} {row}) scale(.8)">{CHEST}</g>')
    for count in sorted({int(s.delivered) for s in states}):
        label = f'<text class="note" x="{x}" y="{row}" text-anchor="end">{count}/6</text>'
        parts.append(film.show(label, [int(s.delivered) == count for s in states]))
    return "".join(parts)


def draw_scene(tree: Tree, states: list, observations: list) -> str:
    """Draw the gridworld beside the tree, one tick per state."""
    film = Film()
    world = draw_world(film, states)

    # Ticks where the tree did the same thing share one drawing
    svgs = [plot(tree, obs).svg for obs in observations]
    bodies = [re.sub(r' id="\w+"', "", svg.split("</style>")[1])[: -len("</svg>")] for svg in svgs]
    bodies = [re.sub(r'<rect class="bg".*?/>', "", body) for body in bodies]
    drawings = [film.show(body, [b == body for b in bodies]) for body in dict.fromkeys(bodies)]

    tree_width, tree_height = map(int, re.findall(r'viewBox="0 0 (\d+) (\d+)"', svgs[0])[0])
    shift = LEFT + mining.WIDTH * TILE + 12
    world_height = TOP + mining.HEIGHT * TILE + 26 + 13 + TOP
    height = max(tree_height, world_height)
    drop = (height - tree_height) // 2
    body = f'{world}<g transform="translate({shift} {drop})">{"".join(drawings)}</g>'
    rules = "@media(prefers-reduced-motion:no-preference){" + "".join(film.rules) + "}"
    return wrap(body, shift + tree_width, height, WORLD_STYLE + rules)


def draw_print(tree: Tree) -> str:
    """Draw what `print(tree)` shows in a terminal."""
    os.environ.pop("NO_COLOR", None)
    terminal, sys.stdout.isatty = sys.stdout.isatty, lambda: True
    lines = repr(tree).split("\n")
    sys.stdout.isatty = terminal

    cell, line_height, parts, longest = 7.8, 20, [], 0
    for row, line in enumerate(lines):
        column, style = 0, ""
        y = 20 + row * line_height
        for code, text in re.findall(r"\x1b\[([\d;]*)m|([^\x1b]+)", line):
            if not text:
                style = "" if code == "0" else style + ";" + code
                continue
            x, w = 24 + column * cell, len(text) * cell
            back, ink = re.search(r"48;2;(\d+;\d+;\d+)", style), "var(--ink)"
            if back:
                fill = back[1].replace(";", ",")
                parts.append(
                    f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{line_height}" '
                    f'fill="rgb({fill})"/>'
                )
                ink = "#19191e"
            elif "150;150;150" in style:
                ink = "var(--muted)"
            weight = "bold" if style == ";1" else "normal"
            parts.append(
                f'<text xml:space="preserve" x="{x:.1f}" y="{y + line_height / 2}" '
                f'textLength="{w:.1f}" style="font-size:13px;font-weight:{weight};fill:{ink};'
                f'white-space:pre;dominant-baseline:central">{escape(text)}</text>'
            )
            column += len(text)
        longest = max(longest, column)
    return wrap("".join(parts), 48 + longest * cell, 40 + len(lines) * line_height)


def wrap(body: str, width: float, height: float, style: str = "") -> str:
    """Put a drawing on the plot's background, in its colours."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="bx" viewBox="0 0 {width:.0f} {height}" '
        f'width="{width:.0f}" height="{height}"><style>{_STYLE}{style}</style>'
        f'<rect class="bg" width="100%" height="100%" rx="12"/>{body}</svg>\n'
    )


if __name__ == "__main__":
    tree, obs = run_readme()
    plot(tree, obs).save(ASSETS / "plot.svg")
    (ASSETS / "print.svg").write_text(draw_print(tree), encoding="utf-8")

    # The robot at the top of the README is the full example, held for a moment once it is done
    states, observations = run_episode(mining.tree)
    states += [states[-1]] * (HOLD - 1)
    observations += [observations[-1]] * HOLD
    picture = draw_scene(mining.tree, states, observations)
    (ASSETS / "episode.svg").write_text(picture, encoding="utf-8")
