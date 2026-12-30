"""Terminal rendering of trees, behind `print(tree)`.

Functions:
    walk        List a tree's nodes depth first, for printing and plotting.
    label       Give a node's label, if it has one.
    render      Draw a tree as indented branch lines.
    background  Give the colour behind a node's name, for printing and plotting.

A node is styled by its family: `Leaf`, `Composite` or `Decorator`.
"""

import dataclasses
import math
import os
import sys
import zlib

from . import nodes
from .nodes import Composite, Decorator
from .tree import Node, Tree

_SYMBOLS = {
    nodes.Sequence: "→ ",
    nodes.Selector: "? ",
    nodes.RandomSelector: "~ ",
    nodes.UtilitySelector: "↑ ",
    nodes.Parallel: "⇉ ",
    nodes.Invert: "! ",
    nodes.Repeat: "↷ ",
    nodes.Retry: "↶ ",
}

# Every badge shares one lightness, so dark text reads on all of them. Only the hue sets kinds apart
_LIGHTNESS = 0.79
_AMBER = 75.0
_HUES = {
    nodes.Sequence: 235.0,
    nodes.Selector: _AMBER,
    nodes.RandomSelector: _AMBER,
    nodes.UtilitySelector: _AMBER,
    nodes.Parallel: 300.0,
}

# Strength of colour for composites, user-defined decorators and built-in decorators
_VIVID, _MUTED, _FAINT = 0.098, 0.045, 0.012

# Hues for user-defined nodes, in degrees, clear of the red and green that mark results
_ARCS = ((55.0, 105.0), (190.0, 345.0))

_INK = "\x1b[38;2;25;25;30m"
_GREY = "\x1b[38;2;150;150;150m"
_BOLD = "\x1b[1m"


def _rgb(chroma: float, hue: float) -> tuple[int, int, int]:
    """Convert a chroma and hue at the shared lightness from OKLCH, where all look as light."""
    a, b = chroma * math.cos(math.radians(hue)), chroma * math.sin(math.radians(hue))
    x = (_LIGHTNESS + 0.3963377774 * a + 0.2158037573 * b) ** 3
    y = (_LIGHTNESS - 0.1055613458 * a - 0.0638541728 * b) ** 3
    z = (_LIGHTNESS - 0.0894841775 * a - 1.2914855480 * b) ** 3

    def encode(linear: float) -> int:
        """Apply the sRGB curve, which is a power for all but near-black values."""
        return round(255 * min(max(1.055 * max(linear, 0.0) ** (1 / 2.4) - 0.055, 0.0), 1.0))

    return (
        encode(4.0767416621 * x - 3.3077115913 * y + 0.2309699292 * z),
        encode(-1.2684380046 * x + 2.6097574011 * y - 0.3413193965 * z),
        encode(-0.0041960863 * x - 0.7034186147 * y + 1.7076147010 * z),
    )


def _hashed_hue(name: str) -> float:
    """Pick a hue for a user-defined node from its class name, the same one every time."""
    position = zlib.crc32(name.encode()) / 2**32 * sum(end - start for start, end in _ARCS)
    for start, end in _ARCS:
        if position < end - start:
            return start + position
        position -= end - start
    return _ARCS[-1][1]


def background(node: Node | Tree) -> tuple[int, int, int] | None:
    """Return the RGB behind a composite's or decorator's name, or None for other nodes.

    >>> background(Sequence())
    (121, 197, 241)
    """
    kind = type(node)
    if isinstance(node, Decorator):
        if kind.__module__ == nodes.__name__:
            return _rgb(_FAINT, 270.0)
        return _rgb(_MUTED, _hashed_hue(kind.__name__))
    if isinstance(node, Composite):
        return _rgb(_VIVID, _HUES[kind] if kind in _HUES else _hashed_hue(kind.__name__))

    return None


def _chip(node: Node | Tree) -> str:
    """Return the ANSI style for a node's name, from its family and whether it is built in."""
    if isinstance(node, Tree):
        return _BOLD
    rgb = background(node)
    if rgb is None:
        return ""

    return f"\x1b[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m{_INK}"


def _color(text: str, code: str) -> str:
    """Wrap `text` in an ANSI style, or return it bare where colour would not render."""
    # Notebooks render ANSI but report no terminal, so IPython is detected separately
    ipython = sys.modules.get("IPython")
    notebook = ipython is not None and ipython.get_ipython() is not None
    if not code or not text or os.environ.get("NO_COLOR") or not (sys.stdout.isatty() or notebook):
        return text

    return f"{code}{text}\x1b[0m"


def label(node: Node | Tree) -> str | None:
    """Return the label given to a node, if any."""
    text = getattr(node, "label", None)
    return text if isinstance(text, str) and text else None


def walk(node: Node | Tree, depth: int = 0) -> list[tuple[int, Node | Tree]]:
    """List `(depth, node)` for a node and every descendant, in depth-first order.

    >>> rows = walk(Sequence(Condition(is_charging), Action(go_to_charger)))
    >>> [(depth, type(node).__name__) for depth, node in rows]
    [(0, 'Sequence'), (1, 'Condition'), (1, 'Action')]
    """
    if isinstance(node, Tree):
        return [(depth, node), *walk(node.root, depth + 1)]

    rows: list[tuple[int, Node | Tree]] = [(depth, node)]

    for field in dataclasses.fields(node):  # type: ignore[arg-type]
        value = getattr(node, field.name)
        for child in value if isinstance(value, (tuple, list)) else (value,):
            if isinstance(child, Node):
                rows += walk(child, depth + 1)

    return rows


def render(node: Node | Tree) -> str:
    """Draw a node and its descendants as branch lines, with any labels in one column.

    >>> node = Sequence(Condition(is_low, label="below 20%"), Action(charge), label="recharge")
    >>> print(render(node))
    → Sequence   recharge
    ├─ is_low    below 20%
    └─ charge
    """
    rows = walk(node)

    def has_later_sibling(i: int, depth: int) -> bool:
        """Whether the rail at `depth` continues past row `i` to a later sibling."""
        below = (d for d, _ in rows[i + 1 :] if d <= depth)
        return next(below, 0) == depth

    branches, names = [], []
    for i, (depth, n) in enumerate(rows):
        rails = "".join("│  " if has_later_sibling(i, d) else "   " for d in range(1, depth))
        branches.append(
            rails + ("" if depth == 0 else "├─ " if has_later_sibling(i, depth) else "└─ ")
        )
        names.append("Root" if isinstance(n, Tree) else _SYMBOLS.get(type(n), "") + n._name())

    # Labels line up in one column to the right of the widest name
    column = max(len(branch) + len(name) for branch, name in zip(branches, names)) + 3

    lines = []
    for branch, name, (_, n) in zip(branches, names, rows):
        text = label(n)
        note = " " * (column - len(branch) - len(name)) + text if text else ""
        lines.append(_color(branch, _GREY) + _color(name, _chip(n)) + _color(note, _GREY))

    return "\n".join(lines)
