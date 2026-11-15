"""Terminal rendering of trees, behind `print(tree)`.

Functions:
    walk        List a tree's nodes depth first, for printing and plotting.
    render      Draw a tree as indented branch lines.
    background  Give the colour behind a node's name, for printing and plotting.

A node is styled by its family: `Leaf`, `Composite` or `Decorator`.
Built-in composites are coloured in the order `nodes.py` defines them, so a new one recolours all.
"""

import colorsys
import dataclasses
import os
import sys
import zlib

from . import nodes
from .nodes import Composite, Decorator, Leaf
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

# Built-in composites in definition order, which is the order their colours are spaced
_COMPOSITES: list[type] = [
    value
    for value in vars(nodes).values()
    if isinstance(value, type) and issubclass(value, Composite) and value is not Composite
]

# Composite hues in degrees, first to last, and the saturation of built-in and user-defined chips
_HUES, _SATURATION, _CUSTOM_SATURATION = (0.0, 60.0), 0.65, 0.3
_INK = "\x1b[38;2;30;30;30m"
_GREY = "\x1b[38;2;150;150;150m"
_DECORATOR, _CUSTOM_DECORATOR = (230, 230, 230), (192, 204, 240)
_BOLD = "\x1b[1m"


def background(node: Node | Tree) -> tuple[int, int, int] | None:
    """Return the RGB behind a composite's or decorator's name, or None for other nodes.

    >>> background(Sequence())
    (255, 89, 89)
    """
    kind = type(node)
    if isinstance(node, Decorator):
        return _DECORATOR if kind.__module__ == nodes.__name__ else _CUSTOM_DECORATOR
    if not isinstance(node, Composite):
        return None

    # Built-in composites are evenly spaced along the hues
    position, saturation = 0.0, _SATURATION
    if kind in _COMPOSITES:
        position = _COMPOSITES.index(kind) / max(len(_COMPOSITES) - 1, 1)
    else:
        # A user-defined composite takes a paler hue hashed from its class name
        position, saturation = zlib.crc32(kind.__name__.encode()) % 1024 / 1023, _CUSTOM_SATURATION

    hue = (_HUES[0] + (_HUES[1] - _HUES[0]) * position) / 360
    red, green, blue = (round(c * 255) for c in colorsys.hsv_to_rgb(hue, saturation, 1.0))

    return red, green, blue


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
    if not code or os.environ.get("NO_COLOR") or not (sys.stdout.isatty() or notebook):
        return text

    return f"{code}{text}\x1b[0m"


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
    """Draw a node and its descendants as branch lines, with each leaf's kind in one column.

    >>> print(render(Sequence(Condition(is_charging), Action(go_to_charger))))
    → Sequence
    ├─ is_charging     condition
    └─ go_to_charger   action
    """
    rows = walk(node)
    labels = ["Root" if isinstance(n, Tree) else n._label() for _, n in rows]

    def has_later_sibling(i: int, depth: int) -> bool:
        """Whether the rail at `depth` continues past row `i` to a later sibling."""
        below = (d for d, _ in rows[i + 1 :] if d <= depth)
        return next(below, 0) == depth

    branches = []
    for i, (depth, _) in enumerate(rows):
        rails = "".join("│  " if has_later_sibling(i, d) else "   " for d in range(1, depth))
        branches.append(
            rails + ("" if depth == 0 else "├─ " if has_later_sibling(i, depth) else "└─ ")
        )

    # Leaf kinds line up in one column to the right of the widest leaf
    widths = [
        len(b) + len(x) for b, x, (_, n) in zip(branches, labels, rows) if isinstance(n, Leaf)
    ]
    column = max(widths, default=0) + 3

    lines = []
    for branch, label, (_, n) in zip(branches, labels, rows):
        if isinstance(n, Leaf):
            padding = " " * (column - len(branch) - len(label))
            text = label + _color(padding + type(n).__name__.lower(), _GREY)
        else:
            text = _color(_SYMBOLS.get(type(n), "") + label, _chip(n))
        lines.append(_color(branch, _GREY) + text)

    return "\n".join(lines)
