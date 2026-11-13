"""Terminal rendering of trees, behind `print(tree)`.

Functions:
    walk    List a tree's nodes depth first, for printing and plotting.
    render  Draw a tree as indented branch lines.

Built-in composites are coloured by their order in `_COMPOSITES`, so adding one recolours the rest.
User-defined nodes are styled by how many children they have.
"""

import colorsys
import dataclasses
import os
import sys
import zlib

from .tree import Node, Tree

# Symbols of the built-in nodes, with composites in the order their colours are spaced
_COMPOSITES = {"Sequence": "→ ", "Selector": "? "}
_DECORATORS = {"Invert": "! "}
_LEAVES = ("Condition", "Action", "Write")

# Composite hues in degrees, first to last, and the saturation of built-in and user-defined chips
_HUES, _SATURATION, _CUSTOM_SATURATION = (0.0, 60.0), 0.65, 0.3
_INK = "\x1b[38;2;30;30;30m"
_GREY = "\x1b[38;2;150;150;150m"
_DECORATOR = f"\x1b[48;2;230;230;230m{_INK}"
_CUSTOM_DECORATOR = f"\x1b[48;2;192;204;240m{_INK}"
_BOLD = "\x1b[1m"


def _background(position: float, saturation: float) -> str:
    """Return the ANSI codes for a chip `position` of the way from the first hue to the last."""
    hue = (_HUES[0] + (_HUES[1] - _HUES[0]) * position) / 360
    red, green, blue = (round(c * 255) for c in colorsys.hsv_to_rgb(hue, saturation, 1.0))

    return f"\x1b[48;2;{red};{green};{blue}m{_INK}"


def _chip(kind: str, children: int) -> tuple[str, str]:
    """Return a node's symbol and ANSI style, chosen from its class name and number of children."""
    if kind == "Tree":
        return "", _BOLD
    if kind in _COMPOSITES:
        # Built-in composites are evenly spaced along the hues in the order listed
        position = list(_COMPOSITES).index(kind) / max(len(_COMPOSITES) - 1, 1)
        return _COMPOSITES[kind], _background(position, _SATURATION)
    if kind in _DECORATORS:
        return _DECORATORS[kind], _DECORATOR
    if children > 1:
        # A user-defined composite takes a paler hue hashed from its class name
        return "", _background(zlib.crc32(kind.encode()) % 1024 / 1023, _CUSTOM_SATURATION)

    return "", _CUSTOM_DECORATOR if children == 1 else ""


def _color(text: str, code: str) -> str:
    """Wrap `text` in an ANSI style, or return it bare where colour would not render."""
    # Notebooks render ANSI but report no terminal, so IPython is detected separately
    ipython = sys.modules.get("IPython")
    notebook = ipython is not None and ipython.get_ipython() is not None
    if not code or os.environ.get("NO_COLOR") or not (sys.stdout.isatty() or notebook):
        return text

    return f"{code}{text}\x1b[0m"


def walk(node: Node | Tree, depth: int = 0) -> list[tuple[int, str, str]]:
    """List `(depth, kind, label)` for a node and every descendant, in depth-first order.

    >>> walk(Sequence(Condition(is_charging), Action(go_to_charger)))
    [(0, 'Sequence', 'Sequence'),
     (1, 'Condition', 'is_charging'),
     (1, 'Action', 'go_to_charger')]
    """
    if isinstance(node, Tree):
        return [(depth, "Tree", "Root"), *walk(node.root, depth + 1)]

    rows = [(depth, type(node).__name__, node._label())]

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

    def has_later_sibling(i: int, depth: int) -> bool:
        """Whether the rail at `depth` continues past row `i` to a later sibling."""
        below = (d for d, _, _ in rows[i + 1 :] if d <= depth)
        return next(below, 0) == depth

    def count_children(i: int, depth: int) -> int:
        """Count the direct children of row `i`, which sits at `depth`."""
        below = [d for d, _, _ in rows[i + 1 :]]
        end = next((j for j, d in enumerate(below) if d <= depth), len(below))
        return below[:end].count(depth + 1)

    branches = []
    for i, (depth, _, _) in enumerate(rows):
        rails = "".join("│  " if has_later_sibling(i, d) else "   " for d in range(1, depth))
        branches.append(
            rails + ("" if depth == 0 else "├─ " if has_later_sibling(i, depth) else "└─ ")
        )

    # Leaf kinds line up in one column to the right of the widest leaf
    leaves = [len(b) + len(label) for b, (_, kind, label) in zip(branches, rows) if kind in _LEAVES]
    column = max(leaves, default=0) + 3

    lines = []
    for i, (branch, (depth, kind, label)) in enumerate(zip(branches, rows)):
        if kind in _LEAVES:
            padding = " " * (column - len(branch) - len(label))
            text = label + _color(padding + kind.lower(), _GREY)
        else:
            symbol, code = _chip(kind, count_children(i, depth))
            text = _color(symbol + label, code)
        lines.append(_color(branch, _GREY) + text)

    return "\n".join(lines)
