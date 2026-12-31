"""Tree plots, behind `plot(tree)`, `plot(tree, obs, blackboard)` and `animate`.

Functions:
    plot     Draw a tree, or one tick of it.
    animate  Draw an episode of ticks.

Classes:
    Figure   A drawn tree that opens in a browser and saves as interactive HTML or static SVG.

The tree is laid out and drawn as SVG in Python, so an SVG needs no browser.
`plot.html` wraps that SVG with the replay, pan and zoom controls and the field panels.
"""

import dataclasses
import inspect
import json
import sys
import tempfile
import webbrowser
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Literal, TypeAlias

import jax
import numpy as np

from . import nodes
from .display import background, label, walk
from .nodes import Composite, Decorator, Leaf
from .tree import FAILURE, RUNNING, SKIPPED, SUCCESS, Node, Tree, _unwrap
from .typing import Array, PRNGKey, PyTree

Direction: TypeAlias = Literal["horizontal", "vertical"]

# The word for each status a node can finish with
_STATUSES = {FAILURE: "failure", SUCCESS: "success", RUNNING: "running"}

# Node height and margin around the tree
_HEIGHT, _MARGIN = 28, 24

# Space between levels and between siblings, by direction
_GAPS = {"horizontal": (52, 10), "vertical": (44, 14)}

# Badge symbols and status marks, drawn around their own centre
_BADGES = {
    # An arrow, a question, a die, a bar chart and two arrows side by side
    nodes.Sequence: "M-4 0H4M1-3L4 0L1 3",
    nodes.Selector: "M-2.6-1.8C-2.6-5 2.7-5 2.7-1.9C2.7 0 0 0 0 1.8M0 4.3V4.4",
    nodes.RandomSelector: (
        "M-2.6-4.3H2.6Q4.3-4.3 4.3-2.6V2.6Q4.3 4.3 2.6 4.3H-2.6Q-4.3 4.3-4.3 2.6V-2.6"
        "Q-4.3-4.3-2.6-4.3ZM-1.6-1.6V-1.59M1.6 1.6V1.61"
    ),
    nodes.UtilitySelector: "M-3.6 4V1.4M0 4V-1.2M3.6 4V-4",
    nodes.Parallel: "M-4-2.9H4M2.5-4.4L4-2.9L2.5-1.4M-4 2.9H4M2.5 1.4L4 2.9L2.5 4.4",
    # Arrows swapping, a tick, a cross, a stopwatch, a clock, a loop and a turn back
    nodes.Invert: "M-2.3 4V-4M-4.4-1.9L-2.3-4L-.2-1.9M2.3-4V4M.2 1.9L2.3 4L4.4 1.9",
    nodes.Succeed: "M-4 .3L-1.2 3.1L4.2-3",
    nodes.Fail: "M-3.1-3.1L3.1 3.1M3.1-3.1L-3.1 3.1",
    nodes.Cooldown: "M0-3A3.7 3.7 0 1 0 0 4.4A3.7 3.7 0 1 0 0-3M-1.4-5H1.4M0-1V.8",
    nodes.Timeout: "M0-4.4A4.4 4.4 0 1 0 0 4.4A4.4 4.4 0 1 0 0-4.4M0-2.2V.2L1.7 1.3",
    nodes.Repeat: (
        "M-4.6 0V-1Q-4.6-3-2.6-3H4M2.3-4.7L4-3L2.3-1.3"
        "M4.6 0V1Q4.6 3 2.6 3H-4M-2.3 4.7L-4 3L-2.3 1.3"
    ),
    nodes.Retry: "M-3.3-1.8A3.8 3.8 0 1 1-3.8 .6M-3.7-4.4V-1.6H-.9",
}
# Smaller symbols inside the leaves that do something: a game controller and a pencil
_GLYPHS = {
    nodes.Action: (
        "M-2.8-3.1H2.8A3.1 3.1 0 0 1 2.8 3.1H-2.8A3.1 3.1 0 0 1-2.8-3.1Z"
        "M-2.6-1.1V1.1M-3.7 0H-1.5M2.6 0V.01"
    ),
    nodes.Write: "M-4 4L-3.3 1.2L2-4.1L4.1-2L-1.2 3.3Z",
}

# Defaults for user-defined composites and decorators, a ring and a diamond
_RING, _DIAMOND = "M0-3.5A3.5 3.5 0 1 0 0 3.5A3.5 3.5 0 1 0 0-3.5", "M0-4L4 0L0 4L-4 0Z"
_MARKS = {
    FAILURE: "M-3.1-3.1L3.1 3.1M3.1-3.1L-3.1 3.1",
    SUCCESS: "M-4 .3L-1.2 3.1L4.2-3",
    RUNNING: "M-3-4H3M-3 4H3M-2.2-4C-2.2-1.2 2.2 1.2 2.2 4M2.2-4C2.2-1.2-2.2 1.2-2.2 4",
}

_LIGHT = (
    "--bg:#ffffff;--card:#ffffff;--panel:#f6f6f8;--ink:#25262d;--muted:#7d808c;--line:#dfe0e7;"
    "--walked:#9ea2b1;--hover:rgba(40,50,90,.06);--tint:rgba(11,128,184,.11);--accent:#0b80b8;--success:#16884a;--failure:#d63c3c"
)
_DARK = (
    "--bg:#141418;--card:#1e1e24;--panel:#1b1b21;--ink:#e9eaf0;--muted:#9093a0;--line:#34353f;"
    "--walked:#737686;--hover:rgba(255,255,255,.07);--tint:rgba(121,197,241,.16);--accent:#79c5f1;--success:#5bd892;--failure:#ff8a80"
)
_STYLE = f"""
.bx{{{_LIGHT};font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
@media(prefers-color-scheme:dark){{.bx:not(.light){{{_DARK}}}}}
.bx.dark{{{_DARK}}}
.bx .bg{{fill:var(--bg)}}
.bx .e{{fill:none;stroke:var(--line);stroke-width:1.3;stroke-linecap:round}}
.bx .e.walked{{stroke:var(--walked);stroke-width:1.7}}
.bx .e.trail{{stroke:var(--accent);stroke-width:2.2}}
.bx .e.skipped{{stroke-dasharray:3 4}}
.bx .box{{fill:var(--card);stroke:var(--line);stroke-width:1}}
.bx .n text{{fill:var(--ink);dominant-baseline:central}}
.bx .n .label{{font:600 12.5px system-ui,-apple-system,"Segoe UI",sans-serif}}
.bx .symbol,.bx .glyph,.bx .mark{{fill:none;stroke-width:1.6}}
.bx .symbol,.bx .glyph,.bx .mark{{stroke-linecap:round;stroke-linejoin:round}}
.bx .symbol{{stroke:#19191e}}
.bx .glyph{{stroke:var(--muted);stroke-width:1.4}}
.bx .mark{{stroke-width:2.2}}
.bx .success{{stroke:var(--success)}}
.bx .failure{{stroke:var(--failure)}}
.bx .running{{stroke:var(--muted);stroke-width:1.4}}
.bx .n.at .box{{stroke:var(--accent);stroke-width:2}}
.bx .n.skipped{{opacity:0.4}}
"""


@dataclasses.dataclass(frozen=True)
class Figure:
    """A drawn tree. Saves as interactive HTML or static SVG, and displays in notebooks.

    >>> figure = plot(tree, obs, blackboard)
    >>> figure.show()
    >>> figure.save("robot.html")
    >>> figure.save("robot.svg")
    """

    svg: str = dataclasses.field(repr=False)
    html: str = dataclasses.field(repr=False)

    def show(self) -> None:
        """Open the figure in the default browser, or display it inline in a notebook."""
        # A Jupyter kernel displays inline. A plain IPython terminal opens the browser
        ipython = sys.modules.get("IPython")
        shell = ipython.get_ipython() if ipython is not None else None
        if ipython is not None and shell is not None and "IPKernelApp" in shell.config:
            ipython.display.display(self)
            return

        # The browser reads the page after this returns, so the file is left for the system to clear
        path = Path(tempfile.mkdtemp(prefix="bonsax-")) / "tree.html"
        self.save(path)
        if not webbrowser.open(path.as_uri()):
            raise RuntimeError(f"No browser could be opened. Open {path} yourself, or use save.")

    def save(self, path: str | Path) -> None:
        """Write the figure to `path`, as HTML or SVG by its suffix."""
        suffix = Path(path).suffix
        if suffix not in (".html", ".svg"):
            raise ValueError(
                f"Cannot save a figure as {suffix!r}. Use a path ending .html or .svg."
            )
        if suffix == ".svg" and not self.svg:
            raise ValueError("An episode cannot be saved as SVG. Use a path ending .html.")

        Path(path).write_text(self.html if suffix == ".html" else self.svg, encoding="utf-8")

    def _repr_html_(self) -> str:
        style = "width:100%;height:640px;border:0"
        return f'<iframe srcdoc="{escape(self.html)}" style="{style}"></iframe>'


def _fields(tree: PyTree, changed: PyTree = None) -> list[tuple[str, str, bool]]:
    """List a pytree's fields as name, value and whether the value differs in `changed`."""
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    after = [None] * len(leaves) if changed is None else jax.tree.leaves(changed)

    def show(value: PyTree) -> str:
        """Print a small array in full and a large one as its type and shape."""
        array = np.asarray(value)
        if array.size > 12:
            return f"{array.dtype}{list(array.shape)}"
        return " ".join(np.array2string(array, precision=2, suppress_small=True).split())

    rows = []
    for (path, before), new in zip(leaves, after):
        differs = new is not None and not np.array_equal(np.asarray(before), np.asarray(new))
        value = f"{show(before)} → {show(new)}" if differs else show(before)
        rows.append((jax.tree_util.keystr(path, simple=True, separator="."), value, differs))

    return rows


def _record(
    tree: Tree,
    obs: PyTree,
    blackboard: PyTree,
    visited: tuple,
) -> tuple[list[int], dict[str, list]]:
    """Turn the result of visiting the root into each node's status and the tick's fields."""
    status, action, after, below = visited
    count = len(walk(tree.root))
    if np.ndim(status) > 0:
        raise ValueError("A tick must be a single one, but got a batch. Index one element first.")
    if len(below) != count:
        raise ValueError(
            f"The tree has {count} nodes but reported {len(below)} statuses. "
            "Return every child's statuses from visit."
        )

    fields = {
        "obs": _fields(obs),
        "blackboard": _fields(blackboard, after),
        "action": _fields(action),
    }

    return [int(s) for s in below], fields


def _text_width(text: str, labelled: bool) -> float:
    """Estimate the width of a name at 12px monospace, or of a label in the bolder sans serif."""
    if not labelled:
        return 7.3 * len(text)

    def advance(c: str) -> float:
        """Width of one sans serif character, on the generous side."""
        if ord(c) > 0x2E7F:
            return 13.0
        return (
            4.3
            if c in "ijlft.,:;'|!()I "
            else 11.5
            if c in "mwMW%@"
            else 9.2
            if c.isupper()
            else 7.4
        )

    return sum(map(advance, text))


def _summary(node: Node) -> str:
    """First line of a leaf's function docstring, or of any other node's class docstring."""
    text = inspect.getdoc(_unwrap(node.fn) if isinstance(node, Leaf) else type(node)) or ""

    # A dataclass without a docstring is given its signature, which says nothing new
    return "" if text.startswith(f"{type(node).__name__}(") else text.split("\n")[0]


def _inset(node: Node) -> int:
    """Space before a node's name, for the badge of a composite or decorator or a leaf's symbol."""
    if isinstance(node, Leaf):
        return 18 if type(node) in _GLYPHS else 3
    return 0 if background(node) is None else 25


def _badge(node: Node, x: float, y: float) -> str:
    """Draw the coloured badge of a composite or decorator, or the grey symbol of a leaf."""
    if type(node) in _GLYPHS:
        return (
            f'<path class="glyph" d="{_GLYPHS[type(node)]}" '
            f'transform="translate({x + 17:.1f} {y + _HEIGHT / 2:.1f})"/>'
        )
    rgb = background(node)
    if rgb is None:
        return ""

    symbol = _BADGES.get(type(node), _DIAMOND if isinstance(node, Decorator) else _RING)

    return (
        f'<path class="badge" style="fill:rgb{rgb}" d="M{x + 7:.1f} {y:.1f}h18'
        f'v{_HEIGHT}h-18q-7 0-7-7v-{_HEIGHT - 14}q0-7 7-7z"/><path class="symbol" d="{symbol}" '
        f'transform="translate({x + 13:.1f} {y + _HEIGHT / 2:.1f})"/>'
    )


def _figure(tree: Tree, ticks: list[tuple[list[int], dict[str, list]]], direction: str) -> Figure:
    """Draw a tree and its ticks, if any, as a figure. The drawing shows the first tick."""
    if direction not in _GAPS:
        raise ValueError(f"direction must be 'horizontal' or 'vertical', got {direction!r}.")
    horizontal = direction == "horizontal"
    level, gap = _GAPS[direction]

    rows = [(depth, node) for depth, node in walk(tree.root) if isinstance(node, Node)]
    count = len(rows)

    # Each node's parent is the nearest earlier row one level up
    parents, latest = [], {}
    for i, (depth, _) in enumerate(rows):
        parents.append(latest.get(depth - 1, -1))
        latest[depth] = i
    children = [[c for c in range(count) if parents[c] == i] for i in range(count)]

    # A node shows its label where it has one. Its own name and family are kept for the tooltip
    names, details, widths = [], [], []
    for _, node in rows:
        text, name = label(node), node._name()
        kind = type(node).__name__.lower() if isinstance(node, Leaf) else "node"
        kind = "composite" if isinstance(node, Composite) else kind
        kind = "decorator" if isinstance(node, Decorator) else kind
        names.append(text or name)
        details.append([name, kind] if text else [kind])
        room = 22 + (22 if ticks else 0)
        widths.append(_text_width(text or name, bool(text)) + _inset(node) + room)

    # A subtree spans its node or its children side by side, whichever is wider
    spans = [0.0] * count
    for i in reversed(range(count)):
        inner = sum(spans[c] for c in children[i]) + gap * (len(children[i]) - 1)
        spans[i] = max(_HEIGHT if horizontal else widths[i], inner)

    # Children are centred beside or under their parent, in order
    starts, xs, ys = [float(_MARGIN)] * count, [float(_MARGIN)] * count, [float(_MARGIN)] * count
    for i in range(count):
        middle = starts[i] + spans[i] / 2
        if horizontal:
            ys[i] = middle - _HEIGHT / 2
        else:
            xs[i] = middle - widths[i] / 2
        start = middle - (sum(spans[c] for c in children[i]) + gap * (len(children[i]) - 1)) / 2
        for c in children[i]:
            starts[c] = start
            start += spans[c] + gap
            if horizontal:
                xs[c] = xs[i] + widths[i] + level
            else:
                ys[c] = ys[i] + _HEIGHT + level

    width = max(x + w for x, w in zip(xs, widths)) + _MARGIN
    height = max(ys) + _HEIGHT + _MARGIN

    edges, drawn = [], []
    for i, (_, node) in enumerate(rows):
        status = ticks[0][0][i] if ticks else None
        skipped = " skipped" if status == SKIPPED else ""
        x, y, w = xs[i], ys[i], widths[i]

        if i:
            # A branch leaves the parent and meets the child straight on, curving between
            j, middle = parents[i], _HEIGHT / 2
            if horizontal:
                out, over, to, end = xs[j] + widths[j], ys[j] + middle, x, y + middle
            else:
                out, over, to, end = ys[j] + _HEIGHT, xs[j] + widths[j] / 2, y, x + w / 2
            pull = 0.55 * (to - out)
            points = [(out, over), (out + pull, over), (to - pull, end), (to, end)]
            pairs = [f"{a:.1f} {b:.1f}" if horizontal else f"{b:.1f} {a:.1f}" for a, b in points]
            path = f"M{pairs[0]}C{' '.join(pairs[1:])}"
            # Without a tick every branch is drawn at full strength
            walked = "" if status == SKIPPED else " walked"
            edges.append(f'<path id="e{i}" class="e{walked}{skipped}" d="{path}"/>')

        word = "" if status is None else _STATUSES.get(status, "")
        done = " done" if word else ""
        state = [] if status is None else [word or "skipped"]
        title = escape(", ".join([names[i], *details[i], *state]))
        styled = ' class="label"' if label(node) else ""
        mark = (
            f'<path class="mark {word}" d="{"" if status is None else _MARKS.get(status, "")}" '
            f'transform="translate({x + w - 15:.1f} {y + _HEIGHT / 2:.1f})"/>'
        )
        drawn.append(
            f'<g id="n{i}" class="n{done}{skipped}"><title>{title}</title>'
            f'<rect class="box" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{_HEIGHT}" '
            f'rx="{_HEIGHT // 2 if isinstance(node, Leaf) else 7}"/>'
            f'{_badge(node, x, y)}<text{styled} x="{x + _inset(node) + 10:.1f}" '
            f'y="{y + _HEIGHT / 2:.1f}">'
            f"{escape(names[i])}</text>{mark if ticks else ''}</g>"
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="bx" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}"><style>{_STYLE}</style>'
        f'<rect class="bg" width="100%" height="100%"/>{"".join(edges + drawn)}</svg>'
    )

    data = {"parents": parents, "skipped": SKIPPED, "words": _STATUSES, "marks": _MARKS}
    data |= {"names": names, "details": details, "horizontal": horizontal}
    data["notes"] = [_summary(node) for _, node in rows]
    data["ticks"] = [{"statuses": statuses, "fields": fields} for statuses, fields in ticks]
    template = Path(__file__).with_name("plot.html").read_text(encoding="utf-8")
    html = template.replace("{{svg}}", svg)
    html = html.replace("{{data}}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))

    # An episode has no single picture, so only a tree or one tick keeps its SVG
    return Figure(svg if len(ticks) < 2 else "", html)


def plot(
    tree: Tree,
    obs: PyTree = None,
    blackboard: PyTree = None,
    *,
    direction: Direction = "horizontal",
    key: PRNGKey | None = None,
) -> Figure:
    """Draw a tree's structure, or one tick of it when given what `select` takes.

    A labelled node shows its label in place of its name.

    >>> plot(tree).show()
    >>> plot(tree, direction="vertical").show()
    >>> plot(tree, obs).save("robot.html")
    >>> plot(tree, obs, blackboard).save("robot.html")  # for a tree with memory
    """
    if obs is None and blackboard is None:
        return _figure(tree, [], direction)

    visited = tree.root.visit(obs, blackboard, tree.default_action, True, key)

    return _figure(tree, [_record(tree, obs, blackboard, visited)], direction)


def animate(
    tree: Tree,
    observations: Sequence[PyTree],
    blackboards: Sequence[PyTree] | None = None,
    *,
    direction: Direction = "horizontal",
    keys: Sequence[PRNGKey] | Array | None = None,
) -> Figure:
    """Draw an episode, from lists of what `select` took at each step.

    >>> animate(tree, observations).show()
    >>> animate(tree, observations, blackboards).show()  # for a tree with memory
    >>> animate(tree, observations, blackboards, keys=keys).save("episode.html")
    """
    if blackboards is None:
        blackboards = [None] * len(observations)
    for name, steps in (("observations", observations), ("blackboards", blackboards)):
        if type(steps) not in (list, tuple):
            raise TypeError(
                f"animate takes {name} as a list with one entry per step. Split a stacked pytree "
                f"with [jax.tree.map(lambda x: x[t], {name}) for t in range(steps)]."
            )
    each = [None] * len(observations) if keys is None else list(keys)
    if not len(observations) == len(blackboards) == len(each) or not observations:
        raise ValueError(
            f"animate got {len(observations)} observations, {len(blackboards)} blackboards and "
            f"{len(each)} keys. Pass one of each per step, for at least one step."
        )

    # One compiled tick serves every step
    @jax.jit
    def tick(obs: PyTree, blackboard: PyTree, key: PRNGKey | None) -> tuple:
        return tree.root.visit(obs, blackboard, tree.default_action, True, key)

    ticks = [
        _record(tree, obs, blackboard, tick(obs, blackboard, key))
        for obs, blackboard, key in zip(observations, blackboards, each)
    ]

    return _figure(tree, ticks, direction)
