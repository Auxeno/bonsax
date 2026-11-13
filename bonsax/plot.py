"""Tree plots, behind `plot(tree)` and `plot(tree, obs, memory)`.

Functions:
    plot    Draw a tree, or one tick of it.

Classes:
    Figure  A drawn tree that opens in a browser and saves as interactive HTML or static SVG.

The tree is laid out and drawn as SVG in Python, so an SVG needs no browser.
`plot.html` wraps that SVG with the replay, pan and zoom controls.
"""

import dataclasses
import json
import sys
import tempfile
import webbrowser
from html import escape
from pathlib import Path

import jax
import numpy as np

from .display import _SYMBOLS, background, walk
from .nodes import Composite, Decorator, Leaf
from .tree import FAILURE, RUNNING, SKIPPED, SUCCESS, Tree
from .typing import PRNGKey, PyTree

# The word written under a node for each status it can finish with
_STATUSES = {FAILURE: "failure", SUCCESS: "success", RUNNING: "running"}

# Width of one monospace character at 12px, then row spacing, subtree gap, margin and corner radius
_CHARACTER, _LEVEL, _GAP, _MARGIN, _CORNER = 7.3, 66, 10, 16, 7

_LIGHT = (
    "--bg:#ffffff;--panel:#f6f6f4;--ink:#1e1e1e;--muted:#858585;--line:#d4d4d4;--walked:#4a4a4a"
)
_DARK = "--bg:#15151a;--panel:#1b1b21;--ink:#ececec;--muted:#8b8b95;--line:#3a3a44;--walked:#c0c0c8"
_STYLE = f"""
.bx{{{_LIGHT};font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
@media(prefers-color-scheme:dark){{.bx:not(.light){{{_DARK}}}}}
.bx.dark{{{_DARK}}}
.bx .bg{{fill:var(--bg)}}
.bx .e{{fill:none;stroke:var(--line);stroke-width:1;stroke-linecap:round}}
.bx .e.walked{{stroke:var(--walked);stroke-width:1.6}}
.bx .n rect{{fill:var(--bg);stroke:var(--line);stroke-width:1}}
.bx .n text{{text-anchor:middle;dominant-baseline:central}}
.bx .n .t{{fill:var(--ink)}}
.bx .n.chip rect{{stroke:none}}
.bx .n.chip .t{{fill:#1e1e1e}}
.bx .n.root rect{{fill:none;stroke:none}}
.bx .n.root .t{{font-weight:bold}}
.bx .n .cap{{fill:var(--muted);font-size:11px;stroke:var(--bg);stroke-width:4px;paint-order:stroke}}
.bx .n.done .cap{{fill:var(--ink)}}
.bx .n.at rect{{stroke:var(--ink);stroke-width:2}}
.bx .skipped{{opacity:0.3}}
"""


@dataclasses.dataclass(frozen=True)
class Figure:
    """A drawn tree. Saves as interactive HTML or static SVG, and displays in notebooks.

    >>> figure = plot(tree, obs, memory)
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

        Path(path).write_text(self.html if suffix == ".html" else self.svg, encoding="utf-8")

    def _repr_html_(self) -> str:
        style = "width:100%;height:640px;border:0"
        return f'<iframe srcdoc="{escape(self.html)}" style="{style}"></iframe>'


def _fields(title: str, tree: PyTree, changed: PyTree = None) -> str:
    """Return an HTML panel listing a pytree's fields, marking those that differ in `changed`."""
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
        name = jax.tree_util.keystr(path).lstrip(".")
        differs = new is not None and not np.array_equal(np.asarray(before), np.asarray(new))
        value = f"{show(before)} → {show(new)}" if differs else show(before)
        key = f'<span class="k">{escape(name)}</span>' if name else ""
        rows.append(
            f'<div class="row{" changed" if differs else ""}">'
            f'{key}<span class="v">{escape(value)}</span></div>'
        )

    return f"<section><h3>{title}</h3>{''.join(rows)}</section>"


def plot(
    tree: Tree,
    obs: PyTree = None,
    memory: PyTree = None,
    *,
    key: PRNGKey | None = None,
) -> Figure:
    """Draw a tree's structure, or one tick of it when given what `select` takes.

    >>> plot(tree).save("robot.svg")
    >>> plot(tree, obs, memory).save("robot.html")
    """
    rows = walk(tree)
    count = len(rows)

    # A tick gives each node's status, and the fields it started and ended with
    statuses, panels = None, ""
    if obs is not None or memory is not None:
        status, action, after, below = tree.root.visit(obs, memory, tree.default_action, True, key)
        if np.ndim(status) > 0:
            raise ValueError("plot draws one tick, but got a batch. Index one element first.")
        if len(below) != count - 1:
            raise ValueError(
                f"The tree has {count - 1} nodes but reported {len(below)} statuses. "
                "Return every child's statuses from visit."
            )
        statuses = [int(status), *(int(s) for s in below)]
        panels = _fields("obs", obs) + _fields("memory", memory, after) + _fields("action", action)

    # Each node's parent is the nearest earlier row one level up
    parents, latest = [], {}
    for i, (depth, _) in enumerate(rows):
        parents.append(latest.get(depth - 1, -1))
        latest[depth] = i
    children = [[c for c in range(count) if parents[c] == i] for i in range(count)]

    # Each node has a name, a family for its tooltip, and for leaves a kind for its caption
    names, families, kinds, lines = [], [], [], []
    for _, node in rows:
        name = "Root" if isinstance(node, Tree) else node._label()
        kind = type(node).__name__.lower() if isinstance(node, Leaf) else ""
        family = "composite" if isinstance(node, Composite) else "node"
        family = "decorator" if isinstance(node, Decorator) else family
        names.append(name)
        kinds.append(kind)
        families.append("tree" if isinstance(node, Tree) else kind or family)

        # Long leaf names wrap at the underscore nearest their middle
        cuts = [i for i, c in enumerate(name) if c == "_"] if kind and len(name) > 10 else []
        cut = min(cuts, key=lambda i: abs(i - len(name) / 2), default=-1) + 1
        lines.append([name[:cut], name[cut:]] if cut else [_SYMBOLS.get(type(node), "") + name])

    widths = [max(len(line) for line in text) * _CHARACTER + 18 for text in lines]
    heights = [38 if kind else 26 for kind in kinds]

    # A subtree is as wide as its node or its children side by side, whichever is wider
    spans = list(widths)
    for i in reversed(range(count)):
        inner = sum(spans[c] for c in children[i]) + _GAP * (len(children[i]) - 1)
        spans[i] = max(widths[i], inner)

    # Children are centred under their parent, left to right
    lefts = [float(_MARGIN)] * count
    for i in range(count):
        inner = sum(spans[c] for c in children[i]) + _GAP * (len(children[i]) - 1)
        left = lefts[i] + (spans[i] - inner) / 2
        for c in children[i]:
            lefts[c] = left
            left += spans[c] + _GAP

    centres = [left + span / 2 for left, span in zip(lefts, spans)]
    tops = [_MARGIN + depth * _LEVEL for depth, _ in rows]
    width = spans[0] + 2 * _MARGIN
    height = max(top + h for top, h in zip(tops, heights)) + 22 + _MARGIN

    edges, drawn = [], []
    for i, (_, node) in enumerate(rows):
        status = None if statuses is None else statuses[i]
        skipped = " skipped" if status == SKIPPED else ""
        x, y, w, h = centres[i] - widths[i] / 2, tops[i], widths[i], heights[i]

        if i:
            # A branch drops from the parent, runs across and drops again, with rounded corners
            start, end, bend = centres[parents[i]], centres[i], y - 15
            r = min(_CORNER, abs(end - start) / 2)
            s = r if end > start else -r
            across = (
                f"V{bend - r:.1f}Q{start:.1f} {bend} {start + s:.1f} {bend}"
                f"H{end - s:.1f}Q{end:.1f} {bend} {end:.1f} {bend + r:.1f}"
            )
            walked = "" if status in (None, SKIPPED) else " walked"
            edges.append(
                f'<path id="e{i}" class="e{walked}{skipped}" d="M{start:.1f} '
                f'{tops[parents[i]] + heights[parents[i]]}{across if r > 0.5 else ""}V{y}"/>'
            )

        rgb = background(node)
        family = " root" if isinstance(node, Tree) else " chip" if rgb else ""
        done = " done" if status in _STATUSES else ""
        fill = f' style="fill:rgb{rgb}"' if rgb else ""
        state = "" if status is None else f", {_STATUSES.get(status, 'skipped')}"
        title = escape(f"{names[i]}, {families[i]}{state}")

        parts = [
            f'<g id="n{i}" class="n{family}{done}{skipped}"><title>{title}</title>',
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" rx="5"{fill}/>',
        ]
        for j, line in enumerate(lines[i]):
            line_y = y + h / 2 + (j - (len(lines[i]) - 1) / 2) * 14
            parts.append(f'<text class="t" x="{centres[i]:.1f}" y="{line_y}">{escape(line)}</text>')

        # One caption: a leaf shows its kind until it finishes, then its status takes the slot
        caption = kinds[i] if status is None else _STATUSES.get(status, kinds[i])
        parts.append(f'<text class="cap" x="{centres[i]:.1f}" y="{y + h + 12}">{caption}</text>')
        drawn.append("".join(parts) + "</g>")

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="bx" viewBox="0 0 {width:.0f} {height}" '
        f'width="{width:.0f}" height="{height}"><style>{_STYLE}</style>'
        f'<rect class="bg" width="100%" height="100%"/>{"".join(edges)}{"".join(drawn)}</svg>'
    )

    data = {"parents": parents, "statuses": statuses, "skipped": SKIPPED, "words": _STATUSES}
    data |= {"names": names, "families": families, "kinds": kinds}
    template = Path(__file__).with_name("plot.html").read_text(encoding="utf-8")
    html = template.replace("{{svg}}", svg).replace("{{panels}}", panels)
    html = html.replace("{{data}}", json.dumps(data).replace("</", "<\\/"))

    return Figure(svg, html)
