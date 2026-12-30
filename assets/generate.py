"""Run the README's code and draw its two pictures: `python assets/generate.py`."""

import re
from pathlib import Path

import jax.numpy as jnp

from bonsax import plot
from bonsax.plot import Figure

ASSETS = Path(__file__).parent
SECONDS = 0.7  # per tick
STRIP = 26  # height added above the tree for the battery gauge


def run_readme() -> dict:
    """Run every Python block of the README in order, without opening a browser."""
    Figure.show = lambda self: None
    names, trees = {}, []
    for block in re.findall(
        r"```python\n(.*?)```", (ASSETS.parent / "README.md").read_text(), re.S
    ):
        exec(block, names)
        if "tree = Tree(" in block:
            trees.append(names["tree"])
    return {**names, "trees": trees}


def simulate(readme: dict) -> list:
    """Drive the second tree between a charger at 0 and a target at 1."""
    position, battery, blackboard, steps = 0.0, 1.0, readme["Blackboard"](jnp.array(False)), []
    while len(steps) < 16:
        obs = readme["Obs"](
            jnp.array(battery),
            jnp.array([-position, 0.0]),
            jnp.array([1.0 - position, 0.0]),
        )
        steps.append((obs, blackboard))
        action, blackboard = readme["trees"][1].select(obs, blackboard)
        position += float(action[0])
        # Charge when parked at the charger, otherwise use power
        parked = position == 0 and bool(blackboard.charging)
        battery = round(min(battery + 0.3, 1.0) if parked else battery - 0.09, 2)
    return steps


def episode_svg(tree, steps: list) -> str:
    """Stack one drawing per tick and show them in turn with CSS, under a battery gauge."""
    frames = []
    for i, (obs, blackboard) in enumerate(steps):
        svg = plot(tree, obs, blackboard).svg
        opening, style, body = re.fullmatch(
            r"(<svg.*?>)<style>(.*?)</style>(.*)</svg>", svg, re.S
        ).groups()
        body = re.sub(r' id="\w+"', "", body).replace(
            '<rect class="bg" width="100%" height="100%"/>', ""
        )
        width, height = map(int, re.findall(r'(?:width|height)="(\d+)"', opening))
        opening = (
            '<svg xmlns="http://www.w3.org/2000/svg" class="bx" '
            f'viewBox="0 0 {width} {height + STRIP}" width="{width}" height="{height + STRIP}">'
        )
        level = float(obs.battery)
        fill = "var(--failure)" if level < 0.2 else "var(--success)"
        gauge = (
            f'<text class="g" x="24" y="30">tick {i}</text>'
            f'<text class="g" x="88" y="30">battery {level:.0%}</text>'
            '<rect x="190" y="23" width="92" height="7" rx="3.5" fill="var(--line)"/>'
            f'<rect x="190" y="23" width="{92 * level:.1f}" height="7" rx="3.5" fill="{fill}"/>'
        )
        frames.append(
            f'<g class="f" style="animation-delay:{i * SECONDS:.1f}s">'
            f'<g transform="translate(0 {STRIP})">{body}</g>{gauge}</g>'
        )

    style += (
        ".bx .g{fill:var(--ink)}"
        ".f{visibility:hidden}.f:first-of-type{visibility:visible}"
        "@media(prefers-reduced-motion:no-preference){"
        f".f{{animation:f {len(steps) * SECONDS:.1f}s step-end infinite}}}}"
        f"@keyframes f{{0%{{visibility:visible}}{100 / len(steps):.3f}%,100%{{visibility:hidden}}}}"
    )
    background = '<rect class="bg" width="100%" height="100%"/>'
    return f"{opening}<style>{style}</style>{background}{''.join(frames)}</svg>\n"


if __name__ == "__main__":
    readme = run_readme()
    first, second = readme["trees"]
    plot(first, readme["obs"], None).save(ASSETS / "tree.svg")
    steps = simulate(readme)
    (ASSETS / "episode.svg").write_text(episode_svg(second, steps), encoding="utf-8")
    print([(round(float(o.battery), 2), bool(b.charging)) for o, b in steps])
    print("README actions:", readme["action"], readme["actions"][:2], readme["actions"][-1])
