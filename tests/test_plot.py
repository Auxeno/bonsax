from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse
from urllib.request import url2pathname

import jax
import jax.numpy as jnp
import pytest

from bonsax import (
    SKIPPED,
    Action,
    Composite,
    Condition,
    Cooldown,
    Decorator,
    Invert,
    Parallel,
    RandomSelector,
    Selector,
    Sequence,
    Tree,
    Write,
    animate,
    plot,
)
from bonsax.typing import Array


class Blackboard(NamedTuple):
    charging: Array
    timer: Array


def is_charging(obs, blackboard):
    return blackboard.charging


def is_battery_low(obs, blackboard):
    return obs < 0.2


def start_charging(obs, blackboard):
    return blackboard._replace(charging=jnp.array(True))


def go_to_charger(obs, blackboard):
    return -jnp.ones(2)


def go_to_target(obs, blackboard):
    return jnp.ones(2)


class Priority(Composite, init=False): ...


class Retry(Decorator):
    def visit(self, obs, blackboard, action, reached, key):
        status, action, blackboard, below = self.child.visit(obs, blackboard, action, reached, key)
        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


robot = Tree(
    Selector(
        Sequence(Condition(is_charging), Action(go_to_charger)),
        Sequence(Condition(is_battery_low), Write(start_charging), Action(go_to_charger)),
        Action(go_to_target),
    ),
    default_action=jnp.zeros(2),
)
blackboard = Blackboard(charging=jnp.array(False), timer=jnp.array(0))


class TestPlot:
    def test_structure(self):
        """A tree alone draws every node, captions each leaf with its kind and has no statuses."""
        figure = plot(robot)

        assert figure.svg.count('<g id="n') == 10
        assert "is_battery_" in figure.svg and "? Selector" in figure.svg
        assert figure.svg.count(">condition</text>") == 2
        assert " done" not in figure.svg
        assert '"ticks": []' in figure.html

    def test_tick(self):
        """A tick captions each reached node with its status and fades the nodes it skipped."""
        figure = plot(robot, jnp.array(0.1), blackboard)

        # The first sequence fails at its condition, so the second one runs and the last is skipped
        assert figure.svg.count(" done") == 8
        assert figure.svg.count('class="n skipped"') == 2
        assert figure.svg.count(">failure</text>") == 2
        assert "<title>is_charging, condition, failure</title>" in figure.svg
        assert "<title>go_to_target, action, skipped</title>" in figure.svg

    def test_caption_swaps(self):
        """A finished leaf shows its status in place of its kind. A skipped leaf keeps its kind."""
        figure = plot(robot, jnp.array(0.1), blackboard)

        assert ">condition</text>" not in figure.svg
        assert figure.svg.count(">action</text>") == 2

    def test_fields(self):
        """The page lists obs, the blackboard and the action, showing what the tick changed."""
        figure = plot(robot, jnp.array(0.1), blackboard)

        assert '"obs": [["", "0.1", false]]' in figure.html
        assert '["charging", "False → True", true], ["timer", "0", false]' in figure.html
        assert '"action": [["", "[-1. -1.]", false]]' in figure.html

    def test_any_tree(self, key):
        """Stochastic, stateful and user-defined nodes all draw, with their own colours."""
        tree = Tree(
            Priority(
                Parallel(Action(go_to_target), Write(start_charging)),
                RandomSelector(Action(go_to_charger), Invert(Condition(is_charging))),
                Retry(Cooldown(Action(go_to_target), steps=3, counter="timer")),
            ),
            default_action=jnp.zeros(2),
        )

        figure = plot(tree, jnp.array(0.1), blackboard, key=key)

        assert figure.svg.count('<g id="n') == 12
        assert "rgb(192, 204, 240)" in figure.svg
        assert "0 → 3" in figure.html

    def test_large_array(self):
        """A large array is listed by type and shape instead of its values."""
        figure = plot(Tree(Action(go_to_target), jnp.zeros(2)), jnp.zeros((64, 2)), blackboard)

        assert "float32[64, 2]" in figure.html

    def test_batch(self):
        """A batch of ticks is rejected with the fix."""
        with pytest.raises(ValueError, match="Index one element first"):
            plot(Tree(Condition(is_battery_low), jnp.zeros(3)), jnp.zeros(3), blackboard)


class TestAnimate:
    observations = [jnp.array(0.5), jnp.array(0.1), jnp.array(0.1)]
    blackboards = [blackboard, blackboard, blackboard._replace(charging=jnp.array(True))]

    def test_one_tick_per_step(self):
        """An episode holds each step's statuses and fields, and draws the first step."""
        figure = animate(robot, self.observations, self.blackboards)

        assert figure.html.count('"statuses"') == 3
        assert figure.html.count('["charging", "False → True", true]') == 1
        assert '["charging", "True", false]' in figure.html
        assert figure.html.count(" done") >= 5

    def test_matches_plot(self):
        """Each step of an episode holds what `plot` gives for that step alone."""
        episode = animate(robot, self.observations, self.blackboards).html
        tick = plot(robot, self.observations[1], self.blackboards[1]).html

        assert tick[tick.index('"ticks": [') + 10 : tick.index("]}</script>")] in episode

    def test_keys(self, key):
        """A stochastic tree takes one key per step."""
        tree = Tree(RandomSelector(Action(go_to_charger), Action(go_to_target)), jnp.zeros(2))
        keys = jax.random.split(key, 3)

        figure = animate(tree, self.observations, self.blackboards, keys=keys)

        assert figure.html.count('"statuses"') == 3

    def test_stacked(self):
        """A stacked pytree is rejected with the way to split it."""
        with pytest.raises(TypeError, match="Split a stacked pytree"):
            animate(robot, jnp.zeros(3), self.blackboards)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="blackboards as a list"):
            animate(robot, self.observations, blackboard)

    def test_lengths(self):
        """Lists of different lengths, or no steps at all, are rejected with the counts."""
        with pytest.raises(ValueError, match="3 observations, 2 blackboards"):
            animate(robot, self.observations, self.blackboards[:2])
        with pytest.raises(ValueError, match="at least one step"):
            animate(robot, [], [])

    def test_svg(self, tmp_path):
        """An episode saves as a page but not as SVG."""
        figure = animate(robot, self.observations, self.blackboards)
        figure.save(tmp_path / "episode.html")

        with pytest.raises(ValueError, match="Use a path ending .html"):
            figure.save(tmp_path / "episode.svg")


class TestFigure:
    def test_save(self, tmp_path):
        """A figure saves as a whole page or as the bare drawing, by suffix."""
        figure = plot(robot, jnp.array(0.1), blackboard)
        figure.save(tmp_path / "robot.html")
        figure.save(tmp_path / "robot.svg")

        assert (tmp_path / "robot.html").read_text().startswith("<!doctype html>")
        assert (tmp_path / "robot.svg").read_text().startswith("<svg xmlns")

    def test_unknown_suffix(self, tmp_path):
        """Any other suffix raises with the two that work."""
        with pytest.raises(ValueError, match="ending .html or .svg"):
            plot(robot).save(tmp_path / "robot.png")

    def test_show(self, monkeypatch):
        """Showing a figure writes its page to a temporary file and opens that in the browser."""
        opened = []
        monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)

        figure = plot(robot)
        figure.show()

        assert opened[0].startswith("file://") and opened[0].endswith("tree.html")
        assert Path(url2pathname(urlparse(opened[0]).path)).read_text() == figure.html

    def test_show_without_browser(self, monkeypatch):
        """Showing a figure where no browser opens raises with the path of the page."""
        monkeypatch.setattr("webbrowser.open", lambda url: False)

        with pytest.raises(RuntimeError, match="Open .*tree.html yourself"):
            plot(robot).show()

    def test_repr(self):
        """A figure prints as its name alone, without its markup."""
        assert repr(plot(robot)) == "Figure()"

    def test_notebook(self):
        """A notebook shows the page in a frame."""
        assert plot(robot)._repr_html_().startswith("<iframe srcdoc=")
