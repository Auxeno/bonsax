import functools
import re

import jax.numpy as jnp

from bonsax import (
    SUCCESS,
    Action,
    Composite,
    Condition,
    Decorator,
    Invert,
    Node,
    Parallel,
    RandomSelector,
    Selector,
    Sequence,
    Tree,
    UtilitySelector,
    Write,
)
from bonsax.display import _chip, _hashed_hue, _rgb, background, walk
from bonsax.typing import Array


def update_charging(obs, blackboard): ...
def is_charging(obs, blackboard): ...
def any_gems_left(obs, blackboard): ...
def is_target_collected(obs, blackboard): ...
def choose_nearest_gem(obs, blackboard): ...
def go_to_charger(obs, blackboard): ...
def go_to_target(obs, blackboard): ...


class Scale(Node):
    gain: Array

    def tick(self, obs, blackboard):
        return SUCCESS, self.gain * obs, blackboard


class Priority(Composite, init=False): ...


class RoundRobin(Composite, init=False): ...


class Retry(Decorator): ...


robot = Tree(
    Sequence(
        Write(update_charging),
        Selector(
            Sequence(Condition(is_charging), Action(go_to_charger)),
            Sequence(
                Condition(any_gems_left),
                Selector(Invert(Condition(is_target_collected)), Write(choose_nearest_gem)),
                Action(go_to_target),
            ),
            Action(go_to_charger),
        ),
    ),
    default_action=jnp.zeros(2),
)

ROBOT = """\
Root
└─ → Sequence
   ├─ update_charging
   └─ ? Selector
      ├─ → Sequence
      │  ├─ is_charging
      │  └─ go_to_charger
      ├─ → Sequence
      │  ├─ any_gems_left
      │  ├─ ? Selector
      │  │  ├─ ! Invert
      │  │  │  └─ is_target_collected
      │  │  └─ choose_nearest_gem
      │  └─ go_to_target
      └─ go_to_charger"""


class TestWalk:
    def test_depth_first_rows(self):
        """Rows pair each node with its depth, in depth-first order."""
        inner = Invert(Action(go_to_target))
        node = Sequence(Condition(is_charging), inner)

        rows = walk(node)

        assert [depth for depth, _ in rows] == [0, 1, 1, 2]
        assert [n for _, n in rows] == [node, node.children[0], inner, inner.child]

    def test_tree_is_first_row(self):
        """A tree is its own row above the root node."""
        assert walk(robot)[:2] == [(0, robot), (1, robot.root)]

    def test_ignores_array_fields(self):
        """Fields that are not nodes add no rows."""
        node = Scale(jnp.array(2.0))

        assert walk(node) == [(0, node)]


class TestChip:
    def test_builtin_composites(self):
        """Sequences, selectors and parallels each have a colour, shared by every selector."""
        selectors = [Selector(), RandomSelector(), UtilitySelector(scores=jnp.zeros(0))]

        assert background(Sequence()) == (121, 197, 241)
        assert {background(node) for node in selectors} == {(224, 178, 113)}
        assert background(Parallel()) == (196, 172, 241)

    def test_user_composite(self):
        """A user-defined composite takes a colour fixed by its name, whatever it holds."""
        assert background(Priority(Action(go_to_target))) == background(Priority())
        assert len({background(node) for node in (Priority(), RoundRobin(), Sequence())}) == 3

    def test_user_decorator(self):
        """A user-defined decorator takes a greyed colour from its name, unlike a built-in one."""
        assert background(Invert(Action(go_to_target))) == (183, 186, 194)
        assert background(Retry(Action(go_to_target))) != background(Invert(Action(go_to_target)))

    def test_hashed_hues(self):
        """Hues from names stay clear of red and green, and every one can be shown on a screen."""
        hues = [_hashed_hue(f"Node{i}") for i in range(500)]

        assert all(55 <= hue <= 105 or 190 <= hue <= 345 for hue in hues)
        assert max(hues) - min(hues) > 280
        assert all(0 < min(_rgb(0.098, hue)) and max(_rgb(0.098, hue)) < 255 for hue in hues)

    def test_ink(self):
        """Names print in dark text on their colour."""
        assert _chip(Sequence()) == "\x1b[48;2;121;197;241m\x1b[38;2;25;25;30m"

    def test_bare_node(self):
        """A node outside the three families is unstyled."""
        assert _chip(Scale(jnp.array(2.0))) == ""


class TestRepr:
    def test_tree(self):
        """A tree prints a `Root` line above its nodes."""
        assert repr(robot) == ROBOT

    def test_node(self):
        """A node prints the subtree below it."""
        assert repr(Invert(Condition(is_charging))) == "! Invert\n└─ is_charging"

    def test_labels(self):
        """Labels line up in one column to the right, and nodes without one add nothing."""
        node = Selector(
            Sequence(
                Condition(is_charging, label="on the pad"),
                Action(go_to_charger),
                label="recharge",
            ),
            Action(go_to_target),
        )

        assert repr(node).split("\n") == [
            "? Selector",
            "├─ → Sequence         recharge",
            "│  ├─ is_charging     on the pad",
            "│  └─ go_to_charger",
            "└─ go_to_target",
        ]

    def test_leaf(self):
        """A leaf prints its function name."""
        assert repr(Action(go_to_target)) == "go_to_target"

    def test_partial_and_callable_object(self):
        """A partial is named after its function and a callable object after its type."""

        class Steer:
            def __call__(self, obs, blackboard): ...

        partial = functools.partial(functools.partial(go_to_target), blackboard=None)

        assert repr(Action(partial)) == "go_to_target"
        assert repr(Action(Steer())) == "Steer"

    def test_user_node(self):
        """A user-defined node prints its class name."""
        assert repr(Scale(jnp.array(2.0))) == "Scale"

    def test_colour_in_terminal(self, monkeypatch):
        """A terminal gets ANSI colour around the same text."""
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)

        coloured = repr(robot)

        assert "\x1b[" in coloured
        assert re.sub(r"\x1b\[[0-9;]*m", "", coloured) == ROBOT
