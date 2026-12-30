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
    display,
)
from bonsax.display import _chip, walk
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
   ├─ update_charging                   write
   └─ ? Selector
      ├─ → Sequence
      │  ├─ is_charging                 condition
      │  └─ go_to_charger               action
      ├─ → Sequence
      │  ├─ any_gems_left               condition
      │  ├─ ? Selector
      │  │  ├─ ! Invert
      │  │  │  └─ is_target_collected   condition
      │  │  └─ choose_nearest_gem       write
      │  └─ go_to_target                action
      └─ go_to_charger                  action"""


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
        """Built-in composites are spaced along the hue range in the order they are defined."""
        assert "48;2;255;89;89m" in _chip(Sequence())
        assert "48;2;255;131;89m" in _chip(Selector())
        assert "48;2;255;172;89m" in _chip(RandomSelector())
        assert "48;2;255;214;89m" in _chip(UtilitySelector(scores=jnp.zeros(0)))
        assert "48;2;255;255;89m" in _chip(Parallel())

    def test_new_composite_respaces(self, monkeypatch):
        """Adding composites spreads every colour evenly along the same hue range."""
        monkeypatch.setattr(display, "_COMPOSITES", [Sequence, Selector, Priority])

        assert "48;2;255;172;89m" in _chip(Selector())
        assert "48;2;255;255;89m" in _chip(Priority())

    def test_user_composite(self):
        """A user-defined composite takes a paler colour fixed by its name, whatever it holds."""
        assert _chip(Priority(Action(go_to_target))) == _chip(Priority())
        assert _chip(Priority()) != _chip(RoundRobin())
        assert _chip(Priority()) != _chip(Sequence())

    def test_user_decorator(self):
        """A user-defined decorator takes the tinted grey, unlike a built-in one."""
        assert "48;2;192;204;240m" in _chip(Retry(Action(go_to_target)))
        assert "48;2;230;230;230m" in _chip(Invert(Action(go_to_target)))

    def test_bare_node(self):
        """A node outside the three families is unstyled."""
        assert _chip(Scale(jnp.array(2.0))) == ""


class TestRepr:
    def test_tree(self):
        """A tree prints a `Root` line above its nodes, with each leaf kind in one column."""
        assert repr(robot) == ROBOT

    def test_node(self):
        """A node prints the subtree below it."""
        assert repr(Invert(Condition(is_charging))) == "! Invert\n└─ is_charging   condition"

    def test_leaf(self):
        """A leaf prints its function name and kind."""
        assert repr(Action(go_to_target)) == "go_to_target   action"

    def test_partial_and_callable_object(self):
        """A partial is named after its function and a callable object after its type."""

        class Steer:
            def __call__(self, obs, blackboard): ...

        partial = functools.partial(functools.partial(go_to_target), blackboard=None)

        assert repr(Action(partial)) == "go_to_target   action"
        assert repr(Action(Steer())) == "Steer   action"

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
