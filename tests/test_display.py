import re

import jax.numpy as jnp

from bonsax import SUCCESS, Action, Condition, Invert, Node, Selector, Sequence, Tree, Write
from bonsax import display
from bonsax.display import _chip, walk
from bonsax.typing import Array


def update_charging(obs, memory): ...
def is_charging(obs, memory): ...
def any_gems_left(obs, memory): ...
def is_target_collected(obs, memory): ...
def choose_nearest_gem(obs, memory): ...
def go_to_charger(obs, memory): ...
def go_to_target(obs, memory): ...


class Scale(Node):
    gain: Array

    def tick(self, obs, memory):
        return SUCCESS, self.gain * obs, memory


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
        """Rows list each node's depth, class name and label in depth-first order."""
        rows = walk(Sequence(Condition(is_charging), Invert(Action(go_to_target))))

        assert rows == [
            (0, "Sequence", "Sequence"),
            (1, "Condition", "is_charging"),
            (1, "Invert", "Invert"),
            (2, "Action", "go_to_target"),
        ]

    def test_ignores_array_fields(self):
        """Fields that are not nodes add no rows."""
        assert walk(Scale(jnp.array(2.0))) == [(0, "Scale", "Scale")]


class TestChip:
    def test_first_and_last_composite(self):
        """The first and last built-in composites take the two ends of the hue range."""
        assert "48;2;255;89;89m" in _chip("Sequence", 2)[1]
        assert "48;2;255;255;89m" in _chip("Selector", 2)[1]

    def test_new_composite_respaces(self, monkeypatch):
        """Adding composites spreads every colour evenly along the same hue range."""
        names = ("Sequence", "Selector", "RandomSelector", "Parallel")
        monkeypatch.setattr(display, "_COMPOSITES", dict.fromkeys(names, ""))

        assert "48;2;255;144;89m" in _chip("Selector", 2)[1]
        assert "48;2;255;255;89m" in _chip("Parallel", 2)[1]

    def test_user_composite(self):
        """A user-defined node with several children takes a paler colour fixed by its name."""
        assert _chip("Priority", 3) == _chip("Priority", 2)
        assert _chip("Priority", 2) != _chip("RoundRobin", 2)

    def test_user_decorator(self):
        """A user-defined node with one child takes the tinted grey, unlike a built-in decorator."""
        assert "48;2;192;204;240m" in _chip("Retry", 1)[1]
        assert "48;2;230;230;230m" in _chip("Invert", 1)[1]

    def test_user_leaf(self):
        """A user-defined node with no children is unstyled."""
        assert _chip("Scale", 0) == ("", "")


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
