from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest

from bonsax import (
    FAILURE,
    SUCCESS,
    Action,
    Condition,
    Invert,
    Node,
    Selector,
    Sequence,
    Tree,
    Write,
)
from bonsax.typing import Array


class Scale(Node):
    gain: Array
    label: str = "scale"

    def tick(self, obs, blackboard):
        return SUCCESS, self.gain * obs, blackboard


def is_positive(obs, blackboard):
    return obs > 0


def double(obs, blackboard):
    return obs * 2.0


class TestNode:
    def test_array_fields_are_leaves(self):
        """Array fields are pytree leaves and other fields are static."""
        node = Scale(jnp.array(2.0))

        assert jax.tree.leaves(node) == [jnp.array(2.0)]

    def test_round_trip(self):
        """Mapping over a node keeps its type and static fields."""
        node = jax.tree.map(lambda x: x * 2, Scale(jnp.array(2.0), label="twice"))

        assert isinstance(node, Scale)
        assert node.gain == 4.0
        assert node.label == "twice"

    def test_nested_nodes_are_children(self):
        """A composite exposes the leaves of the nodes inside it."""
        node = Sequence(
            Condition(is_positive), Scale(jnp.array(2.0)), Invert(Scale(jnp.array(3.0)))
        )

        assert jax.tree.leaves(node) == [jnp.array(2.0), jnp.array(3.0)]

    def test_frozen(self):
        """Assigning to a field after construction raises."""
        node = Scale(jnp.array(2.0))

        with pytest.raises(AttributeError, match="frozen after __init__"):
            node.gain = jnp.array(3.0)

    def test_unannotated_field(self):
        """Assigning an undeclared attribute in `__init__` raises."""

        class Undeclared(Node):
            def __init__(self):
                self.gain = 1.0

        with pytest.raises(AttributeError, match="Unannotated field"):
            Undeclared()

    def test_tick_required(self):
        """A node without `tick` raises when ticked."""

        class Empty(Node):
            pass

        with pytest.raises(NotImplementedError, match="Empty must implement tick"):
            Tree(Empty(), default_action=jnp.zeros(())).select(jnp.array(1.0), jnp.array(0))


class TestTree:
    def test_tick_returns_root_status(self):
        """Tick returns the root's status with the action and blackboard that select returns."""
        tree = Tree(
            Sequence(Condition(is_positive), Action(double)), default_action=jnp.array(-1.0)
        )

        status, action, blackboard = tree.tick(jnp.array(3.0), jnp.array(0))
        failed, _, _ = tree.tick(jnp.array(-3.0), jnp.array(0))

        assert status == SUCCESS
        assert failed == FAILURE
        npt.assert_allclose(action, tree.select(jnp.array(3.0), jnp.array(0))[0])
        assert blackboard == 0

    def test_default_action(self):
        """The default action is returned when no action node is reached."""
        tree = Tree(
            Sequence(Condition(is_positive), Action(double)), default_action=jnp.array(-1.0)
        )

        action, _ = tree.select(jnp.array(-3.0), jnp.array(0))

        npt.assert_allclose(action, -1.0)

    def test_jit(self):
        """A jitted tick matches an eager one."""
        tree = Tree(
            Selector(Sequence(Condition(is_positive), Action(double)), Scale(jnp.array(3.0))),
            jnp.zeros(()),
        )
        obs, blackboard = jnp.array(-2.0), jnp.array(0)

        expected, _ = tree.select(obs, blackboard)
        result, _ = jax.jit(tree.select)(obs, blackboard)

        npt.assert_allclose(result, expected)

    def test_tree_as_argument(self):
        """A tree passes through `jit` as an argument."""
        tree = Tree(Scale(jnp.array(3.0)), default_action=jnp.zeros(()))

        result, _ = jax.jit(lambda tree, obs: tree.select(obs, jnp.array(0)))(tree, jnp.array(2.0))

        npt.assert_allclose(result, 6.0)

    def test_vmap_over_obs(self):
        """Each batch element takes its own branch."""
        tree = Tree(
            Selector(Sequence(Condition(is_positive), Action(double)), Scale(jnp.array(3.0))),
            jnp.zeros(()),
        )
        obs = jnp.array([1.0, -1.0])

        result, _ = jax.vmap(tree.select)(obs, jnp.zeros(2, dtype=int))

        npt.assert_allclose(result, [2.0, -3.0])

    def test_vmap_over_parameters(self):
        """A population of trees with different parameters ticks in one call."""

        def tick(gain):
            tree = Tree(Scale(gain), default_action=jnp.zeros(()))
            return tree.select(jnp.array(2.0), jnp.array(0))[0]

        npt.assert_allclose(jax.vmap(tick)(jnp.arange(3.0)), [0.0, 2.0, 4.0])

    def test_grad_through_parameters(self):
        """Gradients flow from the action to a node's parameters."""

        def tick(gain):
            tree = Tree(Sequence(Condition(is_positive), Scale(gain)), default_action=jnp.zeros(()))
            return tree.select(jnp.array(2.0), jnp.array(0))[0]

        npt.assert_allclose(jax.grad(tick)(jnp.array(5.0)), 2.0)


SPEED, REACH = 0.05, 0.05


class Env(NamedTuple):
    position: Array
    battery: Array
    gems: Array
    collected: Array
    charger: Array


class Blackboard(NamedTuple):
    charging: Array
    target: Array


def reset(key, num_gems=64):
    return Env(
        position=jnp.zeros(2),
        battery=jnp.ones(()),
        gems=jax.random.uniform(key, (num_gems, 2), minval=-1.0, maxval=1.0),
        collected=jnp.zeros(num_gems, dtype=bool),
        charger=jnp.zeros(2),
    )


def env_step(env, move):
    position = env.position + move * (env.battery > 0)
    at_charger = jnp.linalg.norm(position - env.charger) < REACH
    battery = jnp.clip(env.battery + jnp.where(at_charger, 0.05, -0.005), 0.0, 1.0)
    collected = env.collected | (jnp.linalg.norm(env.gems - position, axis=-1) < REACH)
    return env._replace(position=position, battery=battery, collected=collected)


def step_towards(position, goal):
    delta = goal - position
    distance = jnp.linalg.norm(delta)
    return delta * jnp.minimum(SPEED / (distance + 1e-6), 1.0)


def update_charging(obs, blackboard):
    charging = jnp.where(blackboard.charging, obs.battery < 0.95, obs.battery < 0.2)
    return blackboard._replace(charging=charging)


def is_charging(obs, blackboard):
    return blackboard.charging


def any_gems_left(obs, blackboard):
    return ~obs.collected.all()


def is_target_collected(obs, blackboard):
    return obs.collected[blackboard.target]


def choose_nearest_gem(obs, blackboard):
    distance = jnp.linalg.norm(obs.gems - obs.position, axis=-1)
    distance = jnp.where(obs.collected, jnp.inf, distance)
    return blackboard._replace(target=jnp.argmin(distance))


def go_to_charger(obs, blackboard):
    return step_towards(obs.position, obs.charger)


def go_to_target(obs, blackboard):
    return step_towards(obs.position, obs.gems[blackboard.target])


robot = Tree(
    Sequence(
        Write(update_charging),
        Selector(
            # Recharge
            Sequence(Condition(is_charging), Action(go_to_charger)),
            # Collect gems, keeping the current target until it is collected
            Sequence(
                Condition(any_gems_left),
                Selector(Invert(Condition(is_target_collected)), Write(choose_nearest_gem)),
                Action(go_to_target),
            ),
            # Park at the charger when finished
            Action(go_to_charger),
        ),
    ),
    default_action=jnp.zeros(2),
)


def rollout(key, num_steps=1000):
    env = reset(key)
    blackboard = Blackboard(charging=jnp.array(False), target=jnp.array(0))

    def step(carry, _):
        env, blackboard = carry
        action, blackboard = robot.select(env, blackboard)
        env = env_step(env, action)
        return (env, blackboard), (env.battery, blackboard.charging)

    (env, blackboard), (battery, was_charging) = jax.lax.scan(
        step, (env, blackboard), length=num_steps
    )
    return env, battery, was_charging


class TestGemRobot:
    def test_collects_every_gem(self):
        """A batch of robots collects every gem without running flat."""
        keys = jax.random.split(jax.random.key(0), 64)

        env, battery, _ = jax.jit(jax.vmap(rollout))(keys)

        assert env.collected.all()
        assert battery.min() > 0

    def test_recharges_and_parks(self):
        """Each robot recharges at least once and finishes at the charger."""
        keys = jax.random.split(jax.random.key(0), 64)

        env, _, was_charging = jax.jit(jax.vmap(rollout))(keys)

        assert was_charging.any(axis=1).all()
        npt.assert_allclose(env.position, jnp.zeros((64, 2)), atol=1e-5)
