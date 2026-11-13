import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest

from bonsax import (
    Action,
    Composite,
    Condition,
    Decorator,
    FAILURE,
    RUNNING,
    SKIPPED,
    SUCCESS,
    Invert,
    Node,
    Selector,
    Sequence,
    Tree,
    Write,
)


def is_positive(obs, memory):
    return obs > 0


def has_counted(obs, memory):
    return memory > 0


def double(obs, memory):
    return obs * 2.0


def negate(obs, memory):
    return -obs


def noise(obs, memory, key):
    return jax.random.normal(key)


def increment(obs, memory):
    return memory + 1


class Running(Node):
    def tick(self, obs, memory):
        return RUNNING, None, memory


def tick(node, obs, *, key=None):
    """Tick a node from zero memory and a zero default action, returning everything."""
    return node.visit(jnp.asarray(obs), jnp.array(0), jnp.zeros(()), True, key)


class TestCondition:
    def test_true_succeeds(self):
        """A true condition succeeds."""
        status, _, _, _ = tick(Condition(is_positive), 1.0)

        assert status == SUCCESS

    def test_false_fails(self):
        """A false condition fails."""
        status, _, _, _ = tick(Condition(is_positive), -1.0)

        assert status == FAILURE

    def test_leaves_action_and_memory(self):
        """A condition changes neither the action nor memory."""
        _, action, memory, _ = tick(Condition(is_positive), 1.0)

        assert action == 0.0
        assert memory == 0


class TestAction:
    def test_produces_action(self):
        """An action writes its function's result and succeeds."""
        status, action, _, _ = tick(Action(double), 3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, 6.0)

    def test_receives_declared_key(self):
        """A function declaring `key` receives one."""
        key = jax.random.key(0)
        _, action, _, _ = tick(Action(noise), 0.0, key=key)

        npt.assert_allclose(action, jax.random.normal(key))

    def test_missing_key(self):
        """A function declaring `key` raises when the tree is ticked without one."""
        with pytest.raises(ValueError, match="noise needs a random key"):
            tick(Action(noise), 0.0)

    def test_wrong_shape(self):
        """An action whose shape differs from the default action raises."""

        def vector(obs, memory):
            return jnp.ones(2)

        with pytest.raises(ValueError, match=r"vector returned shape \(2,\)"):
            tick(Action(vector), 0.0)


class TestWrite:
    def test_replaces_memory(self):
        """A write stores its function's result in memory and succeeds."""
        status, _, memory, _ = tick(Write(increment), 0.0)

        assert status == SUCCESS
        assert memory == 1


class TestSequence:
    def test_all_succeed(self):
        """A sequence whose children all succeed succeeds, and the last action wins."""
        status, action, _, _ = tick(
            Sequence(Condition(is_positive), Action(double), Action(negate)), 3.0
        )

        assert status == SUCCESS
        npt.assert_allclose(action, -3.0)

    def test_stops_at_failure(self):
        """Children after a failure are skipped and their writes have no effect."""
        status, action, memory, statuses = tick(
            Sequence(Condition(is_positive), Write(increment), Action(double)), -3.0
        )

        assert status == FAILURE
        assert action == 0.0
        assert memory == 0
        npt.assert_array_equal(jnp.stack(statuses), [FAILURE, FAILURE, SKIPPED, SKIPPED])

    def test_stops_at_running(self):
        """A running child ends the sequence with its status."""
        status, _, memory, _ = tick(Sequence(Running(), Write(increment)), 0.0)

        assert status == RUNNING
        assert memory == 0

    def test_memory_threads_in_order(self):
        """A child sees memory written by an earlier child on the same tick."""
        status, _, _, _ = tick(Sequence(Write(increment), Condition(has_counted)), 0.0)

        assert status == SUCCESS

    def test_empty(self):
        """A sequence with no children succeeds."""
        status, _, _, _ = tick(Sequence(), 0.0)

        assert status == SUCCESS

    def test_children_get_distinct_keys(self):
        """Stochastic children of one composite draw different values from one key."""
        _, first, _, _ = tick(Sequence(Action(noise)), 0.0, key=jax.random.key(0))
        _, second, _, _ = tick(
            Sequence(Condition(is_positive), Action(noise)), 1.0, key=jax.random.key(0)
        )

        assert first != second

    def test_rejects_functions(self):
        """A plain function child raises with the fix."""
        with pytest.raises(TypeError, match="Wrap functions with Condition, Action or Write"):
            Sequence(lambda obs, memory: obs)  # type: ignore[arg-type]


class TestSelector:
    def test_first_success_wins(self):
        """A selector stops at its first successful child and skips the rest."""
        status, action, _, statuses = tick(Selector(Action(double), Action(negate)), 3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, 6.0)
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, SUCCESS, SKIPPED])

    def test_falls_through_failures(self):
        """A selector moves past failing children to the next one."""
        status, action, _, _ = tick(Selector(Condition(is_positive), Action(negate)), -3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, 3.0)

    def test_all_fail(self):
        """A selector whose children all fail fails."""
        status, _, _, _ = tick(Selector(Condition(is_positive), Condition(is_positive)), -3.0)

        assert status == FAILURE

    def test_empty(self):
        """A selector with no children fails."""
        status, _, _, _ = tick(Selector(), 0.0)

        assert status == FAILURE


class TestInvert:
    def test_swaps_success_and_failure(self):
        """Success becomes failure and failure becomes success."""
        succeeded, _, _, _ = tick(Invert(Condition(is_positive)), -1.0)
        failed, _, _, _ = tick(Invert(Condition(is_positive)), 1.0)

        assert succeeded == SUCCESS
        assert failed == FAILURE

    def test_running_passes_through(self):
        """A running child stays running."""
        status, _, _, _ = tick(Invert(Running()), 0.0)

        assert status == RUNNING

    def test_skipped_with_child(self):
        """An unreached decorator and its child are both reported as skipped."""
        _, _, _, statuses = tick(Selector(Action(double), Invert(Condition(is_positive))), 1.0)

        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, SUCCESS, SKIPPED, SKIPPED])


class ForceSuccess(Decorator):
    def visit(self, obs, memory, action, reached, key):
        _, action, memory, below = self.child.visit(obs, memory, action, reached, key)
        status = jnp.asarray(SUCCESS)
        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]


class All(Composite, init=False):
    def visit(self, obs, memory, action, reached, key):
        statuses = []
        for child in self.children:
            _, action, memory, below = child.visit(obs, memory, action, reached, key)
            statuses += below
        status = jnp.asarray(SUCCESS)
        return status, action, memory, [jnp.where(reached, status, SKIPPED), *statuses]


class TestCustomNodes:
    def test_decorator(self):
        """A user-defined decorator overrides `visit` to change its child's status."""
        status, _, _, statuses = tick(ForceSuccess(Condition(is_positive)), -1.0)

        assert status == SUCCESS
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, FAILURE])

    def test_composite(self):
        """A user-defined composite visits every child, even after one fails."""
        status, action, memory, _ = tick(All(Condition(is_positive), Write(increment)), -1.0)

        assert status == SUCCESS
        assert memory == 1

    def test_skipped_inside_builtin(self):
        """A user-defined node that is not reached keeps its results out and reports skipped."""
        tree = Selector(Action(double), All(Write(increment)))
        _, _, memory, statuses = tick(tree, 1.0)

        assert memory == 0
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, SUCCESS, SKIPPED, SKIPPED])


class TestNesting:
    def test_inner_failure_does_not_block_outer(self):
        """A failed inner sequence lets the outer selector continue."""
        tree = Tree(
            Selector(
                Sequence(Condition(is_positive), Action(double)),
                Action(negate),
            ),
            default_action=jnp.zeros(()),
        )

        taken, _ = tree.select(jnp.array(3.0), jnp.array(0))
        fallback, _ = tree.select(jnp.array(-3.0), jnp.array(0))

        npt.assert_allclose(taken, 6.0)
        npt.assert_allclose(fallback, 3.0)
