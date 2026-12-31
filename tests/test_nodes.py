import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest

from bonsax.typing import Array

from bonsax import (
    Action,
    Composite,
    Condition,
    Cooldown,
    Decorator,
    Fail,
    FAILURE,
    RUNNING,
    SKIPPED,
    SUCCESS,
    Invert,
    Node,
    Parallel,
    RandomSelector,
    Repeat,
    Retry,
    Selector,
    Sequence,
    Succeed,
    Timeout,
    Tree,
    UtilitySelector,
    Write,
)


def is_positive(obs, blackboard):
    return obs > 0


def has_counted(obs, blackboard):
    return blackboard > 0


def double(obs, blackboard):
    return obs * 2.0


def negate(obs, blackboard):
    return -obs


def noise(obs, blackboard, key):
    return jax.random.normal(key)


def increment(obs, blackboard):
    return blackboard + 1


class Running(Node):
    def tick(self, obs, blackboard):
        return RUNNING, None, blackboard


def tick(node, obs, *, key=None):
    """Tick a node from a zero blackboard and a zero default action, returning everything."""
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

    def test_leaves_action_and_blackboard(self):
        """A condition changes neither the action nor the blackboard."""
        _, action, blackboard, _ = tick(Condition(is_positive), 1.0)

        assert action == 0.0
        assert blackboard == 0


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

        def vector(obs, blackboard):
            return jnp.ones(2)

        with pytest.raises(ValueError, match=r"vector returned shape \(2,\)"):
            tick(Action(vector), 0.0)


class Controls(NamedTuple):
    move: Array
    fire: Array


def go_right(obs, blackboard):
    return Controls(move=jnp.array(1.0), fire=jnp.array(False))


def fire(obs, blackboard, action):
    return action._replace(fire=jnp.array(True))


def slow_down(obs, blackboard, action):
    return action._replace(move=action.move / 2)


def is_firing(obs, blackboard, action):
    return action.fire


class Brake(Node):
    def tick(self, obs, blackboard, *, action):
        return SUCCESS, action._replace(move=jnp.array(0.0)), blackboard


class TestActionSoFar:
    default = Controls(move=jnp.array(0.0), fire=jnp.array(False))

    def test_updates_one_part(self):
        """A function declaring `action` receives the action so far and can change part of it."""
        node = Sequence(Action(go_right), Action(fire))

        _, action, _, _ = node.visit(0.0, jnp.array(0), self.default, True, None)

        npt.assert_allclose(action.move, 1.0)
        assert action.fire

    def test_adjusts_earlier_action(self):
        """A later leaf can adjust what an earlier leaf produced."""
        node = Parallel(Action(go_right), Action(slow_down))

        _, action, _, _ = node.visit(0.0, jnp.array(0), self.default, True, None)

        npt.assert_allclose(action.move, 0.5)

    def test_unreached_leaves_default(self):
        """An update that is not reached leaves the action as it was."""
        _, action, _, _ = Action(fire).visit(0.0, jnp.array(0), self.default, False, None)

        assert not action.fire

    def test_condition_reads_action(self):
        """A condition declaring `action` can test the action so far."""
        node = Sequence(Action(fire), Condition(is_firing))

        status, _, _, _ = node.visit(0.0, jnp.array(0), self.default, True, None)

        assert status == SUCCESS
        assert Condition(is_firing).visit(0.0, jnp.array(0), self.default, True, None)[0] == FAILURE

    def test_class_node(self):
        """A class node whose `tick` declares `action` receives it."""
        node = Sequence(Action(go_right), Brake())

        _, action, _, _ = node.visit(0.0, jnp.array(0), self.default, True, None)

        npt.assert_allclose(action.move, 0.0)

    def test_jit(self):
        """Updating part of an action works under `jit`."""
        tree = Tree(Sequence(Action(go_right), Action(fire)), self.default)

        action, _ = jax.jit(tree.select)(0.0, jnp.array(0))

        assert action.fire


class TestActionUntil:
    def test_runs_until_condition(self):
        """An action with `until` stays running, still producing its action, while it is false."""
        status, action, _, _ = tick(Action(double, until=is_positive), -3.0)

        assert status == RUNNING
        npt.assert_allclose(action, -6.0)

    def test_succeeds_when_condition_holds(self):
        """An action with `until` succeeds once the condition is true."""
        status, action, _, _ = tick(Action(double, until=is_positive), 3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, 6.0)

    def test_running_stops_sequence(self):
        """A running action ends its sequence, so later children wait."""
        status, _, blackboard, _ = tick(
            Sequence(Action(double, until=is_positive), Write(increment)), -3.0
        )

        assert status == RUNNING
        assert blackboard == 0


class TestWrite:
    def test_replaces_blackboard(self):
        """A write stores its function's result in the blackboard and succeeds."""
        status, _, blackboard, _ = tick(Write(increment), 0.0)

        assert status == SUCCESS
        assert blackboard == 1


class TestOptionalBlackboard:
    def test_tree_without_memory(self, key):
        """Every kind of leaf function can take the observation alone, and `select` too."""
        tree = Tree(
            Selector(
                Sequence(Condition(lambda obs: obs > 5), Action(lambda obs: obs * 2)),
                RandomSelector(
                    UtilitySelector(Action(lambda obs: -obs), scores=lambda obs: obs[None]),
                    logits=lambda obs: obs[None],
                ),
            ),
            default_action=jnp.array(0.0),
        )

        action, blackboard = tree.select(jnp.array(6.0), key=key)
        batch, _ = jax.jit(jax.vmap(lambda obs: tree.select(obs, key=key)))(jnp.array([6.0, 1.0]))

        assert action == 12 and blackboard is None
        assert batch.tolist() == [12, -1]

    @pytest.mark.parametrize(
        "fn, expected",
        [
            (lambda obs: 0, 0),
            (lambda obs, blackboard: blackboard, 7),
            (lambda obs, memory: memory, 7),
            (lambda obs, blackboard=None: blackboard, 7),
            (lambda *args: args[1], 7),
            (lambda obs, radius=2: radius, 2),
            (functools.partial(lambda obs, radius: radius, radius=3), 3),
            (lambda obs, action: action, 1),
            (lambda obs, blackboard, action: blackboard + action, 8),
        ],
    )
    def test_what_a_function_receives(self, fn, expected):
        """The blackboard goes to a second required argument, or to one named for it."""
        tree = Tree(Action(fn), default_action=jnp.array(1))

        action, _ = tree.select(jnp.array(0), jnp.array(7))

        assert action == expected

    def test_counter_needs_blackboard(self):
        """A node that keeps a counter says so when there is no blackboard."""
        tree = Tree(Cooldown(Action(lambda obs: obs), steps=2, counter="timer"), jnp.array(0))

        with pytest.raises(ValueError, match="'timer' is not a field of the blackboard"):
            tree.select(jnp.array(0))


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
        status, action, blackboard, statuses = tick(
            Sequence(Condition(is_positive), Write(increment), Action(double)), -3.0
        )

        assert status == FAILURE
        assert action == 0.0
        assert blackboard == 0
        npt.assert_array_equal(jnp.stack(statuses), [FAILURE, FAILURE, SKIPPED, SKIPPED])

    def test_stops_at_running(self):
        """A running child ends the sequence with its status."""
        status, _, blackboard, _ = tick(Sequence(Running(), Write(increment)), 0.0)

        assert status == RUNNING
        assert blackboard == 0

    def test_blackboard_threads_in_order(self):
        """A child sees the blackboard written by an earlier child on the same tick."""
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
            Sequence(lambda obs, blackboard: obs)  # type: ignore[arg-type]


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


class TestRandomSelector:
    def test_needs_key(self):
        """A random selector ticked without a key raises with the fix."""
        with pytest.raises(ValueError, match="RandomSelector needs a random key"):
            tick(RandomSelector(Action(double)), 1.0)

    def test_skips_failed_children(self, key):
        """A failed child is never chosen."""
        status, action, _, _ = tick(
            RandomSelector(Condition(is_positive), Action(negate)), -3.0, key=key
        )

        assert status == SUCCESS
        npt.assert_allclose(action, 3.0)

    def test_all_fail(self, key):
        """A random selector whose children all fail fails and changes nothing."""
        node = RandomSelector(
            Condition(is_positive), Sequence(Write(increment), Condition(is_positive))
        )
        status, action, blackboard, _ = tick(node, -3.0, key=key)

        assert status == FAILURE
        assert action == 0.0
        assert blackboard == 0

    def test_empty(self, key):
        """A random selector with no children fails."""
        status, _, _, _ = tick(RandomSelector(), 0.0, key=key)

        assert status == FAILURE

    def test_keeps_only_chosen_blackboard(self, key):
        """Only the chosen child's blackboard writes are kept."""
        _, _, blackboard, _ = tick(RandomSelector(Write(increment), Write(increment)), 0.0, key=key)

        assert blackboard == 1

    def test_samples_every_child(self):
        """With no logits, each child that does not fail is chosen about equally often."""
        node = RandomSelector(Action(double), Action(negate))
        keys = jax.random.split(jax.random.key(0), 400)

        _, action, _, _ = jax.vmap(lambda key: tick(node, 1.0, key=key))(keys)

        assert 0.4 < (action == 2.0).mean() < 0.6

    def test_logits(self, key):
        """Logits weight the choice, and minus infinity rules a child out."""
        node = RandomSelector(Action(double), Action(negate), logits=jnp.array([-jnp.inf, 0.0]))
        keys = jax.random.split(key, 50)

        _, action, _, _ = jax.vmap(lambda key: tick(node, 1.0, key=key))(keys)

        npt.assert_allclose(action, -1.0)

    def test_logits_function(self, key):
        """Logits can be a function of the observation and the blackboard."""

        def prefer_by_sign(obs, blackboard):
            return jnp.where(obs > 0, jnp.array([0.0, -jnp.inf]), jnp.array([-jnp.inf, 0.0]))

        node = RandomSelector(Action(double), Action(negate), logits=prefer_by_sign)

        _, doubled, _, _ = tick(node, 1.0, key=key)
        _, negated, _, _ = tick(node, -1.0, key=key)

        npt.assert_allclose(doubled, 2.0)
        npt.assert_allclose(negated, 1.0)

    def test_statuses(self, key):
        """Failed children report failure, the chosen child its status, and the rest are skipped."""
        node = RandomSelector(
            Condition(is_positive),
            Action(double),
            Action(negate),
            logits=jnp.array([0.0, -jnp.inf, 0.0]),
        )
        _, _, _, statuses = tick(node, -1.0, key=key)

        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, FAILURE, SKIPPED, SUCCESS])

    def test_jit(self, key):
        """A tree with a random selector jits and takes its key through `select`."""
        tree = Tree(RandomSelector(Action(double), Action(negate)), default_action=jnp.zeros(()))

        action, _ = jax.jit(tree.select)(jnp.array(1.0), jnp.array(0), key=key)

        assert action in (2.0, -1.0)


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
    def visit(self, obs, blackboard, action, reached, key):
        _, action, blackboard, below = self.child.visit(obs, blackboard, action, reached, key)
        status = jnp.asarray(SUCCESS)
        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class All(Composite, init=False):
    def visit(self, obs, blackboard, action, reached, key):
        statuses = []
        for child in self.children:
            _, action, blackboard, below = child.visit(obs, blackboard, action, reached, key)
            statuses += below
        status = jnp.asarray(SUCCESS)
        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *statuses]


class TestCustomNodes:
    def test_decorator(self):
        """A user-defined decorator overrides `visit` to change its child's status."""
        status, _, _, statuses = tick(ForceSuccess(Condition(is_positive)), -1.0)

        assert status == SUCCESS
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, FAILURE])

    def test_composite(self):
        """A user-defined composite visits every child, even after one fails."""
        status, action, blackboard, _ = tick(All(Condition(is_positive), Write(increment)), -1.0)

        assert status == SUCCESS
        assert blackboard == 1

    def test_skipped_inside_builtin(self):
        """A user-defined node that is not reached keeps its results out and reports skipped."""
        tree = Selector(Action(double), All(Write(increment)))
        _, _, blackboard, statuses = tick(tree, 1.0)

        assert blackboard == 0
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


class Blackboard(NamedTuple):
    timer: Array
    hits: Array


def hit(obs, blackboard):
    return blackboard._replace(hits=blackboard.hits + 1)


def never(obs, blackboard):
    return False


def run(node, reached, *, obs=1.0, key=None):
    """Visit a node once per entry of `reached`, and return the statuses and final blackboard."""
    blackboard = Blackboard(timer=jnp.array(0), hits=jnp.array(0))
    statuses = []
    for i, is_reached in enumerate(reached):
        tick_key = None if key is None else jax.random.fold_in(key, i)
        status, _, blackboard, _ = node.visit(
            jnp.asarray(obs), blackboard, jnp.zeros(()), is_reached, tick_key
        )
        statuses.append(int(status))
    return statuses, blackboard


class TestParallel:
    def test_all_succeed(self):
        """A parallel whose children all succeed succeeds, keeping every child's results."""
        status, action, blackboard, _ = tick(Parallel(Write(increment), Action(double)), 3.0)

        assert status == SUCCESS
        assert blackboard == 1
        npt.assert_allclose(action, 6.0)

    def test_failure_does_not_stop_others(self):
        """A parallel with a failing child fails, but still ticks the children after it."""
        status, _, blackboard, statuses = tick(
            Parallel(Condition(is_positive), Write(increment)), -1.0
        )

        assert status == FAILURE
        assert blackboard == 1
        npt.assert_array_equal(jnp.stack(statuses), [FAILURE, FAILURE, SUCCESS])

    def test_running(self):
        """A parallel with a running child and no failure is running."""
        status, _, _, _ = tick(Parallel(Action(double), Running()), 1.0)

        assert status == RUNNING

    def test_failure_beats_running(self):
        """A parallel with both a running and a failing child fails."""
        status, _, _, _ = tick(Parallel(Running(), Condition(is_positive)), -1.0)

        assert status == FAILURE

    def test_empty(self):
        """A parallel with no children succeeds."""
        status, _, _, _ = tick(Parallel(), 0.0)

        assert status == SUCCESS

    def test_enough_successes(self):
        """A parallel given `successes` succeeds once that many children do."""
        node = Parallel(Condition(is_positive), Running(), Action(double), successes=1)

        status, _, _, _ = tick(node, -1.0)

        assert status == SUCCESS

    def test_too_few_successes_runs(self):
        """A parallel short of `successes` is running while enough children could still succeed."""
        node = Parallel(Condition(is_positive), Running(), Action(double), successes=2)

        status, _, _, _ = tick(node, -1.0)

        assert status == RUNNING

    def test_fails_when_successes_out_of_reach(self):
        """A parallel fails once too many children have failed for `successes` to be met."""
        node = Parallel(Condition(is_positive), Condition(is_positive), Running(), successes=2)

        status, _, _, _ = tick(node, -1.0)

        assert status == FAILURE


class TestCooldown:
    def test_blocks_after_success(self):
        """A cooldown fails for `steps` ticks after its child succeeds, then lets it run again."""
        statuses, blackboard = run(Cooldown(Write(hit), steps=2, counter="timer"), [True] * 7)

        assert statuses == [SUCCESS, FAILURE, FAILURE, SUCCESS, FAILURE, FAILURE, SUCCESS]
        assert blackboard.hits == 3

    def test_counts_while_not_reached(self):
        """By default the cooldown keeps counting down on ticks where it is not reached."""
        node = Cooldown(Write(hit), steps=2, counter="timer")

        statuses, blackboard = run(node, [True, False, False, True])

        assert statuses[-1] == SUCCESS
        assert blackboard.hits == 2

    def test_only_when_reached(self):
        """With `only_when_reached`, ticks where the cooldown is not reached do not count."""
        node = Cooldown(Write(hit), steps=2, counter="timer", only_when_reached=True)

        statuses, blackboard = run(node, [True, False, False, True])

        assert statuses[-1] == FAILURE
        assert blackboard.hits == 1

    def test_counts_inside_random_selector(self, key):
        """A cooldown that a random selector does not choose still counts down."""
        node = RandomSelector(Cooldown(Write(hit), steps=2, counter="timer"), Action(double))

        _, blackboard = run(node, [True] * 30, key=key)

        assert blackboard.hits > 1

    def test_no_cooldown_after_failure(self):
        """A child that fails does not start the cooldown."""
        node = Cooldown(Condition(is_positive), steps=2, counter="timer")

        _, blackboard = run(node, [True], obs=-1.0)

        assert blackboard.timer == 0

    def test_dict_blackboard(self):
        """The counter can be a key of a dict blackboard."""
        node = Cooldown(Action(double), steps=2, counter="timer")

        _, _, blackboard, _ = node.visit(
            jnp.array(1.0), {"timer": jnp.array(0)}, jnp.zeros(()), True, None
        )

        assert blackboard["timer"] == 2

    def test_missing_field(self):
        """A counter that is not a field of the blackboard raises with the fix."""
        with pytest.raises(
            ValueError, match="Cooldown counter 'timer' is not a field of the blackboard"
        ):
            tick(Cooldown(Action(double), steps=2, counter="timer"), 1.0)

    def test_scan(self):
        """In a jitted rollout a blocked cooldown fails, so its selector takes the next branch."""
        tree = Tree(
            Selector(Cooldown(Action(double), steps=2, counter="timer"), Action(negate)),
            default_action=jnp.zeros(()),
        )

        def step(blackboard, _):
            action, blackboard = tree.select(jnp.array(1.0), blackboard)
            return blackboard, action

        blackboard = Blackboard(timer=jnp.array(0), hits=jnp.array(0))
        _, actions = jax.jit(lambda m: jax.lax.scan(step, m, length=6))(blackboard)

        npt.assert_allclose(actions, [2.0, -1.0, -1.0, 2.0, -1.0, -1.0])


class TestTimeout:
    def test_fails_long_running_child(self):
        """A child that runs for `steps` ticks in a row fails on the next, then may start again."""
        node = Timeout(Action(double, until=never), steps=2, counter="timer")

        statuses, _ = run(node, [True] * 5)

        assert statuses == [RUNNING, RUNNING, FAILURE, RUNNING, RUNNING]

    def test_resets_when_not_reached(self):
        """A tick where the timeout is not reached restarts its count."""
        node = Timeout(Action(double, until=never), steps=2, counter="timer")

        statuses, _ = run(node, [True, False, True, True, True])

        assert statuses[2:] == [RUNNING, RUNNING, FAILURE]

    def test_passes_through_finished_child(self):
        """A child that finishes in time keeps its status and leaves the count at zero."""
        statuses, blackboard = run(Timeout(Action(double), steps=2, counter="timer"), [True])

        assert statuses == [SUCCESS]
        assert blackboard.timer == 0


class TestRepeat:
    def test_succeeds_after_enough_successes(self):
        """A repeat is running until its child has succeeded `times` times, then starts again."""
        statuses, blackboard = run(Repeat(Write(hit), times=3, counter="timer"), [True] * 4)

        assert statuses == [RUNNING, RUNNING, SUCCESS, RUNNING]
        assert blackboard.hits == 4

    def test_child_failure_fails_and_restarts(self):
        """A failing child fails the repeat and clears its count."""
        node = Repeat(Condition(is_positive), times=3, counter="timer")
        blackboard = Blackboard(timer=jnp.array(2), hits=jnp.array(0))

        status, _, blackboard, _ = node.visit(
            jnp.array(-1.0), blackboard, jnp.zeros(()), True, None
        )

        assert status == FAILURE
        assert blackboard.timer == 0

    def test_holds_count_when_not_reached(self):
        """Ticks where the repeat is not reached neither add to nor clear its count."""
        statuses, _ = run(Repeat(Write(hit), times=2, counter="timer"), [True, False, True])

        assert statuses[-1] == SUCCESS


class TestRetry:
    def test_fails_after_enough_failures(self):
        """A retry is running until its child has failed `times` times, then starts again."""
        node = Retry(Condition(is_positive), times=3, counter="timer")

        statuses, _ = run(node, [True] * 4, obs=-1.0)

        assert statuses == [RUNNING, RUNNING, FAILURE, RUNNING]

    def test_child_success_succeeds_and_restarts(self):
        """A succeeding child succeeds the retry and clears its count."""
        node = Retry(Condition(is_positive), times=3, counter="timer")
        blackboard = Blackboard(timer=jnp.array(2), hits=jnp.array(0))

        status, _, blackboard, _ = node.visit(jnp.array(1.0), blackboard, jnp.zeros(()), True, None)

        assert status == SUCCESS
        assert blackboard.timer == 0

    def test_holds_count_when_not_reached(self):
        """Ticks where the retry is not reached neither add to nor clear its count."""
        node = Retry(Condition(is_positive), times=2, counter="timer")

        statuses, _ = run(node, [True, False, True], obs=-1.0)

        assert statuses[-1] == FAILURE


class TestSucceed:
    def test_failure_becomes_success(self):
        """A failing child is reported as success, and the child keeps its own status."""
        status, _, _, statuses = tick(Succeed(Condition(is_positive)), -1.0)

        assert status == SUCCESS
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, FAILURE])

    def test_running_passes_through(self):
        """A running child is still reported as running."""
        status, _, _, _ = tick(Succeed(Running()), 0.0)

        assert status == RUNNING

    def test_keeps_sequence_going(self):
        """A sequence carries on past a failing step wrapped in succeed."""
        status, action, _, _ = tick(Sequence(Succeed(Condition(is_positive)), Action(double)), -3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, -6.0)


class TestFail:
    def test_success_becomes_failure(self):
        """A succeeding child is reported as failure, keeping its blackboard write."""
        status, _, blackboard, _ = tick(Fail(Write(increment)), 0.0)

        assert status == FAILURE
        assert blackboard == 1

    def test_running_passes_through(self):
        """A running child is still reported as running."""
        status, _, _, _ = tick(Fail(Running()), 0.0)

        assert status == RUNNING


def prefer_second(obs, blackboard):
    return jnp.stack([0.0, obs])


class TestUtilitySelector:
    def test_ticks_highest_score(self):
        """Only the child with the highest score is ticked, and the others are skipped."""
        node = UtilitySelector(Action(double), Action(negate), scores=jnp.array([0.0, 1.0]))

        status, action, _, statuses = tick(node, 3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, -3.0)
        npt.assert_array_equal(jnp.stack(statuses), [SUCCESS, SKIPPED, SUCCESS])

    def test_skips_failed_children(self):
        """A failed child is passed over for the next highest score."""
        node = UtilitySelector(Condition(is_positive), Action(negate), scores=jnp.array([1.0, 0.0]))

        status, action, _, _ = tick(node, -3.0)

        assert status == SUCCESS
        npt.assert_allclose(action, 3.0)

    def test_all_fail(self):
        """A utility selector whose children all fail fails and changes nothing."""
        node = UtilitySelector(
            Condition(is_positive),
            Sequence(Write(increment), Condition(is_positive)),
            scores=jnp.array([0.0, 1.0]),
        )

        status, action, blackboard, _ = tick(node, -3.0)

        assert status == FAILURE
        assert action == 0.0
        assert blackboard == 0

    def test_scores_from_function(self):
        """Scores given as a function are computed from obs and the blackboard on each tick."""
        node = UtilitySelector(Action(double), Action(negate), scores=prefer_second)

        _, low, _, _ = tick(node, -1.0)
        _, high, _, _ = tick(node, 1.0)

        npt.assert_allclose(low, -2.0)
        npt.assert_allclose(high, -1.0)

    def test_jit_and_vmap(self):
        """A utility selector traces under jit and vmap, choosing per batch element."""
        tree = Tree(
            UtilitySelector(Action(double), Action(negate), scores=prefer_second),
            default_action=jnp.zeros(()),
        )

        actions, _ = jax.jit(jax.vmap(tree.select))(jnp.array([-1.0, 1.0]), jnp.zeros(2))

        npt.assert_allclose(actions, [-2.0, -1.0])

    def test_empty(self):
        """A utility selector with no children fails."""
        status, _, _, _ = tick(UtilitySelector(scores=jnp.array([])), 0.0)

        assert status == FAILURE
