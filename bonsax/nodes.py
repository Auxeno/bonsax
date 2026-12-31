"""Built-in behaviour tree nodes.

Leaves:
    Condition  Succeeds when a function returns true.
    Action     Produces an action from a function, optionally running until a condition holds.
    Write      Updates the blackboard from a function.

Composites:
    Sequence   Ticks children in order until one does not succeed.
    Selector   Ticks children in order until one does not fail.
    RandomSelector  Ticks one child sampled from those that do not fail.
    UtilitySelector  Ticks the highest scoring child that does not fail.
    Parallel   Ticks every child.

Decorators:
    Invert     Swaps the success and failure of its child.
    Succeed    Reports success where its child fails.
    Fail       Reports failure where its child succeeds.
    Cooldown   Blocks its child for some ticks after it succeeds.
    Timeout    Fails a child that runs for too long.
    Repeat     Runs its child until it has succeeded a number of times.
    Retry      Runs its child until it has failed a number of times.

Bases:
    Leaf       Wraps a function.
    Composite  Holds ordered children.
    Decorator  Holds one child.

Every node belongs to one of these three families. Subclass one to write your own.

Any node takes an optional `label`, shown when the tree is printed or plotted.
Leaf functions take `obs`, plus `blackboard`, `action` and `key` if they declare them.
A function that declares `action` receives the action so far, so it can change part of it.
Stateful decorators keep a counter in a blackboard field the user names.
"""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from .tree import FAILURE, RUNNING, SKIPPED, SUCCESS, Node, _call, _name
from .typing import Array, Bool, Int, PRNGKey, PyTree


class Leaf(Node):
    """Base for nodes that wrap a function of `obs`, and of `blackboard` if it takes one.

    >>> class Probe(Leaf):
    ...     def tick(self, obs, blackboard):
    ...         return jnp.where(self.fn(obs, blackboard), SUCCESS, RUNNING), None, blackboard
    """

    fn: Callable
    label: str | None = dataclasses.field(default=None, kw_only=True)

    def _name(self) -> str:
        return _name(self.fn)


class Condition(Leaf):
    """Succeed when `fn` is true, fail otherwise.

    >>> def is_battery_low(obs):
    ...     return obs.battery < 0.2
    >>> node = Condition(is_battery_low)
    """

    def tick(
        self,
        obs: PyTree,
        blackboard: PyTree,
        *,
        action: PyTree = None,
        key: PRNGKey | None = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        passed = _call(self.fn, obs, blackboard, action, key)

        return jnp.where(passed, SUCCESS, FAILURE), None, blackboard


class Action(Leaf):
    """Produce the action `fn` returns and succeed, or keep running until `until` holds.

    >>> def go_to_charger(obs):
    ...     return obs.charger - obs.position
    >>> node = Action(go_to_charger)
    >>> def fire(obs, action):
    ...     return action._replace(fire=True)  # changes one part of the action so far
    >>> node = Action(fire)
    >>> node = Action(go_to_charger, until=is_battery_full)  # RUNNING while the battery fills
    """

    until: Callable | None = None

    def tick(
        self,
        obs: PyTree,
        blackboard: PyTree,
        *,
        action: PyTree = None,
        key: PRNGKey | None = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        new_action = _call(self.fn, obs, blackboard, action, key)
        if self.until is None:
            return SUCCESS, new_action, blackboard

        finished = _call(self.until, obs, blackboard, action, key)

        return jnp.where(finished, SUCCESS, RUNNING), new_action, blackboard


class Write(Leaf):
    """Replace the blackboard with what `fn` returns and succeed.

    >>> def start_charging(obs, blackboard):
    ...     return blackboard._replace(charging=True)
    >>> node = Write(start_charging)
    """

    def tick(
        self,
        obs: PyTree,
        blackboard: PyTree,
        *,
        action: PyTree = None,
        key: PRNGKey | None = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        return SUCCESS, None, _call(self.fn, obs, blackboard, action, key)


class Composite(Node):
    """Base for nodes with ordered children, visited in turn while each returns `proceed`.

    >>> class All(Composite, init=False):
    ...     def visit(self, obs, blackboard, action, reached, key):
    ...         statuses = []
    ...         for child in self.children:
    ...             visited = child.visit(obs, blackboard, action, reached, key)
    ...             _, action, blackboard, below = visited
    ...             statuses += below
    ...         status = jnp.asarray(SUCCESS)
    ...         return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *statuses]
    """

    children: tuple[Node, ...]
    label: str | None = dataclasses.field(default=None, kw_only=True)
    proceed = SUCCESS

    def __init__(self, *children: Node, label: str | None = None) -> None:

        functions = [child for child in children if not isinstance(child, Node)]
        if functions:
            raise TypeError(
                f"{type(self).__name__} children must be nodes, got {functions}. "
                "Wrap functions with Condition, Action or Write."
            )

        self.children = children
        self.label = label

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        entered = reached
        status = jnp.asarray(self.proceed)
        statuses = []

        for i, child in enumerate(self.children):
            child_key = None if key is None else jax.random.fold_in(key, i)
            child_status, action, blackboard, child_statuses = child.visit(
                obs, blackboard, action, reached, child_key
            )
            # The composite reports the status of the last child it reached
            status = jnp.where(reached, child_status, status)
            reached = reached & (child_status == self.proceed)
            statuses += child_statuses

        return status, action, blackboard, [jnp.where(entered, status, SKIPPED), *statuses]


class Sequence(Composite, init=False):
    """Tick children in order until one does not succeed. Succeeds if all do.

    >>> recharge = Sequence(Condition(is_battery_low), Action(go_to_charger))
    """

    proceed = SUCCESS


class Selector(Composite, init=False):
    """Tick children in order until one does not fail. Fails if all do.

    >>> behaviour = Selector(recharge, collect_gems, idle, label="choose what to do")
    """

    proceed = FAILURE


def _visit_one(
    node: Composite,
    weights: Array,
    pick: Callable,
    obs: PyTree,
    blackboard: PyTree,
    action: PyTree,
    reached: Bool[Array, ""] | bool,
    key: PRNGKey | None,
) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:
    """Visit the children of `node`, keeping only the one `pick` chooses by weight."""
    if not node.children:
        return jnp.asarray(FAILURE), action, blackboard, [jnp.where(reached, FAILURE, SKIPPED)]

    # A first pass from one shared blackboard finds which children fail, keeping no results
    keys = [None if key is None else jax.random.fold_in(key, i) for i in range(len(node.children))]
    tried = [
        child.visit(obs, blackboard, action, reached, keys[i])
        for i, child in enumerate(node.children)
    ]
    statuses = jnp.stack([visit[0] for visit in tried])
    failed = statuses == FAILURE

    choice = pick(jnp.where(failed, -jnp.inf, weights))
    status = jnp.where(failed.all(), FAILURE, statuses[choice])

    # A second pass reaches only the chosen child, so counters in the others still advance
    below = []
    for i, child in enumerate(node.children):
        chosen = reached & ~failed.all() & (choice == i)
        _, action, blackboard, child_statuses = child.visit(
            obs, blackboard, action, chosen, keys[i]
        )
        # Failed children report the statuses that made them fail
        below += [jnp.where(failed[i], a, b) for a, b in zip(tried[i][3], child_statuses)]

    return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class RandomSelector(Composite, init=False):
    """Tick one child, sampled by `logits` from those that do not fail. Fails if all do.

    >>> explore = RandomSelector(Action(wander), Action(go_to_target), logits=jnp.array([0.0, 2.0]))
    >>> action, blackboard = Tree(explore, default_action).select(obs, blackboard, key=key)
    """

    logits: Array | Callable | None

    def __init__(
        self,
        *children: Node,
        logits: Array | Callable | None = None,
        label: str | None = None,
    ) -> None:

        super().__init__(*children, label=label)

        self.logits = logits if logits is None or callable(logits) else jnp.asarray(logits)

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        if key is None:
            raise ValueError("RandomSelector needs a random key. Pass key=... to Tree.select.")

        logits = (
            _call(self.logits, obs, blackboard, key=key) if callable(self.logits) else self.logits
        )
        logits = jnp.zeros(len(self.children)) if logits is None else logits
        sample = functools.partial(
            jax.random.categorical, jax.random.fold_in(key, len(self.children))
        )

        return _visit_one(self, logits, sample, obs, blackboard, action, reached, key)


class UtilitySelector(Composite, init=False):
    """Tick the child with the highest of `scores` among those that do not fail. Fails if all do.

    >>> def score_needs(obs):
    ...     return jnp.stack([1.0 - obs.battery, obs.gems_in_view])
    >>> behaviour = UtilitySelector(recharge, collect_gems, scores=score_needs)
    """

    scores: Array | Callable

    def __init__(
        self,
        *children: Node,
        scores: Array | Callable,
        label: str | None = None,
    ) -> None:

        super().__init__(*children, label=label)

        self.scores = scores if callable(scores) else jnp.asarray(scores)

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        scores = (
            _call(self.scores, obs, blackboard, key=key) if callable(self.scores) else self.scores
        )

        return _visit_one(self, scores, jnp.argmax, obs, blackboard, action, reached, key)


class Parallel(Composite, init=False):
    """Tick every child. Succeeds if all do, fails if any does, and is running otherwise.

    >>> patrol = Parallel(Action(go_to_waypoint), Write(scan_for_gems))
    >>> search = Parallel(scan_left, scan_right, scan_ahead, successes=1)  # one success is enough
    """

    successes: int | None

    def __init__(
        self,
        *children: Node,
        successes: int | None = None,
        label: str | None = None,
    ) -> None:

        super().__init__(*children, label=label)

        self.successes = successes

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        statuses, below = [], []
        for i, child in enumerate(self.children):
            child_key = None if key is None else jax.random.fold_in(key, i)
            child_status, action, blackboard, child_statuses = child.visit(
                obs, blackboard, action, reached, child_key
            )
            statuses.append(child_status)
            below += child_statuses

        needed = len(self.children) if self.successes is None else self.successes
        succeeded = sum(child_status == SUCCESS for child_status in statuses)
        failed = sum(child_status == FAILURE for child_status in statuses)

        # The parallel fails once too many children have failed for enough to succeed
        status = jnp.where(failed > len(self.children) - needed, FAILURE, RUNNING)
        status = jnp.where(succeeded >= needed, SUCCESS, status)

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class Decorator(Node):
    """Base for nodes that wrap one child, changing its result or when it runs.

    >>> class ForceSuccess(Decorator):
    ...     def visit(self, obs, blackboard, action, reached, key):
    ...         visited = self.child.visit(obs, blackboard, action, reached, key)
    ...         _, action, blackboard, below = visited
    ...         status = jnp.asarray(SUCCESS)
    ...         return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]
    """

    child: Node
    label: str | None = dataclasses.field(default=None, kw_only=True)


class Invert(Decorator):
    """Swap the success and failure of a child. Other statuses pass through.

    >>> has_target = Invert(Condition(is_target_collected))
    """

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        status, action, blackboard, statuses = self.child.visit(
            obs, blackboard, action, reached, key
        )
        status = jnp.select([status == SUCCESS, status == FAILURE], [FAILURE, SUCCESS], status)

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *statuses]


class Succeed(Decorator):
    """Report success where a child fails. Other statuses pass through.

    >>> tidy = Sequence(Succeed(Action(pick_up_litter)), Action(go_home))  # go home either way
    """

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        status, action, blackboard, statuses = self.child.visit(
            obs, blackboard, action, reached, key
        )
        status = jnp.where(status == FAILURE, SUCCESS, status)

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *statuses]


class Fail(Decorator):
    """Report failure where a child succeeds. Other statuses pass through.

    >>> behaviour = Selector(Fail(Write(log_position)), Action(go_to_target))  # log, then move on
    """

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        status, action, blackboard, statuses = self.child.visit(
            obs, blackboard, action, reached, key
        )
        status = jnp.where(status == SUCCESS, FAILURE, status)

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *statuses]


def _get(blackboard: PyTree, name: str, node: Node) -> Array:
    """Read the counter a stateful decorator keeps in the blackboard field `name`."""
    try:
        return jnp.asarray(
            blackboard[name] if isinstance(blackboard, dict) else getattr(blackboard, name)
        )
    except (KeyError, AttributeError):
        raise ValueError(
            f"{type(node).__name__} counter {name!r} is not a field of the blackboard. "
            "Add an integer field with that name."
        ) from None


def _set(blackboard: PyTree, name: str, value: Array) -> PyTree:
    """Return the blackboard with the field `name` replaced, for a dict, NamedTuple or dataclass."""
    if isinstance(blackboard, dict):
        return {**blackboard, name: value}
    if hasattr(blackboard, "_replace"):
        return blackboard._replace(**{name: value})
    return dataclasses.replace(blackboard, **{name: value})


class Cooldown(Decorator):
    """Block a child for `steps` ticks after it succeeds, failing while blocked.

    >>> shoot = Cooldown(Action(fire), steps=10, counter="fire_timer")  # counts down every tick
    >>> shoot = Cooldown(Action(fire), steps=10, counter="fire_timer", only_when_reached=True)
    """

    steps: int
    counter: str
    only_when_reached: bool = False

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        remaining = _get(blackboard, self.counter, self)
        ready = remaining <= 0
        status, action, blackboard, below = self.child.visit(
            obs, blackboard, action, reached & ready, key
        )
        status = jnp.where(ready, status, FAILURE)

        # The counter is written even where this node is not reached, so time keeps passing
        counting = reached if self.only_when_reached else True
        waited = jnp.where(counting, jnp.maximum(remaining - 1, 0), remaining)
        started = reached & ready & (status == SUCCESS)
        remaining = jnp.where(started, self.steps, waited).astype(remaining.dtype)
        blackboard = _set(blackboard, self.counter, remaining)

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class Timeout(Decorator):
    """Fail a child that has been running for `steps` ticks in a row.

    >>> approach = Timeout(Action(go_to_target, until=is_at_target), steps=50, counter="timer")
    """

    steps: int
    counter: str

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        elapsed = _get(blackboard, self.counter, self)
        expired = elapsed >= self.steps
        status, action, blackboard, below = self.child.visit(
            obs, blackboard, action, reached & ~expired, key
        )
        status = jnp.where(expired, FAILURE, status)

        # The count restarts whenever the child is not running, including where it is not reached
        running = reached & (status == RUNNING)
        blackboard = _set(
            blackboard, self.counter, jnp.where(running, elapsed + 1, 0).astype(elapsed.dtype)
        )

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class Repeat(Decorator):
    """Run a child until it has succeeded on `times` ticks. Fails if the child fails.

    >>> dig = Repeat(Action(swing_pickaxe), times=3, counter="swings")
    """

    times: int
    counter: str

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        count = _get(blackboard, self.counter, self)
        status, action, blackboard, below = self.child.visit(obs, blackboard, action, reached, key)

        count = count + (reached & (status == SUCCESS))
        finished = count >= self.times
        status = jnp.where(status == FAILURE, FAILURE, jnp.where(finished, SUCCESS, RUNNING))

        # The count starts again once the repeat finishes or fails, and holds where not reached
        restart = reached & (finished | (status == FAILURE))
        blackboard = _set(
            blackboard, self.counter, jnp.where(restart, 0, count).astype(count.dtype)
        )

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]


class Retry(Decorator):
    """Run a child until it has failed on `times` ticks. Succeeds if the child succeeds.

    >>> unlock = Retry(Condition(is_door_open), times=3, counter="attempts")
    """

    times: int
    counter: str

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        count = _get(blackboard, self.counter, self)
        status, action, blackboard, below = self.child.visit(obs, blackboard, action, reached, key)

        count = count + (reached & (status == FAILURE))
        exhausted = count >= self.times
        status = jnp.where(status == SUCCESS, SUCCESS, jnp.where(exhausted, FAILURE, RUNNING))

        # The count starts again once the retry succeeds or gives up, and holds where not reached
        restart = reached & (exhausted | (status == SUCCESS))
        blackboard = _set(
            blackboard, self.counter, jnp.where(restart, 0, count).astype(count.dtype)
        )

        return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]
