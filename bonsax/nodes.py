"""Built-in behaviour tree nodes.

Leaves:
    Condition  Succeeds when a function returns true.
    Action     Produces an action from a function, optionally running until a condition holds.
    Write      Updates memory from a function.

Composites:
    Sequence   Ticks children in order until one does not succeed.
    Selector   Ticks children in order until one does not fail.
    RandomSelector  Ticks one child sampled from those that do not fail.
    Parallel   Ticks every child.

Decorators:
    Invert     Swaps the success and failure of its child.
    Cooldown   Blocks its child for some ticks after it succeeds.
    Timeout    Fails a child that runs for too long.
    Repeat     Runs its child until it has succeeded a number of times.

Bases:
    Leaf       Wraps a function.
    Composite  Holds ordered children.
    Decorator  Holds one child.

Every node belongs to one of these three families. Subclass one to write your own.

Leaf functions take `(obs, memory)`, plus `key` and `action` if they declare them.
A function that declares `action` receives the action so far, so it can change part of it.
Stateful decorators keep a counter in a memory field the user names.
"""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp

from .tree import FAILURE, RUNNING, SKIPPED, SUCCESS, Node, _call
from .typing import Array, Bool, Int, PRNGKey, PyTree


class Leaf(Node):
    """Base for nodes that wrap a function `fn(obs, memory)`.

    >>> class Probe(Leaf):
    ...     def tick(self, obs, memory):
    ...         return jnp.where(self.fn(obs, memory), SUCCESS, RUNNING), None, memory
    """

    fn: Callable

    def _label(self) -> str:
        return self.fn.__name__


class Condition(Leaf):
    """Succeed when `fn(obs, memory)` is true, fail otherwise.

    >>> def is_battery_low(obs, memory):
    ...     return obs.battery < 0.2
    >>> node = Condition(is_battery_low)
    """

    def tick(
        self,
        obs: PyTree,
        memory: PyTree,
        *,
        key: PRNGKey | None = None,
        action: PyTree = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        passed = _call(self.fn, obs, memory, key, action)

        return jnp.where(passed, SUCCESS, FAILURE), None, memory


class Action(Leaf):
    """Produce the action `fn(obs, memory)` and succeed, or keep running until `until` holds.

    >>> def go_to_charger(obs, memory):
    ...     return obs.charger - obs.position
    >>> node = Action(go_to_charger)
    >>> def fire(obs, memory, action):
    ...     return action._replace(fire=True)  # changes one part of the action so far
    >>> node = Action(fire)
    >>> node = Action(go_to_charger, until=is_battery_full)  # RUNNING while the battery fills
    """

    until: Callable | None = None

    def tick(
        self,
        obs: PyTree,
        memory: PyTree,
        *,
        key: PRNGKey | None = None,
        action: PyTree = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        new_action = _call(self.fn, obs, memory, key, action)
        if self.until is None:
            return SUCCESS, new_action, memory

        finished = _call(self.until, obs, memory, key, action)

        return jnp.where(finished, SUCCESS, RUNNING), new_action, memory


class Write(Leaf):
    """Replace memory with `fn(obs, memory)` and succeed.

    >>> def start_charging(obs, memory):
    ...     return memory._replace(charging=True)
    >>> node = Write(start_charging)
    """

    def tick(
        self,
        obs: PyTree,
        memory: PyTree,
        *,
        key: PRNGKey | None = None,
        action: PyTree = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        return SUCCESS, None, _call(self.fn, obs, memory, key, action)


class Composite(Node):
    """Base for nodes with ordered children, visited in turn while each returns `proceed`.

    >>> class All(Composite, init=False):
    ...     def visit(self, obs, memory, action, reached, key):
    ...         statuses = []
    ...         for child in self.children:
    ...             _, action, memory, below = child.visit(obs, memory, action, reached, key)
    ...             statuses += below
    ...         status = jnp.asarray(SUCCESS)
    ...         return status, action, memory, [jnp.where(reached, status, SKIPPED), *statuses]
    """

    children: tuple[Node, ...]
    proceed = SUCCESS

    def __init__(self, *children: Node) -> None:

        functions = [child for child in children if not isinstance(child, Node)]
        if functions:
            raise TypeError(
                f"{type(self).__name__} children must be nodes, got {functions}. "
                "Wrap functions with Condition, Action or Write."
            )

        self.children = children

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        entered = reached
        status = jnp.asarray(self.proceed)
        statuses = []

        for i, child in enumerate(self.children):
            child_key = None if key is None else jax.random.fold_in(key, i)
            child_status, action, memory, child_statuses = child.visit(
                obs, memory, action, reached, child_key
            )
            # The composite reports the status of the last child it reached
            status = jnp.where(reached, child_status, status)
            reached = reached & (child_status == self.proceed)
            statuses += child_statuses

        return status, action, memory, [jnp.where(entered, status, SKIPPED), *statuses]


class Sequence(Composite, init=False):
    """Tick children in order until one does not succeed. Succeeds if all do.

    >>> recharge = Sequence(Condition(is_battery_low), Action(go_to_charger))
    """

    proceed = SUCCESS


class Selector(Composite, init=False):
    """Tick children in order until one does not fail. Fails if all do.

    >>> behaviour = Selector(recharge, collect_gems, idle)
    """

    proceed = FAILURE


class RandomSelector(Composite, init=False):
    """Tick one child, sampled by `logits` from those that do not fail. Fails if all do.

    >>> explore = RandomSelector(Action(wander), Action(go_to_target), logits=jnp.array([0.0, 2.0]))
    >>> action, memory = Tree(explore, default_action).select(obs, memory, key=key)
    """

    logits: Array | Callable | None

    def __init__(self, *children: Node, logits: Array | Callable | None = None) -> None:

        super().__init__(*children)

        self.logits = logits if logits is None or callable(logits) else jnp.asarray(logits)

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        if key is None:
            raise ValueError("RandomSelector needs a random key. Pass key=... to Tree.select.")
        if not self.children:
            return jnp.asarray(FAILURE), action, memory, [jnp.where(reached, FAILURE, SKIPPED)]

        # A first pass from one shared memory finds which children fail, keeping no results
        keys = [jax.random.fold_in(key, i) for i in range(len(self.children) + 1)]
        tried = [
            child.visit(obs, memory, action, reached, keys[i])
            for i, child in enumerate(self.children)
        ]
        statuses = jnp.stack([visit[0] for visit in tried])
        failed = statuses == FAILURE

        logits = self.logits(obs, memory) if callable(self.logits) else self.logits
        logits = jnp.zeros(len(tried)) if logits is None else logits
        choice = jax.random.categorical(keys[-1], jnp.where(failed, -jnp.inf, logits))
        status = jnp.where(failed.all(), FAILURE, statuses[choice])

        # A second pass reaches only the chosen child, so counters in the others still advance
        below = []
        for i, child in enumerate(self.children):
            chosen = reached & ~failed.all() & (choice == i)
            _, action, memory, child_statuses = child.visit(obs, memory, action, chosen, keys[i])
            # Failed children report the statuses that made them fail
            below += [jnp.where(failed[i], a, b) for a, b in zip(tried[i][3], child_statuses)]

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]


class Parallel(Composite, init=False):
    """Tick every child. Succeeds if all do, fails if any does, and is running otherwise.

    >>> patrol = Parallel(Action(go_to_waypoint), Write(scan_for_gems))
    """

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        statuses, below = [jnp.asarray(SUCCESS)], []
        for i, child in enumerate(self.children):
            child_key = None if key is None else jax.random.fold_in(key, i)
            child_status, action, memory, child_statuses = child.visit(
                obs, memory, action, reached, child_key
            )
            statuses.append(child_status)
            below += child_statuses

        statuses = jnp.stack(statuses)
        status = jnp.where((statuses == SUCCESS).all(), SUCCESS, RUNNING)
        status = jnp.where((statuses == FAILURE).any(), FAILURE, status)

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]


class Decorator(Node):
    """Base for nodes that wrap one child, changing its result or when it runs.

    >>> class ForceSuccess(Decorator):
    ...     def visit(self, obs, memory, action, reached, key):
    ...         _, action, memory, below = self.child.visit(obs, memory, action, reached, key)
    ...         status = jnp.asarray(SUCCESS)
    ...         return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]
    """

    child: Node


class Invert(Decorator):
    """Swap the success and failure of a child. Other statuses pass through.

    >>> has_target = Invert(Condition(is_target_collected))
    """

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        status, action, memory, statuses = self.child.visit(obs, memory, action, reached, key)
        status = jnp.select([status == SUCCESS, status == FAILURE], [FAILURE, SUCCESS], status)

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *statuses]


def _get(memory: PyTree, name: str, node: Node) -> Array:
    """Read the counter a stateful decorator keeps in the memory field `name`."""
    try:
        return jnp.asarray(memory[name] if isinstance(memory, dict) else getattr(memory, name))
    except (KeyError, AttributeError):
        raise ValueError(
            f"{type(node).__name__} counter {name!r} is not a field of memory. "
            "Add an integer field with that name."
        ) from None


def _set(memory: PyTree, name: str, value: Array) -> PyTree:
    """Return memory with the field `name` replaced, for a dict, NamedTuple or dataclass."""
    if isinstance(memory, dict):
        return {**memory, name: value}
    if hasattr(memory, "_replace"):
        return memory._replace(**{name: value})
    return dataclasses.replace(memory, **{name: value})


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
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        remaining = _get(memory, self.counter, self)
        ready = remaining <= 0
        status, action, memory, below = self.child.visit(obs, memory, action, reached & ready, key)
        status = jnp.where(ready, status, FAILURE)

        # The counter is written even where this node is not reached, so time keeps passing
        counting = reached if self.only_when_reached else True
        waited = jnp.where(counting, jnp.maximum(remaining - 1, 0), remaining)
        started = reached & ready & (status == SUCCESS)
        remaining = jnp.where(started, self.steps, waited).astype(remaining.dtype)
        memory = _set(memory, self.counter, remaining)

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]


class Timeout(Decorator):
    """Fail a child that has been running for `steps` ticks in a row.

    >>> approach = Timeout(Action(go_to_target, until=is_at_target), steps=50, counter="timer")
    """

    steps: int
    counter: str

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        elapsed = _get(memory, self.counter, self)
        expired = elapsed >= self.steps
        status, action, memory, below = self.child.visit(
            obs, memory, action, reached & ~expired, key
        )
        status = jnp.where(expired, FAILURE, status)

        # The count restarts whenever the child is not running, including where it is not reached
        running = reached & (status == RUNNING)
        memory = _set(
            memory, self.counter, jnp.where(running, elapsed + 1, 0).astype(elapsed.dtype)
        )

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]


class Repeat(Decorator):
    """Run a child until it has succeeded on `times` ticks. Fails if the child fails.

    >>> dig = Repeat(Action(swing_pickaxe), times=3, counter="swings")
    """

    times: int
    counter: str

    def visit(
        self,
        obs: PyTree,
        memory: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:

        count = _get(memory, self.counter, self)
        status, action, memory, below = self.child.visit(obs, memory, action, reached, key)

        count = count + (reached & (status == SUCCESS))
        finished = count >= self.times
        status = jnp.where(status == FAILURE, FAILURE, jnp.where(finished, SUCCESS, RUNNING))

        # The count starts again once the repeat finishes or fails, and holds where not reached
        restart = reached & (finished | (status == FAILURE))
        memory = _set(memory, self.counter, jnp.where(restart, 0, count).astype(count.dtype))

        return status, action, memory, [jnp.where(reached, status, SKIPPED), *below]
