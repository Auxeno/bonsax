"""Built-in behaviour tree nodes.

Leaves:
    Condition  Succeeds when a function returns true.
    Action     Produces an action from a function.
    Write      Updates memory from a function.

Composites:
    Sequence   Ticks children in order until one does not succeed.
    Selector   Ticks children in order until one does not fail.

Decorators:
    Invert     Swaps the success and failure of its child.

Bases:
    Leaf       Wraps a function.
    Composite  Holds ordered children.
    Decorator  Holds one child.

Every node belongs to one of these three families. Subclass one to write your own.

Leaf functions take `(obs, memory)`, plus `key` if they declare it.
"""

from collections.abc import Callable
import jax
import jax.numpy as jnp

from .tree import FAILURE, SKIPPED, SUCCESS, Node, _call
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
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        passed = _call(self.fn, obs, memory, key)

        return jnp.where(passed, SUCCESS, FAILURE), None, memory


class Action(Leaf):
    """Produce the action `fn(obs, memory)` and succeed.

    >>> def go_to_charger(obs, memory):
    ...     return obs.charger - obs.position
    >>> node = Action(go_to_charger)
    """

    def tick(
        self,
        obs: PyTree,
        memory: PyTree,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        return SUCCESS, _call(self.fn, obs, memory, key), memory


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
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:

        return SUCCESS, None, _call(self.fn, obs, memory, key)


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
