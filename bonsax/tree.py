"""Behaviour tree machinery.

Classes:
    Node   Base class for nodes. Subclasses implement `tick`, or override `visit`.
    Tree   Wraps a root node and selects an action from it.

Statuses are the integers `SUCCESS`, `FAILURE`, `RUNNING` and `SKIPPED`.
`Tree.select` visits every node. A node's results are kept only where it was reached.
"""

import dataclasses
import functools
import inspect
from collections.abc import Callable, Iterable
from typing import Any, dataclass_transform

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from .typing import Array, Bool, Int, PRNGKey, PyTree

FAILURE, SUCCESS, RUNNING, SKIPPED = 0, 1, 2, 3


def _unwrap(fn: Callable) -> Callable:
    """Return the function inside any `functools.partial`."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def _name(fn: Callable) -> str:
    """Name of a function, seeing through `functools.partial`, or the type of a callable object."""
    fn = _unwrap(fn)
    return getattr(fn, "__name__", type(fn).__name__)


def _call(
    fn: Callable,
    obs: PyTree,
    blackboard: PyTree,
    action: PyTree = None,
    key: PRNGKey | None = None,
) -> PyTree:
    """Call `fn(obs)`, passing the blackboard, `action` and `key` only if it takes them."""
    parameters = inspect.signature(fn).parameters
    declared = {}
    if "action" in parameters:
        declared["action"] = action
    if "key" in parameters:
        if key is None and parameters["key"].default is inspect.Parameter.empty:
            raise ValueError(f"{_name(fn)} needs a random key. Pass key=... to Tree.select.")
        declared["key"] = key

    # A second parameter with a default, like `radius=2`, is kept unless it is named `blackboard`
    kinds = inspect.Parameter
    others = [p for name, p in parameters.items() if name not in declared]
    positional = [
        p for p in others if p.kind in (kinds.POSITIONAL_ONLY, kinds.POSITIONAL_OR_KEYWORD)
    ]
    second = positional[1] if len(positional) > 1 else None
    wanted = second is not None and (second.default is kinds.empty or second.name == "blackboard")
    if wanted or any(p.kind is kinds.VAR_POSITIONAL for p in others):
        return fn(obs, blackboard, **declared)

    return fn(obs, **declared)


def _is_dynamic(value: Any) -> bool:
    """Whether a field value holds arrays or nodes, as opposed to static metadata."""
    if isinstance(value, (tuple, list)):
        return any(_is_dynamic(item) for item in value)
    if isinstance(value, dict):
        return any(_is_dynamic(item) for item in value.values())
    return isinstance(value, (Array, np.ndarray, Node))


def _register_node_as_pytree(cls: type) -> None:
    """Register a Node subclass as a JAX pytree."""
    field_names = tuple(field.name for field in dataclasses.fields(cls))

    def flatten_with_keys(node: Any) -> tuple[list[tuple[Any, Any]], tuple]:
        dynamic = tuple(name for name in field_names if _is_dynamic(getattr(node, name)))
        static = tuple((name, getattr(node, name)) for name in field_names if name not in dynamic)
        children = [(jtu.GetAttrKey(name), getattr(node, name)) for name in dynamic]
        return children, (dynamic, static)

    def unflatten(aux: tuple, children: Iterable[Any]) -> Any:
        dynamic, static = aux
        node = object.__new__(cls)
        for name, value in (*zip(dynamic, children), *static):
            object.__setattr__(node, name, value)
        object.__setattr__(node, "_frozen", True)
        return node

    jtu.register_pytree_with_keys(cls, flatten_with_keys, unflatten)


@dataclass_transform(field_specifiers=(dataclasses.field,))
class Node:
    """Base class for behaviour tree nodes.

    Notes
    -----
    Subclasses are auto-converted to dataclasses and registered as JAX pytrees.
    Instances are immutable after `__init__`.
    Fields holding arrays or nodes are pytree children. Other fields are static metadata.

    Examples
    --------
    >>> class Approach(Node):
    ...     gain: Array
    ...
    ...     def tick(self, obs, blackboard):
    ...         return SUCCESS, self.gain * (obs.target - obs.position), blackboard
    """

    def tick(
        self,
        obs: PyTree,
        blackboard: PyTree,
    ) -> tuple[Int[Array, ""] | int, PyTree | None, PyTree]:
        """Return `status, action, blackboard`. Use `None` for the action to leave it unchanged."""
        raise NotImplementedError(f"{type(self).__name__} must implement tick")

    def visit(
        self,
        obs: PyTree,
        blackboard: PyTree,
        action: PyTree,
        reached: Bool[Array, ""] | bool,
        key: PRNGKey | None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree, list[Int[Array, ""]]]:
        """Tick this node, keeping its results only where `reached`, and list statuses.

        >>> class ForceSuccess(Node):
        ...     child: Node
        ...
        ...     def visit(self, obs, blackboard, action, reached, key):
        ...         visited = self.child.visit(obs, blackboard, action, reached, key)
        ...         _, action, blackboard, below = visited
        ...         status = jnp.asarray(SUCCESS)
        ...         return status, action, blackboard, [jnp.where(reached, status, SKIPPED), *below]
        """
        status, new_action, new_blackboard = _call(self.tick, obs, blackboard, action, key)
        new_action = action if new_action is None else new_action

        def keep(new: Array, old: Array) -> Array:
            if jnp.shape(new) != jnp.shape(old):
                raise ValueError(
                    f"{self._name()} returned shape {jnp.shape(new)} where {jnp.shape(old)} was "
                    "expected. Match the shapes of default_action and the incoming blackboard."
                )
            return jnp.where(reached, new, old)

        action, blackboard = jax.tree.map(keep, (new_action, new_blackboard), (action, blackboard))
        return jnp.asarray(status), action, blackboard, [jnp.where(reached, status, SKIPPED)]

    def _name(self) -> str:
        """Short name for error messages and display."""
        return type(self).__name__

    def __repr__(self) -> str:
        from .display import render

        return render(self)

    def __init_subclass__(cls, init: bool = True, **kwargs: Any) -> None:
        """Automatically convert subclasses into dataclasses and register them as pytrees."""
        super().__init_subclass__(**kwargs)

        # Pass init=False to inherit a hand-written constructor instead of generating one
        dataclasses.dataclass(init=init, repr=False, eq=False)(cls)
        _register_node_as_pytree(cls)

        # Intercept the constructor to inject post-initialization freezing
        original_constructor = cls.__init__
        allowed = {field.name for field in dataclasses.fields(cls)}  # type: ignore[arg-type]

        @functools.wraps(original_constructor)
        def _constructor_with_freeze(self: Any, *args: Any, **kwargs: Any) -> None:
            """Run the constructor unfrozen, then freeze."""

            # Nested super().__init__() calls run plainly; the outermost call freezes
            if type(self) is not cls:
                original_constructor(self, *args, **kwargs)
                return
            original_constructor(self, *args, **kwargs)
            # Unannotated attributes would silently vanish on the first unflatten
            undeclared = vars(self).keys() - allowed
            if undeclared:
                raise AttributeError(f"Unannotated field(s) {sorted(undeclared)} in __init__")
            object.__setattr__(self, "_frozen", True)

        cls.__init__ = _constructor_with_freeze

    def __setattr__(self, name: str, value: Any) -> None:
        """Allow attribute assignment only during initialization."""
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"Cannot set attribute '{name}', {type(self).__name__} is frozen after __init__"
            )
        object.__setattr__(self, name, value)


@jtu.register_dataclass
@dataclasses.dataclass(frozen=True, repr=False, eq=False)
class Tree:
    """A behaviour tree: a root node and the action returned when no action node is reached.

    >>> tree = Tree(
    ...     Selector(
    ...         Sequence(Condition(is_charging), Action(go_to_charger)),
    ...         Action(go_to_target),
    ...     ),
    ...     default_action=jnp.zeros(2),
    ... )
    >>> action, blackboard = tree.select(obs, blackboard)
    >>> action, blackboard = jax.vmap(tree.select)(obs, blackboard)  # batched
    """

    root: Node
    default_action: PyTree

    def select(
        self,
        obs: PyTree,
        blackboard: PyTree = None,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[PyTree, PyTree]:
        """Select an action and update the blackboard. `key` is needed only by stochastic nodes.

        >>> action, _ = tree.select(obs)
        >>> action, blackboard = tree.select(obs, blackboard)  # for a tree with memory
        """
        _, action, blackboard = self.tick(obs, blackboard, key=key)
        return action, blackboard

    def tick(
        self,
        obs: PyTree,
        blackboard: PyTree = None,
        *,
        key: PRNGKey | None = None,
    ) -> tuple[Int[Array, ""], PyTree, PyTree]:
        """Select as `select` does, also returning the root's status.

        >>> status, action, blackboard = tree.tick(obs, blackboard)
        """
        status, action, blackboard, _ = self.root.visit(
            obs, blackboard, self.default_action, True, key
        )
        return status, action, blackboard

    def __repr__(self) -> str:
        from .display import render

        return render(self)
