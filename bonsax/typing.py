"""Array and pytree annotations for signatures."""

from typing import (
    Annotated as Bool,
    Annotated as Float,
    Annotated as Int,
    Annotated as Int8,
    Annotated as Shaped,
    Any,
    TypeAlias,
)

from jax import Array

__all__ = [
    "Array",
    "Bool",
    "Float",
    "Int",
    "Int8",
    "PRNGKey",
    "PyTree",
    "Shaped",
]

PRNGKey: TypeAlias = Array
PyTree: TypeAlias = Any
