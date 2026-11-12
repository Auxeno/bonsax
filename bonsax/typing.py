"""Array and pytree annotations for signatures."""

from typing import (
    Annotated as Bool,
    Annotated as Float,
    Annotated as Int,
    Any,
    TypeAlias,
)

from jax import Array

__all__ = [
    "Array",
    "Bool",
    "Float",
    "Int",
    "PRNGKey",
    "PyTree",
]

PRNGKey: TypeAlias = Array
PyTree: TypeAlias = Any
