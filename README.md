<div align="center">

  <h1>Bonsax</h1>

  <h3>A simple library for behaviour trees in JAX.</h3>

[![Python](https://img.shields.io/badge/Python-3.11+-7C3AED.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/bonsax?color=478AF5)](https://pypi.org/project/bonsax/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&color=313131&labelColor=555555)](https://github.com/astral-sh/ruff)

</div>

---

Bonsax is a simple behaviour tree library for JAX. Write small checks and actions as plain
functions, arrange them in a tree, and get an agent that is easy to read and easy to change.
Trees are [pytrees](https://docs.jax.dev/en/latest/pytrees.html) that work directly with
`jax.jit` and `jax.vmap`.

<img src="https://raw.githubusercontent.com/auxeno/bonsax/main/assets/episode.svg" alt="A robot mining gems and delivering them, with its behaviour tree updating at every step">

This robot is about 100 lines, in
[`examples/mining.py`](https://github.com/auxeno/bonsax/blob/main/examples/mining.py).

## Quickstart

```bash
pip install bonsax
```

Build a tree:

```python
import jax.numpy as jnp

from bonsax import Action, Condition, Selector, Sequence, Tree


def is_bag_full(obs):
    return obs["bag"] == 3


def go_to_chest(obs):
    return jnp.sign(obs["to_chest"])


def go_to_gem(obs):
    return jnp.sign(obs["to_gem"])


tree = Tree(
    Selector(
        Sequence(
            Condition(is_bag_full),
            Action(go_to_chest),
            label="deliver",
        ),
        Action(go_to_gem),
    ),
    default_action=jnp.array([0, 0]),
)
print(tree)
```

<img src="https://raw.githubusercontent.com/auxeno/bonsax/main/assets/print.svg" alt="The tree printed in a terminal">

A `Selector` tries its children until one succeeds. A `Sequence` runs its children until one
fails. So this robot delivers when its bag is full, and otherwise looks for gems.

Ask it for an action:

```python
obs = {
    "bag": jnp.array(3),
    "to_gem": jnp.array([2, 1]),
    "to_chest": jnp.array([-2, 2]),
}
action, _ = tree.select(obs)  # [-1, 1], towards the chest
```

Observations and actions can be any pytree.

## Plotting

```python
from bonsax import animate, plot

plot(tree).show()  # the tree
plot(tree, obs).show()  # one decision
animate(tree, [obs]).show()  # an episode, from a list of steps
```

<img src="https://raw.githubusercontent.com/auxeno/bonsax/main/assets/plot.svg" alt="The tree choosing to deliver, with the branch it skipped faded out">

Plots open in the browser, and save as HTML or SVG with `.save("tree.svg")`.

## Batching

Run one tree for thousands of agents:

```python
import jax

batch = jax.tree.map(lambda x: jnp.stack([x] * 4096), obs)
actions, _ = jax.jit(jax.vmap(tree.select))(batch)
```

Every node is computed on every step, so skipped branches still cost compute.

## Memory

A tree remembers things on a blackboard, which can be any dict, `NamedTuple` or dataclass.
`select` returns the updated one, to pass back in on the next step:

```python
from bonsax import Cooldown

dash = Cooldown(Action(go_to_gem), steps=5, counter="timer")
tree = Tree(dash, default_action=jnp.array([0, 0]))

blackboard = {"timer": jnp.array(0)}
action, blackboard = tree.select(obs, blackboard)
```

Functions that need the blackboard take it as a second argument, and `Write` updates it.

## Nodes

| Node              | What it does                                       |
|-------------------|----------------------------------------------------|
| **Leaves**        |                                                    |
| `Condition`       | Checks something                                   |
| `Action`          | Chooses an action, over several steps with `until` |
| `Write`           | Updates the blackboard                             |
| **Composites**    |                                                    |
| `Sequence`        | Runs children until one fails                      |
| `Selector`        | Tries children until one succeeds                  |
| `RandomSelector`  | Picks a child at random                            |
| `UtilitySelector` | Picks the child with the highest score             |
| `Parallel`        | Runs every child                                   |
| **Decorators**    |                                                    |
| `Invert`          | Swaps success and failure                          |
| `Succeed`, `Fail` | Turns failure into success, or success into failure |
| `Cooldown`        | Blocks its child for a while after it succeeds     |
| `Timeout`         | Fails its child if it runs for too long            |
| `Repeat`, `Retry` | Runs its child until it has succeeded, or failed, enough times |

To write your own, subclass `Leaf`, `Composite` or `Decorator`. Their docstrings have examples.

## License

Released under the Apache License 2.0.

## Citation

To cite this repository:

```bibtex
@software{bonsax,
  title = {Bonsax: A simple library for behaviour trees in JAX.},
  author = {Alex Goddard},
  url = {https://github.com/auxeno/bonsax},
  year = {2026}
}
```
