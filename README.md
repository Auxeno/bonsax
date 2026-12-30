<div align="center">

  <h1>Bonsax</h1>

  <h3>A simple library for behaviour trees in JAX.</h3>

[![Python](https://img.shields.io/badge/Python-3.11+-7C3AED.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/bonsax?color=478AF5)](https://pypi.org/project/bonsax/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&color=313131&labelColor=555555)](https://github.com/astral-sh/ruff)

</div>

---

A behaviour tree picks an action by working through a tree of simple checks and
behaviours. Bonsax builds them from plain functions, and every tree is a
[pytree](https://docs.jax.dev/en/latest/pytrees.html) that works directly with native
JAX transforms, so one tree can control thousands of agents at once.

```bash
pip install bonsax
```

## Your first tree

Take a robot that heads for a target, but goes to its charger when the battery is low.
Each check and behaviour is a function of an observation and a blackboard, which is the
tree's memory. This tree doesn't need any memory yet.

```python
from typing import NamedTuple

import jax
import jax.numpy as jnp

from bonsax import Action, Condition, Selector, Sequence, Tree, Write, animate, plot


class Obs(NamedTuple):
    battery: jax.Array
    to_charger: jax.Array
    to_target: jax.Array


def is_battery_low(obs, blackboard):
    return obs.battery < 0.2


def go_to_charger(obs, blackboard):
    return obs.to_charger


def go_to_target(obs, blackboard):
    return obs.to_target


tree = Tree(
    Selector(
        Sequence(
            Condition(is_battery_low),
            Action(go_to_charger),
        ),
        Action(go_to_target),
    ),
    default_action=jnp.zeros(2),
)
```

Call `select` to get an action, and `plot` to see how it was chosen:

```python
obs = Obs(
    battery=jnp.array(0.6),
    to_charger=jnp.array([-1.0, 0.0]),
    to_target=jnp.array([1.0, 0.0]),
)

action, _ = tree.select(obs, None)  # [1. 0.], towards the target
plot(tree, obs, None).show()
```

<img src="https://raw.githubusercontent.com/auxeno/bonsax/main/assets/tree.svg" alt="The robot's tree, with the battery check failing and go_to_target succeeding">

A `Sequence` runs its children in order until one doesn't succeed. A `Selector` runs them
until one doesn't fail. Here the battery is fine, so the check fails, the rest of its
sequence is skipped, and the selector falls through to `go_to_target`. A third status,
running, is drawn as an hourglass and means a node needs more ticks to finish.

## Adding memory

This robot has a flaw: it leaves the charger as soon as its battery is back above 20%.
To charge fully, it has to remember that it is charging. That goes on the blackboard,
which `Write` updates. This version also gives part of the tree a `label`:

```python
class Blackboard(NamedTuple):
    charging: jax.Array


def update_charging(obs, blackboard):
    # Start when low, and carry on until full
    is_low = obs.battery < 0.2
    is_full = obs.battery >= 1.0
    return Blackboard(charging=is_low | (blackboard.charging & ~is_full))


def is_charging(obs, blackboard):
    return blackboard.charging


tree = Tree(
    Sequence(
        Write(update_charging),
        Selector(
            Sequence(
                Condition(is_charging),
                Action(go_to_charger),
                label="recharge",
            ),
            Action(go_to_target),
        ),
    ),
    default_action=jnp.zeros(2),
)

blackboard = Blackboard(charging=jnp.array(False))
action, blackboard = tree.select(obs, blackboard)
```

`select` returns the new blackboard, to pass back in on the next tick. Over an episode, the
robot now runs its battery down, charges until full, and sets off again:

<img src="https://raw.githubusercontent.com/auxeno/bonsax/main/assets/episode.svg" alt="The robot's tree over an episode, switching to go_to_charger when the battery is low and back when it is full">

Any node can take a `label`, which replaces its name in plots. Plots grow to the right, or
downwards with `direction="vertical"`.

To step through an episode of your own, pass `animate` a list of observations and
blackboards. It opens an interactive replay in the browser, where hovering over a node says what it does.

```python
animate(tree, [obs], [blackboard]).show()
```

## Scaling up

`select` is a pure function, so it can be compiled and batched like any other. This picks
actions for 4,096 robots at once:

```python
robots = Obs(
    battery=jnp.linspace(0.0, 1.0, 4096),
    to_charger=jnp.tile(obs.to_charger, (4096, 1)),
    to_target=jnp.tile(obs.to_target, (4096, 1)),
)
blackboards = Blackboard(charging=jnp.zeros(4096, dtype=bool))

select = jax.jit(jax.vmap(tree.select))
actions, blackboards = select(robots, blackboards)
```

Every node is computed on every tick, and results are kept only where a node was reached.
Skipped branches therefore still cost compute.

## Nodes

| Kind       | Node              | Behaviour                                                 |
|------------|-------------------|-----------------------------------------------------------|
| Leaves     | `Condition`       | Succeeds when a function returns true                     |
|            | `Action`          | Produces an action, optionally running until a condition holds |
|            | `Write`           | Updates the blackboard                                    |
| Composites | `Sequence`        | Runs children in order until one doesn't succeed          |
|            | `Selector`        | Runs children in order until one doesn't fail             |
|            | `RandomSelector`  | Runs one child, sampled from those that don't fail        |
|            | `UtilitySelector` | Runs the highest scoring child that doesn't fail          |
|            | `Parallel`        | Runs every child                                          |
| Decorators | `Invert`          | Swaps its child's success and failure                     |
|            | `Succeed`         | Turns its child's failure into success                    |
|            | `Fail`            | Turns its child's success into failure                    |
|            | `Cooldown`        | Blocks its child for some ticks after it succeeds         |
|            | `Timeout`         | Fails a child that runs for too long                      |
|            | `Repeat`          | Runs its child until it has succeeded a number of times   |
|            | `Retry`           | Runs its child until it has failed a number of times      |

To write your own, subclass `Leaf`, `Composite` or `Decorator`. Each has an example in its
docstring.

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
