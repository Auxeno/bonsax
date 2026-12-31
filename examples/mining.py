"""A robot mines gems in a small gridworld: `python examples/mining.py`.

It carries three gems at a time, and drops them off at a chest.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from bonsax import Action, Condition, Selector, Sequence, Tree, animate

WIDTH, HEIGHT, BAG_SIZE = 6, 5, 3
CHEST = jnp.array([0, 2])
GEMS = jnp.array([[2, 0], [4, 1], [5, 0], [2, 4], [4, 4], [5, 3]])
MINE = jnp.array([0, 0])


class State(NamedTuple):
    robot: jax.Array
    gems_left: jax.Array  # one flag per gem
    bag: jax.Array
    delivered: jax.Array


class Obs(NamedTuple):
    bag: jax.Array  # gems carried, up to 3
    to_gem: jax.Array  # steps to the nearest gem, as (x, y)
    to_chest: jax.Array


def reset() -> State:
    """Start at the chest with an empty bag."""
    return State(CHEST, jnp.ones(len(GEMS), dtype=bool), jnp.array(0), jnp.array(0))


def observe(state: State) -> Obs:
    """What the robot sees: its bag, and the way to the nearest gem and to the chest."""
    distances = jnp.abs(GEMS - state.robot).max(axis=1)
    nearest = jnp.argmin(jnp.where(state.gems_left, distances, 1000))
    return Obs(state.bag, GEMS[nearest] - state.robot, CHEST - state.robot)


def step(state: State, action: jax.Array) -> State:
    """Move to a neighbouring tile or mine the gem underfoot, then empty the bag if at the chest."""
    mined = state.gems_left & (GEMS == state.robot).all(axis=1) & (action == MINE).all()
    robot = jnp.clip(state.robot + action, 0, jnp.array([WIDTH - 1, HEIGHT - 1]))
    bag = state.bag + mined.sum()
    dropped = jnp.where((robot == CHEST).all(), bag, 0)
    return State(robot, state.gems_left & ~mined, bag - dropped, state.delivered + dropped)


def is_bag_full(obs):
    return obs.bag == BAG_SIZE


def is_on_gem(obs):
    return (obs.to_gem == 0).all()


def go_to_chest(obs):
    return jnp.sign(obs.to_chest)


def go_to_gem(obs):
    return jnp.sign(obs.to_gem)


def mine(obs):
    return MINE


tree = Tree(
    Selector(
        Sequence(
            Condition(is_bag_full),
            Action(go_to_chest),
            label="deliver",
        ),
        Sequence(
            Condition(is_on_gem),
            Action(mine),
            label="collect",
        ),
        Action(go_to_gem),
    ),
    default_action=MINE,
)


if __name__ == "__main__":
    state, observations = reset(), []
    while state.delivered < len(GEMS):
        obs = observe(state)
        observations.append(obs)
        action, _ = tree.select(obs)
        state = step(state, action)

    print(tree)
    animate(tree, observations).show()
