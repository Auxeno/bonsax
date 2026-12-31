# Changelog

## 0.1.0

First release.

- **Trees as pytrees.** `Tree.select` returns an action and works directly with `jax.jit` and `jax.vmap`.
- **Plain functions as leaves.** `Condition`, `Action` and `Write` wrap functions of `obs`, which can also take `blackboard`, `action` and `key`.
- **Composites.** `Sequence`, `Selector`, `RandomSelector`, `UtilitySelector` and `Parallel`.
- **Decorators.** `Invert`, `Succeed`, `Fail`, `Cooldown`, `Timeout`, `Repeat` and `Retry`.
- **Optional blackboard.** Carries memory between ticks as any pytree.
- **Custom nodes.** Subclass `Leaf`, `Composite`, `Decorator` or `Node`.
- **Node labels.** `label` names any built-in node when printed or plotted.
- **`print(tree)`.** Shows the tree in color in the terminal.
- **`plot` and `animate`.** Draw a tree, replay one tick, or step through a whole episode. Figures open in the browser or a notebook, and save as HTML. Single trees also save as SVG.
