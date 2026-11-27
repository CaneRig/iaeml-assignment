# IAEML - Assignment

This repository was specifically designed to practice and implement the concepts covered in IAEML course at Innopolis University. [Vehicular automation](https://en.wikipedia.org/wiki/Vehicular_automation) is a notable challenging domain where these concepts can be applied.

Specifically, in this repository we have a simple 2D environment with an agent, destination and obstacles to avoid. The obstacles can be either static or moving. For simplicity, all objects are modeled as circles with radius $r=1$.

`tasks.py` comes in handy when we want to train something like meta-learning.

`base.py` defines an environment which models core elements required in self-driving cars:

- Perception is modeled as $M$ evenly fanned rays casted from the center of the agent.
- Navigation is solved using a dynamic programming algorithm fully executed on a device.

The environment has the following interface

- `init_params()` prepares `env_params` and `init_state`.
- `reset()` can be used to set `env_state` back to `env_state`.
- `step()` executes one step of the simulation.
- `get_observation()` returns the "point-of-view" of the agent.

Notably, `BaseEnv` is just a struct with functions that operates on `BaseEnvState` and takes `BaseEnvParams` as static arguments. Static arguments are "baked" into a function using `jax.jit()` decorator.

One limitation at the moment is that sampling a new task will always result in recompiling the environment functions since it changes the content of `env_params` and shapes in `env_state`. The latter can be solved by forcing all maps to be of the same shape.

`base.py` does not implement a model of vehicle dynamics.

Install the locked dependencies and run the demo with uv.

```bash
uv sync --locked
uv run --locked src/main.py
```

There are some issues with JAX on OSX. This solves it

```bash
JAX_PLATFORM_NAME=cpu uv run --locked src/main.py
```

The [assignment 1 report](reports/stage_01.md)

## Assignment 2

Train a shared PPO policy on all three maps, or evaluate the included checkpoint.

```bash
uv run --locked src/rl.py train --checkpoint review-output/robotaxi_retrained.npz
uv run --locked src/rl.py evaluate --compare
uv run --locked src/rl.py preview
```

In the Pygame preview, press `1`-`3` to select a map, `Tab` to switch between PPO and manual driving, `R` to restart, and `Space` to pause. Manual mode uses WASD or the arrow keys.

To record the standard start on each map, add `--video-dir reports/res` to the evaluation command. Recording requires FFmpeg on PATH. The [assignment report](reports/stage_02.md) describes the controller, learning setup, and results.

---

Tested with python 3.11, Ubuntu 24.04 adm64 on Oct 20, 2025.
