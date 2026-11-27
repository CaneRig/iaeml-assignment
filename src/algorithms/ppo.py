"""Shared residual actor-critic and batched PPO updates."""

from collections.abc import Callable, Mapping
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple

import equinox as eqx
import jax
import numpy as np
import optax
from flax import linen as nn
from jax import numpy as jnp

from algorithms.navigation import moving_positions, project_to_route, reference_control
from env.base import RADIUS
from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState


CONTROL_REPEAT = 3
FEATURE_COUNT = 43
RESIDUAL_SCALE = jnp.array([0.65, 0.055])
GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_CLIP = 0.2

Weights = Mapping[str, Any]
LossMetrics = tuple[jax.Array, jax.Array, jax.Array]
ControlResult = tuple[
    RobotaxiState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
]


class ActorCritic(nn.Module):
    """Share a feature extractor between the residual policy and value head."""

    @nn.compact
    def __call__(self, features: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return Gaussian means, log standard deviations, and state values."""
        hidden = features
        for _ in range(2):
            hidden = nn.tanh(nn.Dense(64)(hidden))
        mean = nn.Dense(2, kernel_init=nn.initializers.zeros)(hidden)
        value = nn.Dense(1)(hidden)[..., 0]
        log_std = self.param("log_std", nn.initializers.constant(-1.2), (2,))
        return mean, jnp.clip(log_std, -2.5, -0.3), value


MODEL = ActorCritic()
OPTIMIZER = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(2e-4, eps=1e-5))


def log_probability(latent: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    """Evaluate the joint Gaussian log density of the unsquashed corrections."""
    standardized = (latent - mean) * jnp.exp(-log_std)
    return jnp.sum(-0.5 * standardized**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def correct_action(reference_action: jax.Array, latent: jax.Array) -> jax.Array:
    """Add bounded acceleration and steering corrections to the reference action."""
    return reference_action + RESIDUAL_SCALE * jnp.tanh(latent)


def clearance(state: RobotaxiState) -> jax.Array:
    """Return the distance from the car to the nearest obstacle center."""
    obstacles = jnp.concatenate((state.static_obstacles, state.kinematic_obstacles))
    return jnp.min(jnp.linalg.norm(obstacles - state.agent_pos, axis=-1))


def start_episode(
    initial: RobotaxiState, params: RobotaxiParams, phase: jax.Array,
) -> RobotaxiState:
    """Shift traffic by phase seconds while preserving the initial car state."""
    return eqx.tree_at(
        lambda state: state.kinematic_obstacles, initial, moving_positions(initial, params, phase)
    )


def control_step(
    state: RobotaxiState, action: jax.Array, params: RobotaxiParams, key: jax.Array,
) -> ControlResult:
    """Repeat an action until the next decision or the end of the episode.

    Return the state, summed reward, terminal flags (done, goal, collision),
    and minimum clearance over the physics steps.
    """
    def tick(_: jax.Array, carry: ControlResult) -> ControlResult:
        state, reward, done, goal, collision, minimum = carry

        def advance() -> ControlResult:
            _, stepped, step_reward, finished, info = RobotaxiEnv.step(key, state, action, params)
            return (
                stepped, reward + step_reward, finished, info["goal_reached"],
                info["collision"], jnp.minimum(minimum, clearance(stepped)),
            )

        return jax.lax.cond(done, lambda: carry, advance)

    return jax.lax.fori_loop(0, CONTROL_REPEAT, tick, (state, 0.0, False, False, False, jnp.inf))


class Transition(NamedTuple):
    """On-policy samples and predictions needed for the PPO objective."""

    features: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


class Batch(NamedTuple):
    """Transitions with their estimated advantages and value targets."""

    samples: Transition
    advantage: jax.Array
    target_value: jax.Array


def make_collector(
    env_params: RobotaxiParams,
    initial: RobotaxiState,
    route: jax.Array,
    rollout: int,
    num_envs: int,
) -> tuple[
    Callable[[jax.Array], RobotaxiState],
    Callable[[Weights, RobotaxiState, jax.Array], tuple[RobotaxiState, Batch]],
]:
    """Build JIT-compiled initialization and rollout functions for one map."""
    def random_start(key: jax.Array) -> RobotaxiState:
        phase = jax.random.uniform(key, minval=-0.5, maxval=2.5)
        return start_episode(initial, env_params, phase)

    @jax.jit
    def initialize(key: jax.Array) -> RobotaxiState:
        return jax.vmap(random_start)(jax.random.split(key, num_envs))

    def collect_one(
        weights: Weights, state: RobotaxiState, key: jax.Array,
    ) -> tuple[RobotaxiState, Transition]:
        action_key, reset_key = jax.random.split(key)
        observation = RobotaxiEnv.get_observation(state, env_params)
        action, features, arc = reference_control(state, observation, route, env_params)
        mean, log_std, value = MODEL.apply(weights, features)
        latent = mean + jnp.exp(log_std) * jax.random.normal(action_key, mean.shape)
        stepped, _, done, goal, collision, minimum = control_step(
            state, correct_action(action, latent), env_params, key,
        )
        new_arc, _, offset = project_to_route(stepped.agent_pos, route)
        # Reward distance along the drivable centerline and discourage close passes.
        reward = (
            new_arc - arc + 5.0 * goal - 8.0 * collision
            - 0.018 - 0.05 * offset
            - 0.5 * jnp.maximum(RADIUS + 0.25 - minimum, 0)
        )
        state = jax.lax.cond(done, lambda: random_start(reset_key), lambda: stepped)
        return state, Transition(features, latent, log_probability(latent, mean, log_std), value, reward, done)

    def bootstrap(weights: Weights, state: RobotaxiState) -> jax.Array:
        observation = RobotaxiEnv.get_observation(state, env_params)
        _, features, _ = reference_control(state, observation, route, env_params)
        return MODEL.apply(weights, features)[2]

    @jax.jit
    def collect(
        weights: Weights, states: RobotaxiState, key: jax.Array,
    ) -> tuple[RobotaxiState, Batch]:
        def iteration(carry: RobotaxiState, key: jax.Array) -> tuple[RobotaxiState, Transition]:
            return jax.vmap(collect_one, in_axes=(None, 0, 0))(weights, carry, key)

        keys = jax.random.split(key, (rollout, num_envs))
        states, transitions = jax.lax.scan(iteration, states, keys)
        last_value = jax.vmap(bootstrap, in_axes=(None, 0))(weights, states)

        def estimate(
            carry: tuple[jax.Array, jax.Array], transition: Transition,
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            next_advantage, next_value = carry
            # A reset starts a different episode, so its value cannot bootstrap this one.
            continuation = 1 - transition.done.astype(jnp.float32)
            delta = transition.reward + GAMMA * continuation * next_value - transition.value
            advantage = delta + GAMMA * GAE_LAMBDA * continuation * next_advantage
            return (advantage, transition.value), advantage

        _, advantage = jax.lax.scan(
            estimate, (jnp.zeros_like(last_value), last_value), transitions, reverse=True,
        )
        batch = Batch(transitions, advantage, advantage + transitions.value)
        return states, jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), batch)

    return initialize, collect


def loss(weights: Weights, batch: Batch) -> tuple[jax.Array, LossMetrics]:
    """Return the clipped PPO objective and actor, critic, and KL diagnostics."""
    data, advantage, target = batch
    mean, log_std, value = MODEL.apply(weights, data.features)
    # The same squashing transform is used by both policies and cancels in the ratio.
    log_ratio = log_probability(data.latent, mean, log_std) - data.log_prob
    ratio = jnp.exp(log_ratio)
    actor = -jnp.minimum(ratio * advantage, jnp.clip(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * advantage).mean()
    critic = 0.5 * jnp.mean((value - target)**2)
    entropy = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
    return actor + 0.5 * critic - 0.002 * entropy, (actor, critic, (ratio - 1 - log_ratio).mean())


@partial(jax.jit, static_argnames=("epochs", "minibatch_size"))
def update(
    weights: Weights,
    optimizer_state: optax.OptState,
    batch: Batch,
    key: jax.Array,
    *,
    epochs: int,
    minibatch_size: int,
) -> tuple[Weights, optax.OptState, LossMetrics]:
    """Normalize advantages and run shuffled minibatch updates for each epoch."""
    advantage = batch.advantage
    batch = batch._replace(advantage=(advantage - advantage.mean()) / (advantage.std() + 1e-8))
    size = advantage.size

    def epoch(
        carry: tuple[Weights, optax.OptState], key: jax.Array,
    ) -> tuple[tuple[Weights, optax.OptState], LossMetrics]:
        indices = jax.random.permutation(key, size).reshape(-1, minibatch_size)

        def minibatch(
            carry: tuple[Weights, optax.OptState], indices: jax.Array,
        ) -> tuple[tuple[Weights, optax.OptState], LossMetrics]:
            weights, optimizer_state = carry
            data = jax.tree.map(lambda x: x[indices], batch)
            (_, metrics), gradients = jax.value_and_grad(loss, has_aux=True)(weights, data)
            updates, optimizer_state = OPTIMIZER.update(gradients, optimizer_state)
            return (optax.apply_updates(weights, updates), optimizer_state), metrics

        return jax.lax.scan(minibatch, carry, indices)

    (weights, optimizer_state), metrics = jax.lax.scan(
        epoch, (weights, optimizer_state), jax.random.split(key, epochs),
    )
    return weights, optimizer_state, jax.tree.map(jnp.mean, metrics)


def initial_weights(key: jax.Array) -> Weights:
    """Initialize actor-critic variables for the fixed feature vector."""
    return MODEL.init(key, jnp.zeros(FEATURE_COUNT))


def save_checkpoint(path: Path, weights: Weights, update_number: int, seed: int) -> None:
    """Save inference weights and run metadata in a compressed NumPy archive."""
    flat = jax.tree_util.tree_flatten_with_path(weights)[0]
    arrays = {"/".join(part.key for part in key): np.asarray(value) for key, value in flat}
    with BytesIO() as stream:
        np.savez_compressed(stream, update=update_number, seed=seed, **arrays)
        payload = stream.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def load_checkpoint(path: Path) -> tuple[Weights, dict[str, int]]:
    """Restore weights after validating shapes and finiteness against the model."""
    with np.load(path, allow_pickle=False) as archive:
        template = initial_weights(jax.random.key(0))

        def load(key, value):
            name = "/".join(part.key for part in key)
            result = archive[name]
            if result.shape != value.shape or not np.isfinite(result).all():
                raise ValueError(f"Invalid checkpoint tensor {name}")
            return jnp.asarray(result, dtype=value.dtype)

        weights = jax.tree_util.tree_map_with_path(load, template)
        return weights, {"update": int(archive["update"]), "seed": int(archive["seed"])}
