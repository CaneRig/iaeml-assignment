"""Deterministic rollouts and optional recording with the existing renderer."""

import os
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

import jax
import numpy as np
from jax import numpy as jnp

from algorithms.navigation import reference_control
from algorithms.ppo import (
    MODEL, ControlResult, Weights, clearance, control_step, correct_action, start_episode,
)
from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState


class Episode(NamedTuple):
    """Episode totals carried by the compiled rollout loop."""

    done: bool | jax.Array
    goal: bool | jax.Array
    collision: bool | jax.Array
    reward: float | jax.Array
    clearance: float | jax.Array
    steps: int | jax.Array


class EpisodeMetrics(TypedDict):
    """Host-side metrics suitable for writing to JSON."""

    map: int
    phase: float
    goal: bool
    collision: bool
    steps: int
    seconds: float
    reward: float
    min_clearance: float


EvaluateEpisode = Callable[[Weights | None, jax.Array], Episode]
AdvanceEpisode = Callable[[Weights | None, RobotaxiState], ControlResult]


def make_evaluator(
    params: RobotaxiParams, initial: RobotaxiState, route: jax.Array, *, baseline: bool = False,
) -> tuple[EvaluateEpisode, AdvanceEpisode]:
    """Compile a full rollout and an individual decision for replay or recording."""

    @jax.jit
    def advance(weights: Weights | None, state: RobotaxiState) -> ControlResult:
        observation = RobotaxiEnv.get_observation(state, params)
        action, features, _ = reference_control(state, observation, route, params)
        if not baseline:
            action = correct_action(action, MODEL.apply(weights, features)[0])
        return control_step(state, action, params, jax.random.key(0))

    @jax.jit
    def rollout(weights: Weights | None, phase: jax.Array) -> Episode:
        initial_state = start_episode(initial, params, phase)

        def step(carry):
            state, episode = carry
            state, reward, done, goal, collision, minimum = advance(weights, state)
            return state, Episode(
                done, goal, collision, episode.reward + reward,
                jnp.minimum(episode.clearance, minimum), state.time,
            )

        return jax.lax.while_loop(
            lambda carry: ~carry[1].done, step,
            (initial_state, Episode(False, False, False, 0.0, clearance(initial_state), 0)),
        )[1]

    return rollout, advance


def score_results(results: Sequence[EpisodeMetrics]) -> tuple[int, int, int, int]:
    """Rank checkpoints by standard starts, all successes, collisions, then steps."""
    return (
        sum(row["goal"] for row in results if row["phase"] == 0),
        sum(row["goal"] for row in results),
        -sum(row["collision"] for row in results),
        -sum(row["steps"] for row in results),
    )


def evaluate_suite(
    maps: Mapping[int, tuple[RobotaxiParams, RobotaxiState, jax.Array]],
    phases: Sequence[float],
    weights: Weights | None,
    evaluators: Mapping[int, EvaluateEpisode],
) -> list[EpisodeMetrics]:
    """Run each traffic phase on each map and collect JSON-ready results."""
    results: list[EpisodeMetrics] = []
    for map_id, (params, _, _) in maps.items():
        for phase in phases:
            episode = jax.device_get(evaluators[map_id](weights, jnp.float32(phase)))
            results.append({
                "map": map_id,
                "phase": phase,
                "goal": bool(episode.goal),
                "collision": bool(episode.collision),
                "steps": int(episode.steps),
                "seconds": round(int(episode.steps) / params.fps, 3),
                "reward": round(float(episode.reward), 3),
                "min_clearance": round(float(episode.clearance), 4),
            })
    return results


def record(
    path: Path,
    weights: Weights | None,
    map_id: int,
    phase: float,
    params: RobotaxiParams,
    initial: RobotaxiState,
    advance: AdvanceEpisode,
) -> None:
    """Render one deterministic episode offscreen and encode it as an MP4."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg must be available on PATH to record the MP4")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from utils.renderer import PygameFrontend

    class RouteFrontend(PygameFrontend):
        def draw_path(self, path_array, agent_pos_map):
            super().draw_path(path_array, self.route_origin)

        def draw_info(self, screen, info):
            pygame.draw.rect(screen, (23, 27, 35), (4, 4, 210, 76), border_radius=6)
            super().draw_info(screen, info)

    state = start_episode(initial, params, jnp.float32(phase))
    frontend = RouteFrontend(RobotaxiEnv, params, state)
    frontend.route_origin = frontend.rotate_to_map_vmap(state.path_start[None, :])[0]
    width, height = frontend.screen.get_size()
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", "20", "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    observe = jax.jit(lambda state: RobotaxiEnv.get_observation(state, params))
    done = goal = collision = False
    description = "PPO" if weights is not None else "reference"
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            while True:
                frontend.state = jax.device_get(state)
                frontend.obs = jax.device_get(observe(state))
                status = "goal reached" if goal else "collision" if collision else "timeout" if done else "driving"
                frontend.info = {
                    f"Map {map_id} / {description}": status,
                    "time (s)": f"{int(state.time) / params.fps:.2f}",
                    "speed": f"{float(state.speed):.2f}",
                }
                pygame.event.pump()
                frontend.draw()
                frame = pygame.image.tobytes(frontend.screen, "RGB")
                encoder.stdin.write(frame * (20 if done else 1))
                if done:
                    break
                state, _, done, goal, collision, _ = advance(weights, state)
                done, goal, collision = map(bool, (done, goal, collision))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed to record {path}")
    finally:
        pygame.quit()
