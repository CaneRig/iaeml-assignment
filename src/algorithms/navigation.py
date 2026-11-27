"""Plan a drivable reference path and track it through moving traffic."""

from dataclasses import replace
from heapq import heappop, heappush
from itertools import count
from math import cos, hypot, pi, sin, tan
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
from jax import numpy as jnp

from env.base import RADIUS
from env.robotaxi import RobotaxiEnv, RobotaxiObservation, RobotaxiParams, RobotaxiState
from env.robotaxi_config import RobotaxiConfig


def make_route(
    state: RobotaxiState, config: RobotaxiConfig, map_shape: tuple[int, int],
) -> jax.Array:
    """Search over pose with constant-curvature moves and return (x, y, arc length) rows."""
    obstacles = np.asarray(state.static_obstacles)
    resolution = 0.10
    height, width = map_shape
    x, y = np.meshgrid(np.arange(0, width, resolution), np.arange(0, height, resolution))
    distance = np.sqrt(
        ((x[..., None] - obstacles[:, 0]) ** 2 + (y[..., None] - obstacles[:, 1]) ** 2).min(axis=-1)
    )
    radius = RADIUS + 0.09
    goal_x, goal_y = map(float, state.goal_pos)
    start = (*map(float, state.agent_pos), float(state.heading))
    max_curvature = tan(config.max_steering) / config.wheelbase
    curvatures = [max_curvature * fraction for fraction in (0, -0.5, 0.5, -1, 1)]
    length = 0.45
    # The samples approximate the same forward-only bicycle motion as the simulator.
    primitives = [
        [
            (s, 0.0, 0.0) if curvature == 0 else
            (sin(s * curvature) / curvature, (1 - cos(s * curvature)) / curvature, s * curvature)
            for s in (length / 3, length * 2 / 3, length)
        ]
        for curvature in curvatures
    ]

    def cell(pose: tuple[float, float, float]) -> tuple[int, int, int]:
        px, py, heading = pose
        return round(px / 0.15), round(py / 0.15), round(heading * 36 / pi) % 72

    order = count()
    # Each node retains the actual continuous pose and the samples used to reach it.
    nodes = [(start, None, ())]
    frontier = [(hypot(start[0] - goal_x, start[1] - goal_y), next(order), 0.0, 0)]
    best = {cell(start): 0.0}

    while frontier:
        _, _, cost, node_id = heappop(frontier)
        pose, parent, samples = nodes[node_id]
        if cost > best[cell(pose)]:
            continue
        px, py, heading = pose
        if hypot(px - goal_x, py - goal_y) <= 0.7:
            pieces = []
            while parent is not None:
                pieces.append(samples)
                _, parent, samples = nodes[parent]
            route = np.asarray([start[:2], *(point for piece in reversed(pieces) for point in piece)])
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
            return jnp.asarray(np.column_stack((route, arc)), dtype=jnp.float32)

        c, s = cos(heading), sin(heading)
        for curvature, primitive in zip(curvatures, primitives):
            points = tuple((px + c * dx - s * dy, py + s * dx + c * dy) for dx, dy, _ in primitive)
            grid = [(round(y / resolution), round(x / resolution)) for x, y in points]
            if any(not (0 <= iy < distance.shape[0] and 0 <= ix < distance.shape[1])
                   or distance[iy, ix] < radius for iy, ix in grid):
                continue
            clearance = min(distance[iy, ix] for iy, ix in grid)
            point = (*points[-1], heading + primitive[-1][2])
            score = cost + length * (1 + 0.10 * abs(curvature) / max_curvature + 0.12 / clearance)
            key = cell(point)
            if score >= best.get(key, float("inf")):
                continue
            best[key] = score
            nodes.append((point, node_id, points))
            estimate = score + 1.6 * hypot(point[0] - goal_x, point[1] - goal_y)
            heappush(frontier, (estimate, next(order), score, len(nodes) - 1))

    raise RuntimeError("No drivable route found for this map")


def project_to_route(
    position: jax.Array, route: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the nearest projection's arc length, segment index, and lateral distance."""
    starts = route[:-1, :2]
    segments = route[1:, :2] - starts
    lengths = jnp.diff(route[:, 2])
    offsets = position - starts
    fractions = jnp.clip(jnp.sum(offsets * segments, axis=-1) / lengths**2, 0, 1)
    deltas = offsets - fractions[:, None] * segments
    idx = jnp.argmin(jnp.sum(deltas**2, axis=-1))
    return route[idx, 2] + fractions[idx] * lengths[idx], idx, jnp.linalg.norm(deltas[idx])


def route_points(arc: jax.Array, route: jax.Array) -> jax.Array:
    """Interpolate positions at scalar or batched distances along the route."""
    return jnp.stack(
        (jnp.interp(arc, route[:, 2], route[:, 0]), jnp.interp(arc, route[:, 2], route[:, 1])),
        axis=-1,
    )


def moving_positions(
    state: RobotaxiState, params: RobotaxiParams, elapsed: jax.Array,
) -> jax.Array:
    """Predict obstacle centers using the simulator's periodic map boundaries."""
    limits = jnp.asarray(params.map_height_width[::-1])
    return (
        state.kinematic_obstacles + elapsed[..., None, None] * state.kinematic_obst_velocities
    ) % limits


def reference_control(
    state: RobotaxiState,
    observation: RobotaxiObservation,
    route: jax.Array,
    params: RobotaxiParams,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the reference action, policy features, and current route progress."""
    config = params.config
    arc, idx, distance = project_to_route(state.agent_pos, route)
    target = route_points(arc + 0.65 + 0.18 * state.speed, route)
    delta = target - state.agent_pos
    local_y = state.agent_forward_dir[0] * delta[1] - state.agent_forward_dir[1] * delta[0]
    steering = jnp.arctan2(2 * config.wheelbase * local_y, jnp.maximum(jnp.dot(delta, delta), 1e-4))
    steering = jnp.clip(steering, -config.max_steering, config.max_steering)

    # Simulate speed changes with the same drag term as the environment. Evaluate
    # potential traffic crossings for each candidate speed along the reference.
    interval = 0.15
    horizon = jnp.arange(1, 29) * interval
    # Include plans that drive to an intermediate waiting point and brake,
    # plus plans that wait for a gap before accelerating.
    cruise = jnp.repeat(jnp.array([2.9, 2.4, 1.8, 1.2, 0.6]), 7)
    brake_after = jnp.tile(jnp.array([0.30, 0.60, 0.90, 1.35, 1.95, 2.55, jnp.inf]), 5)
    targets = jnp.where(horizon[:, None] <= brake_after, cruise, 0)
    waits = jnp.where(horizon[:, None] > jnp.array([0.45, 0.90, 1.35, 1.80, jnp.inf]), 2.9, 0)
    targets = jnp.minimum(jnp.concatenate((targets, waits), axis=1), config.max_speed)

    def advance_speed(
        carry: tuple[jax.Array, jax.Array], target_speed: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        speed, traveled = carry
        acceleration = jnp.clip(config.drag * speed + 3.0 * (target_speed - speed),
                                -config.max_braking, config.max_acceleration)
        new_speed = jnp.clip(speed + (acceleration - config.drag * speed) * interval,
                             0, config.max_speed)
        traveled += (speed + new_speed) * (interval / 2)
        return (new_speed, traveled), (new_speed, traveled)

    _, (speeds, traveled) = jax.lax.scan(
        advance_speed, (jnp.full_like(targets[0], state.speed), jnp.zeros_like(targets[0])), targets,
    )
    predicted = route_points(arc + traveled.T, route)
    # Retain the current tracking error at near times to avoid optimistic forecasts.
    error = state.agent_pos - route_points(arc, route)
    predicted += jnp.maximum(1 - horizon / 1.0, 0)[None, :, None] * error
    moving = moving_positions(state, params, horizon)
    separations = jnp.linalg.norm(predicted[:, :, None, :] - moving[None], axis=-1)
    clearance = jnp.min(separations, axis=(1, 2), initial=jnp.inf)
    # Waiting is safe only outside the swept lanes, even when traffic is
    # currently far away. Otherwise the car can stop in an upcoming crossing.
    velocities = state.kinematic_obst_velocities
    moving_lanes = jnp.linalg.norm(velocities, axis=-1) > 0
    lane_axes = velocities / jnp.maximum(jnp.linalg.norm(velocities, axis=-1, keepdims=True), 1e-6)
    lane_offsets = predicted[:, :, None, :] - state.kinematic_obstacles
    lane_distance = jnp.abs(
        lane_offsets[..., 0] * lane_axes[:, 1] - lane_offsets[..., 1] * lane_axes[:, 0]
    )
    stops_in_lane = jnp.any(
        (lane_distance < RADIUS + 0.20) & moving_lanes & (speeds.T[:, :, None] < 0.45),
        axis=(1, 2),
    )
    safe = (clearance >= RADIUS + 0.20) & ~stops_in_lane
    distance_score = jnp.minimum(traveled, route[-1, 2] - arc)
    progress = distance_score[-1] + 0.15 * distance_score.mean(axis=0)
    candidate = jnp.argmax(jnp.where(safe, 20 + progress, clearance - 0.30 * stops_in_lane))
    target_speed = targets[0, candidate]
    acceleration = config.drag * state.speed + 3.0 * (target_speed - state.speed)
    action = jnp.stack((acceleration, steering))
    route_direction = route[idx + 1, :2] - route[idx, :2]
    angle = jnp.arctan2(route_direction[1], route_direction[0]) - state.heading
    features = jnp.concatenate((
        observation.as_vector(),
        jnp.stack((distance, jnp.sin(angle), jnp.cos(angle), local_y,
                   steering / config.max_steering, target_speed / config.max_speed,
                   jnp.minimum(clearance[candidate], 5) / 5)),
    ))
    return action, features, arc


def init_map(map_id: int) -> tuple[RobotaxiParams, RobotaxiState, jax.Array]:
    """Initialize one RL map with its fixed, drivable reference route."""
    key = jax.random.PRNGKey(0)
    config_path = Path(__file__).resolve().parents[2] / "configs" / "robotaxi_rl.yaml"
    params, state = RobotaxiEnv.init_params(
        key, map_id, max_steps=2400, path_length=100, num_ray_sensors=32,
        config_path=config_path, replan=False,
    )
    route = make_route(state, params.config, params.map_height_width)
    waypoints = route[1:, :2]
    params = replace(params, path_array_shape_dtype=(waypoints.shape, waypoints.dtype))
    state = eqx.tree_at(lambda current: current.path_array, state, waypoints)
    return params, state, route
