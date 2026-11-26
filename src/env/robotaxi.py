"""JAX robotaxi environment with kinematic bicycle dynamics."""

from dataclasses import fields
from functools import partial
from math import pi
from pathlib import Path

import chex
import equinox
import jax
from jax import numpy as jnp

from env.base import (
    FOV,
    FPS,
    NUM_RAY_SENSORS,
    BaseEnv,
    BaseEnvObservation,
    BaseEnvParams,
    BaseEnvState,
)


from env.robotaxi_config import DEFAULT_CONFIG_PATH, RobotaxiConfig, load_robotaxi_config


class RobotaxiParams(BaseEnvParams):
    config: RobotaxiConfig


class RobotaxiState(BaseEnvState):
    """Map state with additional vehicle state variables."""

    heading: chex.Scalar  # Heading in radians.
    speed: chex.Scalar


class RobotaxiObservation(BaseEnvObservation):
    """Observation with fields for the renderer and features for the policy."""

    speed: chex.Scalar
    normalized_speed: chex.Scalar
    heading_error: chex.Scalar
    ray_distances: chex.Array

    def as_vector(self) -> chex.Array:
        vehicle_features = jnp.stack(
            (
                self.normalized_speed,
                self.distance_to_path,
                jnp.sin(self.heading_error),
                jnp.cos(self.heading_error),
            ),
            axis=-1,
        )
        return jnp.concatenate((vehicle_features, self.ray_distances), axis=-1)


class RobotaxiEnv(BaseEnv):
    """Environment with actions [longitudinal acceleration, steering angle in radians]."""

    @staticmethod
    def init_params(
        key: chex.PRNGKey,
        map_id: int,
        max_steps: int,
        path_length: int,
        discretization_scale: int = 1,
        perception_radius: float = 5.0,
        num_ray_sensors: int = NUM_RAY_SENSORS,
        fov: float = FOV,
        fps: int = FPS,
        *,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> tuple[RobotaxiParams, RobotaxiState]:
        config = load_robotaxi_config(config_path)
        base_params, state = BaseEnv.init_params(
            key=key,
            map_id=map_id,
            max_steps=max_steps,
            path_length=path_length,
            discretization_scale=discretization_scale,
            perception_radius=perception_radius,
            num_ray_sensors=num_ray_sensors,
            fov=fov,
            fps=fps,
        )
        env_params = RobotaxiParams(
            **{field.name: getattr(base_params, field.name) for field in fields(BaseEnvParams)},
            config=config,
        )
        forward_x, forward_y = state.agent_forward_dir
        return env_params, RobotaxiState(
            time=state.time,
            goal_pos=state.goal_pos,
            agent_pos=state.agent_pos,
            agent_forward_dir=state.agent_forward_dir,
            static_obstacles=state.static_obstacles,
            kinematic_obstacles=state.kinematic_obstacles,
            kinematic_obst_velocities=state.kinematic_obst_velocities,
            path_array=state.path_array,
            heading=jnp.arctan2(forward_y, forward_x),
            speed=jnp.zeros((), dtype=state.agent_pos.dtype),
        )

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey, env_params: RobotaxiParams, init_state: RobotaxiState
    ) -> tuple[RobotaxiObservation, RobotaxiState]:
        return RobotaxiEnv.get_observation(init_state, env_params), init_state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: RobotaxiState,
        action: chex.Array,
        env_params: RobotaxiParams,
    ) -> tuple[RobotaxiObservation, RobotaxiState, chex.Scalar, chex.Array, dict]:
        # 0) Input
        dt = env_params.step_size
        config = env_params.config
        acceleration = jnp.clip(action[0], -config.max_braking, config.max_acceleration)
        steering = jnp.clip(action[1], -config.max_steering, config.max_steering)


        # 1) Parameter update
        # |v| = |v| + (|a| - \nu * |v|)*dt
        speed = jnp.clip(
            env_state.speed + (acceleration - config.drag * env_state.speed) * dt,
            0.0,
            config.max_speed,
        )

        heading = env_state.heading + speed / config.wheelbase * jnp.tan(steering) * dt
        heading = (heading + pi) % (2 * pi) - pi # fit into [-pi/2, pi/2]

        forward      = jnp.stack((jnp.cos(heading), jnp.sin(heading)))
        displacement = speed * forward * dt
        position     = env_state.agent_pos + displacement
        time         = env_state.time + 1

        # 2) Obstacles & Collision
        moving_obstacles = BaseEnv._move_kinematic_obstacles(env_state, env_params)
        obstacles        = jnp.concatenate((env_state.static_obstacles, moving_obstacles))
        collision        = BaseEnv._check_collisions(position, obstacles)

        # 3) Goal check
        goal_reached     = BaseEnv._check_goal(position, env_state.goal_pos) & ~collision
        timeout          = time >= env_params.max_steps_in_episode
        done             = goal_reached | collision | timeout

        # 4) Progress 
        # Measure progress against the old route before any replanning.
        route_direction, _ = RobotaxiEnv._route_features(env_state)
        progress = jnp.dot(displacement, route_direction)
        path = jax.lax.cond(
            (time % env_params.fps == 0) & ~done,
            lambda: BaseEnv._find_path(position, env_state.goal_pos, obstacles, env_params),
            lambda: env_state.path_array,
        )
        
        # 5) Reward
        reward = (
            progress + config.goal_reward * goal_reached - config.collision_penalty * collision
        )

        # 6) State update
        state = equinox.tree_at(
            lambda state: (
                state.time,
                state.agent_pos,
                state.agent_forward_dir,
                state.kinematic_obstacles,
                state.path_array,
                state.heading,
                state.speed,
            ),
            env_state,
            (time, position, forward, moving_obstacles, path, heading, speed),
        )
        obs = RobotaxiEnv.get_observation(state, env_params)
        info = {
            "time": time,
            "distance_to_path": obs.distance_to_path,
            "direction_of_path": obs.direction_of_path,
            "speed": speed,
            "goal_reached": goal_reached,
            "collision": collision,
            "timeout": timeout,
        }
        return obs, state, reward, done, info

    @staticmethod
    def _route_features(state: RobotaxiState) -> tuple[chex.Array, chex.Scalar]:
        # The planner repeats its last waypoint, so ignore zero-length segments.

        # split into segments
        starts = state.path_array[:-1]
        segments = state.path_array[1:] - starts

        # find nearest point 
        lengths_squared = jnp.sum(segments**2, axis=-1)
        offsets = state.agent_pos - starts
        projections = jnp.sum(offsets * segments, axis=-1)
        fractions = jnp.clip(projections / jnp.maximum(lengths_squared, 1e-8), 0.0, 1.0)
        distances = jnp.linalg.norm(offsets - fractions[:, None] * segments, axis=-1)
        nearest = jnp.argmin(jnp.where(lengths_squared > 0, distances, jnp.inf))

        # find best direction and distance
        goal_delta = state.goal_pos - state.agent_pos
        has_segment = lengths_squared[nearest] > 0
        direction = jnp.where(has_segment, segments[nearest], goal_delta)
        direction /= jnp.maximum(jnp.linalg.norm(direction), 1e-8)
        distance = jnp.where(has_segment, distances[nearest], jnp.linalg.norm(goal_delta))
        return direction, distance

    @staticmethod
    def get_observation(
        env_state: RobotaxiState, env_params: RobotaxiParams
    ) -> RobotaxiObservation:
        direction, distance = RobotaxiEnv._route_features(env_state)
        route_heading = jnp.arctan2(direction[1], direction[0])
        obstacles = jnp.concatenate((env_state.static_obstacles, env_state.kinematic_obstacles))
        rays, distances = BaseEnv._collision_ray_intersections(
            env_state.agent_pos, env_state.agent_forward_dir, obstacles, env_params
        )
        return RobotaxiObservation(
            distance_to_path=distance,
            direction_of_path=direction,
            collision_rays=rays * distances[:, None],
            speed=env_state.speed,
            normalized_speed=env_state.speed / env_params.config.max_speed,
            heading_error=route_heading - env_state.heading,
            ray_distances=distances / max(env_params.perception_radius, 1e-8),
        )
