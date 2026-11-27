import jax
import pygame
from jax import numpy as jnp

from env.robotaxi import RobotaxiEnv
from utils.autoreset import AutoResetWrapper
from utils.renderer import PygameFrontend


class RobotaxiFrontend(PygameFrontend):
    """Translate keyboard input into bicycle-model controls."""

    def handle_keys(self) -> jax.Array:
        """Return the acceleration and steering requested by the pressed keys."""
        keys = pygame.key.get_pressed()
        config = self.params.config

        accelerate = keys[pygame.K_UP] or keys[pygame.K_w]
        brake = keys[pygame.K_DOWN] or keys[pygame.K_s]
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]

        acceleration = -config.max_braking if brake else config.max_acceleration * accelerate
        steering = config.max_steering * (int(left) - int(right))
        return jnp.array([acceleration, steering], dtype=jnp.float32)


def main() -> None:
    """Start the manual demo with automatic episode reset."""
    key = jax.random.PRNGKey(0)
    env_params, init_state = RobotaxiEnv.init_params(
        key=key,
        map_id=1,
        max_steps=1000,
        discretization_scale=1,
        path_length=100,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )
    env = AutoResetWrapper(RobotaxiEnv, env_params, init_state)
    RobotaxiFrontend(env, env_params, init_state).run()


if __name__ == "__main__":
    main()
