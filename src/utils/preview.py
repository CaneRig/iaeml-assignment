"""Interactive Pygame preview for the manual demo and PPO checkpoint."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import jax
import numpy as np
import pygame

from algorithms.evaluation import make_evaluator
from algorithms.navigation import init_map
from algorithms.ppo import CONTROL_REPEAT, load_checkpoint
from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState
from main import RobotaxiFrontend


class PreviewFrontend(RobotaxiFrontend):
    """Overlay the base route and the fixed PPO target on the simulator view."""

    def __init__(
        self,
        env: type[RobotaxiEnv],
        params: RobotaxiParams,
        initial: RobotaxiState,
        baseline: RobotaxiState,
        training_route: jax.Array,
    ) -> None:
        super().__init__(env, params, initial)
        self.baseline_path = np.asarray(self.rotate_to_map_vmap(baseline.path_array))
        self.baseline_start = np.asarray(self.rotate_to_map_vmap(baseline.agent_pos[None, :]))[0]
        target = np.asarray(self.rotate_to_map_vmap(training_route[:, :2]))
        self.target_pixels = ((target[:, ::-1] + 0.5) * self.CELL_SIZE).astype(int).tolist()

    def draw_path(
        self, path_array: jax.Array | np.ndarray, agent_pos_map: jax.Array | np.ndarray,
    ) -> None:
        """Draw the base route in blue and the PPO target in orange."""
        if not self.params.replan:
            path_array, agent_pos_map = self.baseline_path, self.baseline_start
        super().draw_path(path_array, agent_pos_map)
        pygame.draw.lines(self.screen, (225, 112, 30), False, self.target_pixels, 2)

    def draw_info(self, screen: pygame.Surface, info: Mapping[str, object]) -> None:
        """Draw the preview status over a translucent panel."""
        panel = pygame.Rect(4, 4, min(screen.get_width() - 8, 590), 76)
        overlay = pygame.Surface(panel.size, pygame.SRCALPHA)
        pygame.draw.rect(overlay, (23, 27, 35, 128), overlay.get_rect(), border_radius=6)
        screen.blit(overlay, panel.topleft)
        super().draw_info(screen, info)


def preview(map_id: int, mode: Literal["manual", "ppo"], checkpoint: Path) -> None:
    """Run the preview event loop and cache each map's routes across restarts."""
    worlds = {}
    weights = None
    key = jax.random.key(0)
    frontend = None
    advance = None
    paused = False
    status = "driving"

    def restart() -> None:
        nonlocal frontend, weights, advance, paused, status
        if mode == "ppo" and weights is None:
            weights, _ = load_checkpoint(checkpoint)
        if map_id not in worlds:
            pygame.display.set_caption(f"Robotaxi | loading map {map_id}")
            manual_params, baseline = RobotaxiEnv.init_params(
                key, map_id, max_steps=1000, path_length=100, num_ray_sensors=32,
            )
            params, initial, route = init_map(map_id)
            _, agent_step = make_evaluator(params, initial, route)
            worlds[map_id] = baseline, route, {
                "manual": (manual_params, baseline, None),
                "ppo": (params, initial, agent_step),
            }
        baseline, route, modes = worlds[map_id]
        params, initial, advance = modes[mode]
        frontend = PreviewFrontend(RobotaxiEnv, params, initial, baseline, route)
        pygame.display.set_caption(f"Robotaxi | map {map_id} | {mode}")
        paused = False
        status = "driving"

    pygame.init()
    try:
        restart()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    map_id = event.key - pygame.K_1
                    restart()
                elif event.key == pygame.K_TAB:
                    mode = "manual" if mode == "ppo" else "ppo"
                    restart()
                elif event.key == pygame.K_r:
                    restart()
                elif event.key == pygame.K_SPACE:
                    paused = not paused

            fps = frontend.params.fps
            if not paused and status == "driving":
                if advance is None:
                    frontend.obs, frontend.state, _, done, info = RobotaxiEnv.step(
                        key, frontend.state, frontend.handle_keys(), frontend.params,
                    )
                    goal, collision = info["goal_reached"], info["collision"]
                else:
                    frontend.state, _, done, goal, collision, _ = advance(weights, frontend.state)
                    frontend.obs = RobotaxiEnv.get_observation(frontend.state, frontend.params)
                    fps //= CONTROL_REPEAT
                if done:
                    status = "goal reached" if goal else "collision" if collision else "timeout"

            frontend.info = {
                f"Map {map_id} / {mode.upper()}": "paused" if paused and status == "driving" else status,
                "Time": f"{int(frontend.state.time) / frontend.params.fps:.2f}s  |  Blue: base route  |  Orange: PPO target",
                "Keys": "1-3 maps | Tab mode | R restart | Space pause | Esc exit",
            }
            frontend.draw()
            frontend.clock.tick(fps)
    finally:
        pygame.quit()
