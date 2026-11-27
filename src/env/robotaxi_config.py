"""Load and validate robotaxi settings before JAX tracing."""

from dataclasses import dataclass, fields
from math import isfinite, radians
from pathlib import Path

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "robotaxi.yaml"


@dataclass(frozen=True)
class RobotaxiConfig:
    wheelbase: float
    drag: float
    max_speed: float
    max_acceleration: float
    max_braking: float
    max_steering_degrees: float
    goal_reward: float
    collision_penalty: float

    @property
    def max_steering(self) -> float:
        """Return the steering limit in radians for the simulator."""
        return radians(self.max_steering_degrees)


def load_robotaxi_config(path: str | Path = DEFAULT_CONFIG_PATH) -> RobotaxiConfig:
    """Read and validate vehicle settings before passing them to JAX."""
    path = Path(path)
    with path.open(encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)

    expected = {field.name for field in fields(RobotaxiConfig)}
    if not isinstance(data, dict) or data.keys() != expected:
        raise ValueError(f"{path}: expected config keys {', '.join(sorted(expected))}")

    for name, value in data.items():
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"{path}: {name} must be a finite, nonnegative number")

    config = RobotaxiConfig(**{name: float(value) for name, value in data.items()})
    if config.wheelbase == 0 or config.max_speed == 0:
        raise ValueError(f"{path}: wheelbase and max_speed must be positive")
    if config.max_steering_degrees >= 90:
        raise ValueError(f"{path}: max_steering_degrees must be below 90")
    return config
